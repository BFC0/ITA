"""Train and score annual random forests on the verified ITA weekly panel."""
import argparse
from importlib.metadata import version as dependency_version
import json
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lgbm"))
from build_weekly import KEY, ROOT, digest
from train import PANEL_INPUTS, fit_preprocess, panel, rank_ic, save_json, split, summarize, transform
from weekly_report import endpoint_gaps, verify_labels

MODEL = "random_forest"
VARIANTS = (MODEL, "without_vrb", "ridge")
ARTIFACTS = ROOT / "artifacts/models" / MODEL


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify_inputs(base, samples):
    provenance = read_json(base / "inputs.json")
    derived = read_json(base / "manifest.json")
    weekly = read_json(samples.parent / "manifest.json")
    assert provenance["dataset_version"] == "2026-12-05"
    verify_hash(base / "inputs.json", derived["input_manifest_sha256"])
    assert weekly["input_manifest_sha256"] == derived["input_manifest_sha256"]
    archive = ROOT / provenance["db"]["package"]
    registered = read_json(archive.with_name("manifest.json"))
    verify_hash(archive, registered["zip_sha256"])
    checked = {archive.relative_to(ROOT).as_posix(): registered["zip_sha256"]}
    for group in ("db", "ref"):
        assert provenance[group]["sha256"] == registered["zip_sha256"]
        for name, entry in provenance[group]["tables"].items():
            member = name if group == "db" else f"ref_data/{name}"
            assert entry["sha256"] == registered["members"][member]["sha256"]
            path = base / "input" / group / name
            verify_hash(path, entry["sha256"])
            checked[path.relative_to(ROOT).as_posix()] = entry["sha256"]
    for name, entry in provenance["benchmark"]["files"].items():
        path = ROOT / "data/benchmarks/csi500" / name
        verify_hash(path, entry["sha256"])
        checked[path.relative_to(ROOT).as_posix()] = entry["sha256"]
    derived_hashes = {Path(key).as_posix(): value for key, value in derived["panel_inputs"].items()}
    weekly_hashes = {Path(key).as_posix(): value for key, value in weekly["panel_inputs"].items()}
    for name in PANEL_INPUTS:
        expected = derived_hashes[name]
        assert expected == weekly_hashes[name]
        verify_hash(base / name, expected)
        checked[(base / name).relative_to(ROOT).as_posix()] = expected
    assert samples == ROOT / weekly["weekly_samples"]["path"]
    verify_hash(samples, weekly["weekly_samples"]["sha256"])
    checked[samples.relative_to(ROOT).as_posix()] = weekly["weekly_samples"]["sha256"]
    print("Verified archive, source tables, benchmark snapshots and weekly panel", flush=True)
    return checked


def forest(config, depth):
    return RandomForestRegressor(
        n_estimators=config["n_estimators"], max_depth=depth, min_samples_leaf=config["min_samples_leaf"],
        max_features=config["max_features"], max_samples=config["max_samples"],
        random_state=config["seed"], n_jobs=config["threads"],
    )


def ranges(data):
    return dict(start=data["trade_date"].min(), end=data["trade_date"].max(),
                label_end=data["exit"].max(), weeks=data["trade_date"].nunique(), rows=len(data))


def fit_year(frame, candidates, year, shift, config, archive):
    fit, validation, refit, future = split(frame, year, shift, config)
    calendar_cutoff = f"{year}0101"
    refit = refit[refit["exit"] < calendar_cutoff]
    validation = validation[validation["exit"] < calendar_cutoff]
    assert fit["exit"].max() < validation["trade_date"].min()
    assert max(refit["exit"].max(), validation["exit"].max()) < calendar_cutoff
    eligible = future["eligible"]
    results = future[[*KEY, "member_code", "snapshot_date", "month_end", "entry", "exit", "weight_pct",
                      "eligible", "target", "excess_return", "label_members", "vrb_v1"]].copy()
    audit = dict(year=year, ranges={name: ranges(part) for name, part in
                 zip(("fit", "validation", "refit", "test"), (fit, validation, refit, future), strict=True)})
    for variant in VARIANTS[:2]:
        full = variant == MODEL
        state, selection = fit_preprocess(fit, candidates, config, full)
        fit_x, validation_x = transform(fit, state), transform(validation, state)
        trials = []
        validation_scores = validation[["trade_date", "target"]].copy()
        for depth in config["depth_grid"]:
            model = forest(config, depth).fit(fit_x, fit["target"])
            validation_scores["score"] = model.predict(validation_x)
            trials.append(dict(depth=depth,
                               mse=float(np.mean((validation_scores["score"] - validation["target"]) ** 2)),
                               rank_ic=float(rank_ic(validation_scores, ["score"])["score"].mean())))
        chosen = min(trials, key=lambda trial: trial["mse"])
        state, refit_selection = fit_preprocess(refit, candidates, config, full)
        train_x, test_x = transform(refit, state), transform(future.loc[eligible], state)
        model = forest(config, chosen["depth"]).fit(train_x, refit["target"])
        predictions = model.predict(test_x)
        results.loc[eligible, variant] = predictions
        joblib.dump(model, archive / f"{year}-{variant}.joblib", compress=3)
        save_json(archive / f"{year}-{variant}-preprocess.json", state)
        np.testing.assert_allclose(joblib.load(archive / f"{year}-{variant}.joblib").predict(test_x),
                                   predictions, rtol=0, atol=1e-12)
        audit[variant] = dict(chosen=chosen, trials=trials, features=state["features"],
                              validation_selection=selection, refit_selection=refit_selection,
                              impurity_importance=dict(zip(state["features"], model.feature_importances_.tolist())))
        if full:
            ridge = Ridge(alpha=config["ridge_alpha"]).fit(train_x, refit["target"])
            results.loc[eligible, "ridge"] = ridge.predict(test_x)
            save_json(archive / f"{year}-ridge.json", dict(coef=ridge.coef_.tolist(), intercept=float(ridge.intercept_)))
    assert audit[MODEL]["features"][:-1] == audit["without_vrb"]["features"]
    return results, audit


def train(base, samples, output, mode, version):
    config = read_json(HERE / "config.json")
    version = version or config["version"]
    if not re.fullmatch(r"\d{8}-[a-z0-9-]+", version):
        raise ValueError("Expected YYYYMMDD-description")
    if mode == "shift":
        version += "-shift"
    archive = ARTIFACTS / version
    if output.exists() or archive.exists():
        raise FileExistsError(f"Run or model already exists: {output}, {archive}")
    sources = verify_inputs(base, samples)
    output.mkdir(parents=True)
    archive.mkdir(parents=True)
    config["version"] = version
    shift = config["validation_shift_weeks"] if mode == "shift" else 0
    save_json(output / "run_config.json", dict(config=config, shift_weeks=shift, input_hashes=sources))
    raw = pl.read_parquet(samples)
    verify_labels(base, output, raw)
    endpoint_gaps(base, output, raw)
    table, candidates = panel(base, samples)
    assert table.height == raw.height and table.select(KEY).equals(raw.select(KEY).sort(KEY))
    table = table.with_columns(pl.when(pl.col("eligible")).then(pl.col("target")).alias("target"))
    table.group_by(pl.col("trade_date").str.slice(0, 4).alias("year")).agg(
        pl.col("trade_date").n_unique().alias("weeks"), pl.col("stock_code").n_unique().alias("stocks"),
        pl.len().alias("candidate_rows"), pl.col("eligible").sum().alias("signal_eligible"),
        pl.col("target").count().alias("label_eligible"),
        (pl.col("entry_open").is_null() | pl.col("exit_open").is_null()).sum().alias("missing_open_endpoint"),
        pl.col("unresolved_action").sum().alias("unresolved_action"),
        pl.col("label_members").min().alias("min_benchmark_return_count"),
    ).sort("year").write_csv(output / "sample_coverage.csv")
    frame = table.to_pandas()
    del table
    parts, folds = [], []
    for year in config["oos_years"]:
        predictions, fold = fit_year(frame, candidates, year, shift, config, archive)
        parts.append(predictions)
        folds.append(fold)
        save_json(output / "folds.json", folds)
        print(year, "frozen", {name: fold[name]["chosen"]["depth"] for name in VARIANTS[:2]}, flush=True)
    predictions = pd.concat(parts, ignore_index=True)
    assert not predictions.duplicated(KEY).any()
    assert np.isfinite(predictions.loc[predictions["eligible"], list(VARIANTS)]).all().all()
    assert predictions.loc[~predictions["eligible"], list(VARIANTS)].isna().all().all()
    predictions.to_parquet(output / "predictions.parquet", index=False)
    summarize(predictions, [*VARIANTS, "vrb_v1"]).to_csv(output / "weekly_metrics.csv")
    pl.from_pandas(predictions).select(
        *KEY, pl.col("month_end").alias("factor_month_end"),
        pl.col("month_end").str.strptime(pl.Date, "%Y%m%d").cast(pl.Datetime)
        .dt.replace_time_zone("Asia/Shanghai").dt.offset_by("15h").alias("assumed_available_at"),
        pl.lit(None, dtype=pl.Datetime(time_zone="Asia/Shanghai")).alias("verified_published_at"),
    ).write_parquet(output / "monthly_factor_timing.parquet")
    manifest = dict(model_id=MODEL, version=version, run_id=output.name, config=config, shift_weeks=shift,
                    dataset_version="2026-12-05", input_hashes=sources,
                    input_manifest=(base / "inputs.json").relative_to(ROOT).as_posix(),
                    input_manifest_sha256=digest(base / "inputs.json"),
                    weekly_samples=samples.relative_to(ROOT).as_posix(),
                    label="decimal open-to-next-rebalance-open total return less available constituent mean",
                    eligibility="strictly prior month-end membership proxy; score all signal-eligible rows",
                    versions={name: dependency_version(name) for name in
                              ("scikit-learn", "joblib", "polars", "numpy", "pandas", "pyarrow", "scipy", "lightgbm")},
                    python=sys.version,
                    code={path.relative_to(ROOT).as_posix(): digest(path) for path in
                          [*HERE.glob("*.py"), HERE / "config.json", *list((HERE.parent / "lgbm").glob("*.py")),
                           *list((ROOT / "scripts").glob("sftp_low_frequency*.py"))]},
                    folds={item["year"]: dict(ranges=item["ranges"],
                        features=item[MODEL]["features"]) for item in folds},
                    artifacts={path.name: digest(path) for path in archive.iterdir()},
                    outputs={path.name: digest(path) for path in output.iterdir() if path.suffix in
                             {".parquet", ".csv", ".json"}})
    save_json(output / "manifest.json", manifest)
    save_json(archive / "manifest.json", manifest)


def predict(archive, year, features, output):
    manifest = read_json(archive / "manifest.json")
    assert manifest["model_id"] == MODEL and str(year) in manifest["folds"]
    paths = [f"{year}-{MODEL}.joblib", f"{year}-{MODEL}-preprocess.json"]
    for name in paths:
        verify_hash(archive / name, manifest["artifacts"][name])
    model = joblib.load(archive / paths[0])
    state = read_json(archive / paths[1])
    table = pl.read_parquet(features, columns=[*KEY, *state["features"]])
    assert table.n_unique(KEY) == table.height
    output_table = table.select(KEY).with_columns(pl.Series(MODEL, model.predict(transform(table.to_pandas(), state))))
    with output.open("xb") as destination:
        output_table.write_parquet(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    for name in ("base", "samples", "output"):
        fit.add_argument(name, type=Path)
    fit.add_argument("--mode", choices=["base", "shift"], default="base")
    fit.add_argument("--version")
    score = commands.add_parser("predict")
    score.add_argument("archive", type=Path)
    score.add_argument("year", type=int)
    score.add_argument("features", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(args.base.resolve(), args.samples.resolve(), args.output.resolve(), args.mode, args.version)
    else:
        predict(args.archive, args.year, args.features, args.output)
