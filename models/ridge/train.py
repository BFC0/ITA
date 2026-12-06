"""Train the three regularized regressions on the ITA weekly research sample."""
import argparse
from datetime import datetime
from itertools import product
import hashlib
import json
from pathlib import Path
import re
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd
import polars as pl
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "lgbm"))
from build_weekly import KEY, ROOT, digest
from prepare_inputs import TABLES
from weekly_common import PANEL_INPUTS, fit_preprocess, panel, save_json, split, summarize, transform

MODELS = ("ridge", "lasso", "elastic_net")
VRB = "vrb_v1"
ABLATION = "_without_vrb"
LABEL = "weekly_constituent_excess"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verified_panel(base, samples, manifest_path, archive, checksum_manifest):
    source = read_json(manifest_path)
    if source["config"]["label"] != LABEL:
        raise ValueError("Weekly constituent excess labels are required.")
    registered = read_json(checksum_manifest)
    if registered.get("version", "2026-12-05") != "2026-12-05":
        raise ValueError("Checksum manifest must cover ITA dataset version 2026-12-05.")
    check_hash(archive, registered["zip_sha256"])
    check_hash(base / "inputs.json", source["input_manifest_sha256"])
    input_manifest = read_json(base / "inputs.json")
    if input_manifest["dataset_version"] != "2026-12-05":
        raise ValueError("ITA dataset version 2026-12-05 is required.")
    members = set()
    with zipfile.ZipFile(archive) as package:
        for group in ("db", "ref"):
            if input_manifest[group]["sha256"] != registered["zip_sha256"]:
                raise ValueError(f"Unexpected archive hash for {group}")
            for name, spec in input_manifest[group]["tables"].items():
                member = f"ref_data/{name}" if group == "ref" else name
                members.add(member)
                expected = registered["members"][member]["sha256"]
                if spec["sha256"] != expected:
                    raise ValueError(f"Unexpected table hash: {member}")
                staged = base / "input" / group / name
                if staged.exists():
                    check_hash(staged, expected)
                else:
                    with package.open(member) as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            raise ValueError(f"SHA-256 mismatch: {member}")
    if members != set(TABLES):
        raise ValueError("Input manifest must identify every upstream source table.")
    for name in PANEL_INPUTS:
        check_hash(base / name, source["panel_inputs"][name])
    check_hash(samples, source["weekly_samples"]["sha256"])

    labels = pl.read_parquet(samples)
    original = pl.read_parquet(base / "samples.parquet", columns=KEY)
    if not original.sort(KEY).equals(labels.select(KEY).sort(KEY)):
        raise ValueError("Weekly labels and base sample use different keys.")
    invalid = labels.filter(
        (pl.col("trade_date") >= pl.col("entry"))
        | (pl.col("entry") >= pl.col("exit"))
        | (pl.col("target").is_not_null() & (
            ~pl.col("target").is_finite()
            | pl.col("unresolved_action")
            | pl.col("entry_open").is_null() | pl.col("exit_open").is_null()
        ))
    )
    weekly = labels.group_by("trade_date").agg(
        pl.col("target").mean().abs().alias("center"),
        pl.col("entry").n_unique().alias("entries"),
        pl.col("exit").n_unique().alias("exits"),
        pl.col("entry").first(), pl.col("exit").first(),
    ).sort("trade_date")
    broken_chain = weekly.with_columns(pl.col("entry").shift(-1).alias("next_entry")).filter(
        pl.col("next_entry").is_not_null() & (pl.col("exit") != pl.col("next_entry"))
    )
    if (not labels["target"].equals(labels["excess_return"]) or not invalid.is_empty()
            or not broken_chain.is_empty() or weekly["center"].max() > 1e-12
            or weekly["entries"].max() != 1 or weekly["exits"].max() != 1
            or any(labels[col].null_count() for col in (*KEY, "entry", "exit", "eligible"))):
        raise ValueError("Weekly excess label checks failed.")

    data, candidates = panel(base, samples)
    if data.height != labels.height or data.n_unique(KEY) != labels.height:
        raise ValueError("Feature joins changed the weekly sample.")
    data = data.with_columns(pl.when(pl.col("eligible")).then(pl.col("target")).alias("target"))
    return data, candidates, {"input_manifest": input_manifest, "panel_inputs": source["panel_inputs"],
                             "weekly_samples_sha256": digest(samples),
                             "panel_manifest_sha256": digest(manifest_path),
                             "input_manifest_sha256": source["input_manifest_sha256"],
                             "checksum_manifest_sha256": digest(checksum_manifest)}


def grid(model_id, config, x, y):
    if model_id == "ridge":
        for strength in config["alpha_per_training_row"]:
            yield {"alpha_per_training_row": strength}, {"alpha": strength * len(y)}
        return
    fractions = config["alpha_fraction_of_zero_solution"]
    max_l1 = np.max(np.abs(x.T @ (y - y.mean()))) / len(y)
    max_l1 = max(float(max_l1), np.finfo(float).eps)
    for ratio, fraction in product(config.get("l1_ratio", [1.0]), fractions):
        params = {"alpha": fraction * max_l1 / ratio}
        if model_id == "elastic_net":
            params["l1_ratio"] = ratio
        yield {"l1_ratio": ratio, "alpha_fraction": fraction}, params


def fit(model_id, params, protocol, x, y):
    if model_id == "ridge":
        return Ridge(**params).fit(x, y)
    estimator = {"lasso": Lasso, "elastic_net": ElasticNet}[model_id]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return estimator(**params, precompute=True, max_iter=protocol["max_iter"], tol=protocol["tol"]).fit(x, y)


def frozen_predict(frame, state, weights):
    return transform(frame, state) @ np.asarray(weights["coef"]) + weights["intercept"]


def fit_fold(frame, candidates, year, shift, protocol, configs, artifacts):
    history = frame[frame["trade_date"].str.slice(0, 4).isin(
        [str(value) for value in range(year - protocol["training_years"], year)]
    )]
    expected_years = set(range(year - protocol["training_years"], year))
    if set(history["trade_date"].str.slice(0, 4).astype(int)) != expected_years:
        raise ValueError(f"Missing training years for {year}.")
    train, val, refit, test = split(frame, year, shift, protocol)
    partitions = {"fit": train, "validation": val, "refit": refit, "test": test}
    if any(part.empty for part in partitions.values()) or not test["eligible"].any():
        raise ValueError(f"Empty rolling partition for {year}.")
    if not (train["exit"].max() < val["trade_date"].min()
            and val["exit"].max() < test["trade_date"].min()
            and refit["exit"].max() < test["trade_date"].min()):
        raise ValueError(f"Label crosses a rolling boundary for {year}.")
    scored = test[[*KEY, "member_code", "snapshot_date", "month_end", "entry", "exit",
                   "weight_pct", "eligible", "target", "label_members", VRB]].copy()
    eligible = test.loc[test["eligible"]]
    scored[VRB] = scored[VRB].where(scored["eligible"] & np.isfinite(scored[VRB]))
    meta = {"year": year, "partitions": {
        name: dict(first=part["trade_date"].min(), last=part["trade_date"].max(),
                   last_label_end=part.loc[part["target"].notna(), "exit"].max(),
                   rows=len(part), weeks=int(part["trade_date"].nunique()),
                   labeled_rows=int(part["target"].notna().sum()))
        for name, part in partitions.items()
    }, "models": {model_id: {} for model_id in MODELS}}
    meta["vrb_test_coverage"] = float(scored[VRB].count() / len(eligible))
    train_y, val_y, refit_y = (part["target"].to_numpy() for part in (train, val, refit))
    for include_vrb, suffix in ((True, ""), (False, ABLATION)):
        state, validation_audit = fit_preprocess(train, candidates, protocol, include_vrb)
        if not state["features"]:
            raise ValueError(f"No usable factors for validation in {year}{suffix}.")
        validation_x = transform(val, state)
        train_x = transform(train, state)
        state, refit_audit = fit_preprocess(refit, candidates, protocol, include_vrb)
        if not state["features"]:
            raise ValueError(f"No usable factors for refit in {year}{suffix}.")
        refit_x, test_x = transform(refit, state), transform(eligible, state)
        if include_vrb:
            scored.loc[test["eligible"], "ols"] = LinearRegression().fit(refit_x, refit_y).predict(test_x)
        meta[f"selection{suffix}"] = dict(validation=validation_audit, refit=refit_audit)
        for model_id in MODELS:
            config = configs[model_id]
            trials = []
            for strength, params in grid(model_id, config, train_x, train_y):
                model = fit(model_id, params, protocol, train_x, train_y)
                errors = model.predict(validation_x) - val_y
                trials.append(dict(strength=strength, params=params, mse=float(np.mean(errors ** 2))))
            chosen = min(trials, key=lambda trial: trial["mse"])
            refit_params = next(params for strength, params in grid(model_id, config, refit_x, refit_y)
                                if strength == chosen["strength"])
            model = fit(model_id, refit_params, protocol, refit_x, refit_y)
            weights = dict(coef=model.coef_.tolist(), intercept=float(model.intercept_))
            stem = f"{year}{suffix}"
            state_path = artifacts[model_id] / f"{stem}-preprocess.json"
            weights_path = artifacts[model_id] / f"{stem}-weights.json"
            save_json(state_path, state)
            save_json(weights_path, weights)
            estimate = frozen_predict(eligible, read_json(state_path), read_json(weights_path))
            np.testing.assert_allclose(estimate, model.predict(test_x), rtol=0, atol=1e-12)
            if not np.isfinite(estimate).all():
                raise ValueError(f"Nonfinite predictions for {model_id} in {year}.")
            scored.loc[test["eligible"], model_id + suffix] = estimate
            details = dict(trials=trials, chosen=chosen, refit_params=refit_params,
                           features=state["features"], coefficients=dict(zip(state["features"], weights["coef"])),
                           weights=weights_path.name, preprocess=state_path.name)
            if include_vrb:
                index = state["features"].index(VRB)
                contribution = test_x[:, index] * weights["coef"][index]
                scored.loc[test["eligible"], f"{model_id}_vrb_contribution"] = contribution
                details["vrb_mean_abs_contribution"] = float(np.abs(contribution).mean())
            meta["models"][model_id]["core" if include_vrb else "without_vrb"] = details
    return scored, meta


def annual_metrics(predictions, weekly, scores):
    records = []
    dates = predictions["trade_date"].str.slice(0, 4)
    for year in [*sorted(dates.unique()), "all"]:
        rows = predictions if year == "all" else predictions[dates == year]
        weeks = weekly if year == "all" else weekly[weekly.index.str.startswith(year)]
        for score in scores:
            residual = (rows[score] - rows["target"]).dropna()
            ic = weeks[f"{score}_ic"]
            top = weeks.get(f"{score}_q5", pd.Series(index=weeks.index, dtype=float))
            bottom = weeks.get(f"{score}_q1", pd.Series(index=weeks.index, dtype=float))
            records.append(dict(year=year, model=score, labeled_rows=len(residual),
                                ic_weeks=ic.count(), rank_ic=ic.mean(), rank_ic_std=ic.std(),
                                mse=None if score == VRB else (residual ** 2).mean(),
                                mean_top_minus_bottom=(top - bottom).mean()))
    return pd.DataFrame(records)


def train(base, samples, panel_manifest, run_name, version, mode, archive, checksum_manifest, baseline_run=None):
    if not re.fullmatch(r"[\w-]+", run_name) or not re.fullmatch(r"\d{8}-[\w-]+", version):
        raise ValueError("Use a simple run name and a YYYYMMDD-description version.")
    datetime.strptime(version[:8], "%Y%m%d")
    protocol = read_json(HERE / "protocol.json")
    configs = {name: read_json(HERE.parent / name / "config.json") for name in MODELS}
    data, candidates, provenance = verified_panel(base, samples, panel_manifest, archive, checksum_manifest)
    source_paths = [*HERE.glob("*.py"), HERE / "protocol.json",
                    *(HERE.parent / name / "config.json" for name in MODELS),
                    *(HERE.parent / "lgbm" / filename for filename in
                      ("weekly_common.py", "build_weekly.py", "prepare_inputs.py")),
                    *(ROOT / "scripts").glob("sftp_low_frequency*.py"),
                    ROOT / "scripts/worldquant_alpha101.py",
                    ROOT / "docs/factors/sftp-low-frequency.json"]
    source_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in source_paths}
    baseline_hash = None
    if mode == "shift":
        if baseline_run is None:
            raise ValueError("Supply the frozen baseline with --baseline-run before running the shift.")
        baseline_manifest = baseline_run / "manifest.json"
        baseline = read_json(baseline_manifest)
        expected = dict(shift_weeks=0, protocol=protocol, models=configs, inputs=provenance, source=source_hashes)
        if any(baseline[key] != value for key, value in expected.items()):
            raise ValueError("Baseline and shift must share verified inputs, code and configuration.")
        check_hash(baseline_run / "predictions.parquet", baseline["outputs"]["predictions.parquet"])
        baseline_hash = digest(baseline_manifest)
        for name in MODELS:
            frozen_dir = ROOT / "artifacts/models" / name / baseline["version"]
            frozen = read_json(frozen_dir / "manifest.json")
            if frozen["run_manifest_sha256"] != baseline_hash:
                raise ValueError(f"Baseline weights are not linked to the supplied run: {name}")
            for filename, sha256 in frozen["artifacts"].items():
                check_hash(frozen_dir / filename, sha256)
    sample_coverage = data.group_by(pl.col("trade_date").str.slice(0, 4).alias("year")).agg(
        pl.col("trade_date").n_unique().alias("signal_weeks"),
        pl.col("stock_code").n_unique().alias("securities"),
        pl.len().alias("rows"), pl.col("eligible").sum().alias("eligible"),
        pl.col("target").count().alias("labeled"),
        (pl.col("entry_open").is_null() | pl.col("exit_open").is_null()).sum().alias("missing_open"),
        pl.col("unresolved_action").sum().alias("unresolved_actions"),
        pl.col("label_members").min().alias("min_label_members"),
    ).sort("year")
    frame = data.to_pandas()
    del data
    output = ROOT / "outputs" / run_name
    artifacts = {model: ROOT / "artifacts/models" / model / version for model in MODELS}
    for path in (output, *artifacts.values()):
        if path.exists():
            raise FileExistsError(path)
    for path in (output, *artifacts.values()):
        path.mkdir(parents=True, exist_ok=False)
    shift = protocol["validation_shift_weeks"] if mode == "shift" else 0
    folds, predictions = [], []
    with threadpool_limits(protocol["threads"]):
        for year in protocol["oos_years"]:
            prediction, metadata = fit_fold(frame, candidates, year, shift, protocol, configs, artifacts)
            predictions.append(prediction)
            folds.append(metadata)
            print(f"{year} frozen", flush=True)
    scores = [*MODELS, *(name + ABLATION for name in MODELS), "ols", VRB]
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_parquet(output / "predictions.parquet", index=False)
    weekly = summarize(pred, scores)
    weekly.to_csv(output / "weekly_metrics.csv")
    annual_metrics(pred, weekly, scores).to_csv(output / "annual_metrics.csv", index=False)
    sample_coverage.write_csv(output / "sample_coverage.csv")
    save_json(output / "folds.json", folds)
    (output / "README.md").write_text(
        "# ITA 中证 500 周频线性模型\n\n"
        f"版本 `{version}`，验证窗前移 {shift} 周。\n\n"
        "逐年及全样本指标见 [annual_metrics.csv](annual_metrics.csv)，"
        "周度 Rank IC 与分组收益见 [weekly_metrics.csv](weekly_metrics.csv)。"
        "ols 为同窗无正则化对照，without_vrb 为同窗重新选参的 VRB 消融。\n\n"
        "研究股票池使用严格早于信号日的最近月末成分快照。"
        "月内调样与权重生效仍待核验。结果为预测检验和标签分组收益。\n\n"
        + " · ".join(f"[{name}](../../models/{name}/README.md)" for name in MODELS)
        + "\n\n"
        + " · ".join(f"[{name} 冻结版本](../../artifacts/models/{name}/{version}/manifest.json)"
                     for name in MODELS) + "\n", encoding="utf8")
    manifest = dict(run_id=run_name, version=version, shift_weeks=shift, protocol=protocol,
                    models=configs, inputs=provenance, candidates=candidates,
                    label=LABEL, units=dict(target="decimal return", weight_pct="percentage points"),
                    source=source_hashes, baseline_manifest_sha256=baseline_hash,
                    versions=dict(python=sys.version, sklearn=sklearn.__version__,
                                  numpy=np.__version__, pandas=pd.__version__,
                                  polars=pl.__version__, scipy=scipy.__version__),
                    outputs={p.name: digest(p) for p in output.iterdir()})
    save_json(output / "manifest.json", manifest)
    for model_id, folder in artifacts.items():
        save_json(folder / "manifest.json", dict(
            model_id=model_id, version=version, run_id=run_name,
            run_manifest_sha256=digest(output / "manifest.json"),
            config=configs[model_id], protocol=protocol, shift_weeks=shift,
            source=manifest["source"], versions=manifest["versions"],
            folds={str(fold["year"]): dict(partitions=fold["partitions"],
                                           variants=fold["models"][model_id]) for fold in folds},
            artifacts={p.name: digest(p) for p in folder.iterdir()}
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "samples", "panel_manifest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("run_name")
    parser.add_argument("version")
    parser.add_argument("mode", choices=("base", "shift"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--checksum-manifest", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path)
    train(**vars(parser.parse_args()))
