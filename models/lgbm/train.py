"""Fit annual LightGBM models on the local ITA weekly research panel."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import sklearn
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from build_weekly import KEY, ROOT, digest

HERE = Path(__file__).resolve().parent
PANEL_INPUTS = (
    "samples.parquet", "a158.parquet", "a101.parquet",
    "factors/market.parquet", "factors/financial.parquet",
)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def panel(run, weekly_samples=None):
    catalog = json.loads((ROOT / "docs/factors/sftp-low-frequency.json").read_text(encoding="utf8"))
    names = {frequency: {item["factor"]: item["feature"] for item in catalog["entries"]
                         if item["status"] == "enabled" and item["frequency"] == frequency}
             for frequency in ("day", "month")}
    assert tuple(map(len, names.values())) == (40, 66)
    data = pl.read_parquet(weekly_samples or run / "samples.parquet")
    for group in ("a158", "a101"):
        data = data.join(pl.read_parquet(run / f"{group}.parquet"), on=KEY, validate="1:1")
    day = pl.scan_parquet(run / "factors/market.parquet").select(*KEY, *names["day"]).rename(names["day"])
    data = data.lazy().join(day, on=KEY, how="left", validate="1:1").collect()
    monthly = (
        pl.scan_parquet(run / "factors/financial.parquet").select("stock_code", "month_end", *names["month"])
        .rename(names["month"]).sort("month_end").collect()
    )
    assert monthly.n_unique(["stock_code", "month_end"]) == monthly.height
    data = data.sort("trade_date").join_asof(monthly, by="stock_code", left_on="trade_date",
        right_on="month_end", allow_exact_matches=False, check_sortedness=False)
    assert data.filter(pl.col("month_end") >= pl.col("trade_date")).is_empty()
    features = [col for col in data.columns if col.startswith(("a158_", "a101_", "sftp__")) or col == "vrb_v1"]
    assert len(features) == 347
    return data.sort(KEY), features


def rank_ic(frame, cols, target="target"):
    records = {}
    for date, part in frame.groupby("trade_date", sort=True):
        x = part[cols].to_numpy(dtype=float)
        y = part[target].to_numpy(dtype=float)[:, None]
        valid = np.isfinite(x) & np.isfinite(y)
        xr = rankdata(np.where(valid, x, np.nan), axis=0, nan_policy="omit")
        yr = rankdata(np.where(valid, y, np.nan), axis=0, nan_policy="omit")
        midpoint = (valid.sum(axis=0) + 1) / 2
        xr -= midpoint
        yr -= midpoint
        denominator = np.sqrt(np.nansum(xr ** 2, axis=0) * np.nansum(yr ** 2, axis=0))
        records[date] = np.divide(np.nansum(xr * yr, axis=0), denominator,
                                  out=np.full(len(cols), np.nan), where=denominator > 0)
    return pd.DataFrame.from_dict(records, orient="index", columns=cols)


def fit_preprocess(frame, candidates, config, include_vrb):
    x = frame[candidates].replace([np.inf, -np.inf], np.nan)
    coverage = x.notna().mean()
    reasons, eligible, seen = {}, [], {}
    for name in candidates:
        if name == "vrb_v1":
            if not include_vrb:
                reasons[name] = "ablation"
            continue
        values = x[name].to_numpy()
        if coverage[name] < config["minimum_feature_coverage"]:
            reasons[name] = "coverage"
        elif x[name].nunique() < 2:
            reasons[name] = "constant"
        else:
            fingerprint = hash(np.nan_to_num(values, nan=np.inf).tobytes())
            if fingerprint in seen and x[name].equals(x[seen[fingerprint]]):
                reasons[name] = f"duplicate of {seen[fingerprint]}"
            else:
                seen[fingerprint] = name
                eligible.append(name)
    if include_vrb:
        assert x["vrb_v1"].nunique() > 1, "Required VRB has no usable variation"
    measured = eligible + (["vrb_v1"] if include_vrb else [])
    ic = rank_ic(frame, measured).mean().replace([np.inf, -np.inf], np.nan)
    ordered = sorted(eligible, key=lambda name: (-abs(ic.get(name, np.nan))
                      if pd.notna(ic.get(name, np.nan)) else np.inf, name))
    kept = [name for name in ordered if pd.notna(ic.get(name, np.nan))][:config["maximum_optional_features"]]
    if include_vrb:
        kept.append("vrb_v1")
    for name in eligible:
        if name not in kept:
            reasons[name] = "outside_rank_ic_limit" if pd.notna(ic.get(name, np.nan)) else "rank_ic_unavailable"
    direction = np.where(ic.reindex(kept).fillna(0).to_numpy() < 0, -1, 1)
    x = x[kept].astype(np.float64)
    medians = x.median()
    filled = x.fillna(medians)
    scales = filled.std(ddof=0).replace(0, 1)
    state = dict(features=kept, direction=direction.tolist(), median=medians.tolist(),
                 mean=filled.mean().tolist(), scale=scales.tolist())
    assert np.isfinite(state["median"]).all() and np.isfinite(state["mean"]).all()
    assert np.isfinite(state["scale"]).all()
    audit = {name: dict(coverage=float(coverage[name]), selected=name in kept,
                        reason=reasons.get(name), rank_ic=None if pd.isna(ic.get(name)) else float(ic[name]))
             for name in candidates}
    return state, audit


def transform(frame, state):
    x = np.asarray(frame[state["features"]], dtype=np.float64)
    x = np.where(np.isfinite(x), x, state["median"])
    return (x - state["mean"]) / state["scale"] * state["direction"]


def learner(config, minimum, rounds):
    return lgb.LGBMRegressor(objective="regression", metric="l2", n_estimators=rounds,
        max_depth=config["max_depth"], num_leaves=config["num_leaves"],
        learning_rate=0.03, min_child_samples=minimum, reg_lambda=1.0, verbosity=-1,
        random_state=config["seed"], n_jobs=config["threads"], deterministic=True, force_col_wise=True)


def summarize(frame, cols):
    weekly = pd.DataFrame(index=sorted(frame["trade_date"].unique()))
    for col in cols:
        weekly[f"{col}_ic"] = rank_ic(frame, [col])[col]
        for date, sample in frame.groupby("trade_date"):
            valid = sample.dropna(subset=[col, "target"])
            if len(valid) < 5 or valid[col].nunique() < 2:
                continue
            buckets = np.floor(5 * (valid[col].rank() - 1) / len(valid)).astype(int) + 1
            for group, mean in valid["target"].groupby(buckets).mean().items():
                weekly.loc[date, f"{col}_q{group}"] = mean
    weekly.index.name = "trade_date"
    return weekly


def split(frame, year, shift, config):
    dates = frame["trade_date"]
    history = frame[(dates >= str(year - config["training_years"])) & (dates < str(year))]
    future = frame[dates.str.startswith(str(year))]
    cutoff = future["trade_date"].min()
    days = sorted(history["trade_date"].unique())
    boundary = len(days) - shift
    validate = days[boundary - config["validation_weeks"]:boundary]
    valid_end = days[boundary] if shift else cutoff
    usable = lambda data, end: data[data["target"].notna() & (data["exit"] < end)]
    fit = usable(history[history["trade_date"] < validate[0]], validate[0])
    val = usable(history[history["trade_date"].isin(validate)], valid_end)
    refit = usable(history, cutoff)
    assert fit["exit"].max() < val["trade_date"].min() and refit["exit"].max() < cutoff
    return fit, val, refit, future


def fit_fold(frame, candidates, year, shift, config, artifact, adjusted=False):
    fit, val, refit, future = split(frame, year, shift, config)
    prediction = future[[*KEY, "member_code", "snapshot_date", "month_end", "entry", "exit", "weight_pct",
                         "eligible", "target", "excess_return", "label_members", "vrb_v1"]].copy()
    prediction["vrb_v1"] = prediction["vrb_v1"].replace([np.inf, -np.inf], np.nan)
    metadata = {"year": year, "ranges": {key: dict(start=data["trade_date"].min(),
        end=data["trade_date"].max(), label_end=data["exit"].max(),
        weeks=int(data["trade_date"].nunique()), rows=len(data))
        for key, data in zip(("fit", "validation", "refit", "test"), (fit, val, refit, future))}}
    evaluated = future["eligible"]
    for variant in ("lgbm", "without_vrb"):
        use_vrb = variant == "lgbm"
        state, selection = fit_preprocess(fit, candidates, config, use_vrb)
        a, b = transform(fit, state), transform(val, state)
        trials = []
        val_scored = val[["trade_date", "target"]].copy()
        minimums = config["adjusted_min_child_samples"] if adjusted else [config["min_child_samples"]]
        for minimum, rounds in product(minimums, config["boosting_rounds"]):
            model = learner(config, minimum, rounds).fit(a, fit["target"], feature_name=state["features"])
            val_scored["prediction"] = model.booster_.predict(b)
            score = float(rank_ic(val_scored, ["prediction"])["prediction"].mean())
            mse = float(((val_scored["prediction"] - val_scored["target"]) ** 2).mean())
            trials.append(dict(min_child_samples=minimum, rounds=rounds, mse=mse,
                               rank_ic=score if np.isfinite(score) else None))
        chosen = min(trials, key=lambda trial: trial["mse"])
        state, refit_selection = fit_preprocess(refit, candidates, config, use_vrb)
        train_x = transform(refit, state)
        test_x = transform(future.loc[evaluated], state)
        model = learner(config, chosen["min_child_samples"], chosen["rounds"]).fit(
            train_x, refit["target"], feature_name=state["features"]
        )
        path = artifact / f"{year}-{variant}.txt"
        model.booster_.save_model(str(path))
        frozen = lgb.Booster(model_file=str(path))
        predicted = model.booster_.predict(test_x)
        np.testing.assert_allclose(frozen.predict(test_x), predicted, rtol=0, atol=1e-12)
        prediction.loc[evaluated, variant] = predicted
        save_json(artifact / f"{year}-{variant}-preprocess.json", state)
        gain = model.booster_.feature_importance(importance_type="gain")
        metadata[variant] = dict(trials=trials, chosen=chosen, features=state["features"],
            validation_selection=selection, refit_selection=refit_selection,
            gain=dict(zip(state["features"], gain.tolist())))
        if use_vrb:
            ridge = Ridge(alpha=config["ridge_alpha"]).fit(train_x, refit["target"])
            prediction.loc[evaluated, "ridge"] = ridge.predict(test_x)
            save_json(artifact / f"{year}-ridge.json", dict(coef=ridge.coef_.tolist(), intercept=float(ridge.intercept_)))
            contribution = frozen.predict(test_x, pred_contrib=True)[:, state["features"].index("vrb_v1")]
            prediction.loc[evaluated, "vrb_shap"] = contribution
            metadata[variant]["vrb_mean_absolute_shap"] = float(np.abs(contribution).mean())
    return prediction, metadata


def main(base, output, mode, version=None, tree_size=None, weekly_samples=None):
    config = json.loads((HERE / "config.json").read_text(encoding="utf8"))
    if version is not None:
        if Path(version).name != version or not version[:8].isdigit() or version[8:9] != "-":
            raise ValueError("Use a YYYYMMDD-description version without path separators")
        config["version"] = version
    if tree_size is not None:
        depth, leaves = tree_size
        if depth < 1 or leaves < 2 or (leaves - 1).bit_length() > depth:
            raise ValueError("Tree size requires positive depth and 2 to 2^depth leaves")
        config["max_depth"], config["num_leaves"] = depth, leaves
    config["label"] = "weekly_constituent_excess" if weekly_samples else "five_session_total"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "folds.json").exists():
        raise FileExistsError(output)
    shift = config["validation_shift_weeks"] if mode == "shift" else 0
    version = config["version"] + (f"-{mode}" if mode != "base" else "")
    artifact = ROOT / "artifacts/models/lgbm" / version
    if weekly_samples:
        source = json.loads((base / "manifest.json").read_text(encoding="utf8"))
        assert digest(base / "inputs.json") == source["input_manifest_sha256"]
        recorded = {Path(name).as_posix(): sha256 for name, sha256 in source["panel_inputs"].items()}
        for name in PANEL_INPUTS:
            assert digest(base / name) == recorded[name], name
    data, candidates = panel(base, weekly_samples)
    artifact.mkdir(parents=True, exist_ok=True)
    if any(artifact.iterdir()):
        raise FileExistsError(artifact)
    data = data.with_columns(pl.when(pl.col("eligible")).then(pl.col("target")).alias("target"))
    frame = data.to_pandas()
    predictions, folds = [], []
    for year in config["oos_years"]:
        pred, metadata = fit_fold(frame, candidates, year, shift, config, artifact, adjusted=mode == "adjusted")
        predictions.append(pred)
        folds.append(metadata)
        print(year, "frozen", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    assert not pred.duplicated(KEY).any()
    assert pred.loc[pred["eligible"], ["lgbm", "without_vrb", "ridge"]].notna().all().all()
    pred.to_parquet(output / "predictions.parquet", index=False)
    weekly = summarize(pred, ["lgbm", "without_vrb", "ridge", "vrb_v1"])
    weekly.to_csv(output / "weekly_metrics.csv")
    save_json(output / "folds.json", folds)
    coverage = data.group_by(pl.col("trade_date").str.slice(0, 4).alias("year")).agg(
        pl.col("trade_date").n_unique().alias("weeks"),
        pl.col("stock_code").n_unique().alias("securities"),
        pl.len().alias("candidate_rows"),
        pl.col("eligible").sum().alias("signal_eligible"),
        pl.col("target").count().alias("label_eligible"),
        (pl.col("entry_open").is_null() | pl.col("exit_open").is_null()).sum().alias("missing_open_endpoint"),
        pl.col("unresolved_action").sum().alias("unresolved_action"),
        pl.col("label_members").min().alias("min_benchmark_return_count"),
    ).sort("year")
    coverage.write_csv(output / "sample_coverage.csv")
    manifest = dict(model_id="lgbm", version=version, run_id=output.name, config=config, shift_weeks=shift,
        code={str(path.relative_to(ROOT)): digest(path) for path in
              [*HERE.glob("*.py"), HERE / "config.json", *list((ROOT / "scripts").glob("sftp_low_frequency*.py")),
               ROOT / "scripts/worldquant_alpha101.py", *list((ROOT / "docs/factors").glob("*.json"))]},
        versions=dict(lightgbm=lgb.__version__, polars=pl.__version__, numpy=np.__version__,
                      pandas=pd.__version__, sklearn=sklearn.__version__, python=sys.version),
        input_manifest=str((base / "inputs.json").relative_to(ROOT)),
        input_manifest_sha256=digest(base / "inputs.json"),
        units=dict(weight_pct="percentage points", opening_prices="CNY per share",
                   cash_dividend="pre-tax CNY per share", target=(
                       "decimal next rebalance open to following rebalance open, less observed member mean"
                       if weekly_samples else "decimal d+1 open to d+6 open individual total return"),
                   volume="shares", amount="CNY", cap="CNY"),
        panel_inputs={name: digest(base / name) for name in PANEL_INPUTS},
        weekly_samples=({"path": weekly_samples.relative_to(ROOT).as_posix(), "sha256": digest(weekly_samples)}
                        if weekly_samples else None),
        sample_metadata={str(item["year"]): item["ranges"] for item in folds},
        sample_counts=dict(rows=len(frame), weeks=int(frame["trade_date"].nunique()),
                           stocks=int(frame["stock_code"].nunique()), signal_eligible=int(frame["eligible"].sum()),
                           label_eligible=int(frame["target"].notna().sum())),
        features={str(item["year"]): item["lgbm"]["features"] for item in folds},
        artifacts={path.name: digest(path) for path in artifact.iterdir()},
        outputs={path.name: digest(path) for path in output.iterdir() if path.suffix in {".parquet", ".csv", ".json"}})
    save_json(output / "manifest.json", manifest)
    save_json(artifact / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["base", "shift", "adjusted"])
    parser.add_argument("--version")
    parser.add_argument("--tree-size", nargs=2, type=int, metavar=("DEPTH", "LEAVES"))
    parser.add_argument("--weekly-samples", type=Path)
    args = parser.parse_args()
    main(args.base.resolve(), args.output.resolve(), args.mode, args.version, args.tree_size,
         args.weekly_samples.resolve() if args.weekly_samples else None)
