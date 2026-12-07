"""Reproduce phase-two predictive comparisons on the registered proxy panel."""
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
sys.path.insert(0, str(ROOT / "models/lgbm"))

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import scipy
import sklearn
from sklearn.linear_model import Ridge

from report import verified
from train import KEY, PANEL_INPUTS, digest, fit_preprocess, learner, panel, rank_ic, save_json, split, transform


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def choose(segments, rounds, metric="rank_ic"):
    scores = {n: np.array([segment[n] for segment in segments]) for n in rounds}
    if metric == "mse":
        return min(rounds, key=lambda n: (scores[n][:, 1].mean(), n))
    eligible = [n for n in rounds if np.isfinite(scores[n]).all()]
    return min(eligible, key=lambda n: (-scores[n][:, 0].mean(), scores[n][:, 1].mean(), n))


def verify_inputs(base, original, small, preflight):
    records = preflight["verified_input_records"]
    paths = {
        base / "inputs.json": records["input_manifest_sha256"],
        original / "samples.parquet": records["weekly_samples_sha256"],
        original / "monthly_factor_timing.parquet": records["monthly_factor_timing_sha256"],
    }
    inputs = read(base / "inputs.json")
    combined = read(ROOT / "outputs/combined-data-20261205/manifest.json")
    assert inputs["dataset_version"] == preflight["dataset_version"]
    for group in ("db", "ref"):
        record = inputs[group]
        assert record["sha256"] == combined["zip_sha256"]
        paths[ROOT / record["package"]] = record["sha256"]
        for name, entry in record["tables"].items():
            member = name if group == "db" else f"ref_data/{name}"
            assert entry["sha256"] == combined["members"][member]["sha256"]
            paths[base / "input" / group / name] = entry["sha256"]
    for name, entry in inputs["benchmark"]["files"].items():
        if name.endswith(".parquet"):
            paths[ROOT / "data/benchmarks/csi500" / name] = entry["sha256"]
    manifest = read(base / "manifest.json")
    recorded = {Path(name).as_posix(): sha for name, sha in manifest["panel_inputs"].items()}
    for name in PANEL_INPUTS:
        paths[base / name] = recorded[name]
    for manifest in (read(original / "manifest.json"), read(small / "manifest.json")):
        assert manifest["weekly_samples"]["sha256"] == records["weekly_samples_sha256"]
        assert manifest["input_manifest_sha256"] == records["input_manifest_sha256"]
        assert {Path(name).as_posix(): sha for name, sha in manifest["panel_inputs"].items()} == {name: recorded[name] for name in PANEL_INPUTS}
    for path, sha in paths.items():
        assert digest(path) == sha, path
    return {path.relative_to(ROOT).as_posix(): sha for path, sha in paths.items()}


def ranges(data):
    return dict(start=data.trade_date.min(), end=data.trade_date.max(), label_end=data.exit.max(),
                weeks=int(data.trade_date.nunique()), rows=len(data))


def fold(frame, features, year, config, protocol, artifact):
    trial_rows, segments = [], {}
    rounds = protocol["expanded_rounds"]
    sizes = {name: config | dict(max_depth=depth, num_leaves=leaves)
             for name, (depth, leaves) in protocol["tree_sizes"].items()}
    minimum = config["min_child_samples"]
    late, early = protocol["validation_shifts_weeks"]
    for shift in (late, early):
        fit, val, refit, future = split(frame, year, shift, config)
        history_dates = sorted(frame.loc[(frame.trade_date >= str(year - config["training_years"]))
                                         & (frame.trade_date < str(year)), "trade_date"].unique())
        valid_end = history_dates[-shift] if shift else future.trade_date.min()
        assert fit.exit.max() < val.trade_date.min() and val.exit.max() < valid_end
        assert refit.exit.max() < future.trade_date.min()
        state, audit = fit_preprocess(fit, features, config, True)
        a, b = transform(fit, state), transform(val, state)
        scored = val[["trade_date", "target"]].copy()
        segments[shift] = dict(fit=ranges(fit), validation=ranges(val), validation_cutoff=valid_end,
                               preprocessing=state, selection=audit, scores={})
        for size, tree in sizes.items():
            model = learner(tree, minimum, max(rounds)).fit(a, fit.target, feature_name=state["features"])
            columns = [str(n) for n in rounds]
            for n in rounds:
                scored[str(n)] = model.booster_.predict(b, num_iteration=n)
            ic = rank_ic(scored, columns)
            scores = {}
            for n in rounds:
                average = float(ic[str(n)].mean())
                mse = float(((scored[str(n)] - scored.target) ** 2).mean())
                scores[n] = (average, mse)
                trial_rows.append(dict(year=year, shift_weeks=shift, size=size, rounds=n,
                                       rank_ic=average, mse=mse, rank_ic_weeks=int(ic[str(n)].count())))
            segments[shift]["scores"][size] = scores
        print(year, "validation", shift, "done", flush=True)
    assert segments[early]["validation"]["end"] < segments[late]["validation"]["start"]

    state, audit = fit_preprocess(refit, features, config, True)
    train_x = transform(refit, state)
    eligible = future.eligible
    test_x = transform(future.loc[eligible], state)
    scores = {size: [segments[s]["scores"][size] for s in (late, early)] for size in sizes}
    original = protocol["original_rounds"]
    selections = {
        "small_mse": ("small", choose(scores["small"][:1], original, "mse")),
        "small_ic": ("small", choose(scores["small"][:1], original)),
        "small_late": ("small", choose(scores["small"][:1], rounds)),
        "small_early": ("small", choose(scores["small"][1:], rounds)),
        "small_multi": ("small", choose(scores["small"], rounds)),
        "large_multi": ("large", choose(scores["large"], rounds)),
    }
    for size in sizes:
        selections[f"{size}_fixed_without_vrb"] = selections[f"{size}_multi"]
    prediction = future[[*KEY, "eligible", "target", "entry", "exit", "snapshot_date", "month_end", "vrb_v1"]].copy()
    ridge = Ridge(alpha=config["ridge_alpha"]).fit(train_x, refit.target)
    prediction.loc[eligible, "ridge"] = ridge.predict(test_x)
    save_json(artifact / f"{year}-ridge.json", dict(coef=ridge.coef_.tolist(), intercept=float(ridge.intercept_)))
    save_json(artifact / f"{year}-preprocess.json", state)
    vrb = state["features"].index("vrb_v1")
    kept = [i for i in range(len(state["features"])) if i != vrb]
    no_vrb = {name: [values[i] for i in kept] for name, values in state.items()}
    save_json(artifact / f"{year}-preprocess-without-vrb.json", no_vrb)
    trained = {}
    model_info = {}
    for name, (size, n) in selections.items():
        drop = name.endswith("fixed_without_vrb")
        key = (size, n, drop)
        if key not in trained:
            x, test, st = (train_x[:, kept], test_x[:, kept], no_vrb) if drop else (train_x, test_x, state)
            model = learner(sizes[size], minimum, n).fit(x, refit.target, feature_name=st["features"])
            path = artifact / f"{year}-{name}.txt"
            model.booster_.save_model(str(path))
            score = model.booster_.predict(test)
            frozen = lgb.Booster(model_file=str(path))
            np.testing.assert_allclose(frozen.predict(test), score, rtol=0, atol=1e-12)
            trained[key] = path.name, score, dict(zip(st["features"],
                                                    frozen.feature_importance(importance_type="gain").tolist()))
            if name in ("small_multi", "large_multi") or (
                not drop and (size, n) == selections[f"{size}_multi"]
            ):
                prediction.loc[eligible, f"{size}_vrb_shap"] = frozen.predict(test, pred_contrib=True)[:, vrb]
        path, score, gain = trained[key]
        prediction.loc[eligible, name] = score
        model_info[name] = dict(size=size, rounds=n, min_child_samples=minimum, file=path,
                                features=list(gain), gain=gain)
    for segment in segments.values():
        segment.pop("scores")
    return prediction, dict(year=year, segments=segments, refit=ranges(refit), test=ranges(future),
                            refit_selection=audit, models=model_info), trial_rows


def bootstrap(diff, block, indices):
    assert len(diff) > block
    sampled = (indices[:, :, None] + np.arange(block)) % len(diff)
    means = diff[sampled.reshape(len(indices), -1)[:, :len(diff)]].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main():
    protocol = read(OUT / "protocol.json")
    preflight_path = ROOT / "outputs/lgbm-timing-preflight-20261206/preflight.json"
    preflight = read(preflight_path)
    base = ROOT / "outputs/lgbm-month-end-20261206"
    original = ROOT / preflight["baseline_run"]
    small = ROOT / preflight["small_tree_baseline"]
    artifact = ROOT / "artifacts/models/lgbm/20261206-phase2-proxy"
    assert not (OUT / "manifest.json").exists()
    inputs = verify_inputs(base, original, small, preflight)
    archived = {}
    for size, path in (("large", original), ("small", small)):
        old, _, manifest = verified(path)
        archived[size] = old.select(*KEY, "target", "eligible", "lgbm", "without_vrb")
        inputs[(path / "manifest.json").relative_to(ROOT).as_posix()] = digest(path / "manifest.json")
    data, features = panel(base, original / "samples.parquet")
    frame = data.with_columns(pl.when(pl.col("eligible")).then(pl.col("target")).alias("target")).to_pandas()
    assert len(frame) == preflight["scope"]["candidate_security_weeks"]
    config = read(ROOT / "models/lgbm/config.json")
    artifact.mkdir(parents=True)
    predictions, folds, trials = [], [], []
    for year in config["oos_years"]:
        p, metadata, validation = fold(frame, features, year, config, protocol, artifact)
        predictions.append(p)
        folds.append(metadata)
        trials.extend(validation)
        print(year, "refit done", flush=True)
    pred = pl.from_pandas(pd.concat(predictions, ignore_index=True)).sort(KEY)
    for size, old in archived.items():
        assert pred.select(*KEY, "target", "eligible").equals(old.select(*KEY, "target", "eligible"))
        pred = pred.join(old.select(*KEY, pl.col("lgbm").alias(f"{size}_archive"),
                                    pl.col("without_vrb").alias(f"{size}_archive_without_vrb")), on=KEY, validate="1:1")
    models = ["ridge", *folds[0]["models"], *[f"{s}_archive{suffix}" for s in archived for suffix in ("", "_without_vrb")]]
    eligible = pred.filter("eligible")
    assert eligible.select(pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in models]).all()).item()
    common = eligible.filter(pl.col("target").is_finite())
    assert common.height == preflight["scope"]["baseline_common_oos_security_weeks"]
    pred.write_parquet(OUT / "predictions.parquet")
    common = common.to_pandas()
    weekly = rank_ic(common, models)
    counts = common.groupby("trade_date").size()
    assert weekly.notna().all().all() and len(weekly) == preflight["scope"]["baseline_common_oos_weeks"]
    metrics, comparisons, differences = [], [], pd.DataFrame(index=weekly.index)
    pairs = [(m, "ridge") for m in models if m != "ridge" and "without_vrb" not in m]
    pairs += [("small_ic", "small_mse"), ("small_multi", "small_late"), ("small_multi", "small_early"),
              ("small_multi", "small_ic"), ("small_early", "small_late"), ("small_multi", "large_multi")]
    for size in archived:
        pairs += [(f"{size}_multi", f"{size}_fixed_without_vrb"), (f"{size}_archive", f"{size}_archive_without_vrb")]
    block = protocol["bootstrap"]["block_weeks"]
    rep = protocol["bootstrap"]["replicates"]
    rng = np.random.default_rng(protocol["bootstrap"]["seed"])
    for period in ("all", *map(str, config["oos_years"])):
        w = weekly if period == "all" else weekly.loc[weekly.index.str.startswith(period)]
        labels = common if period == "all" else common.loc[common.trade_date.str.startswith(period)]
        for model in models:
            metrics.append(dict(period=period, model=model, weeks=len(w), rows=len(labels),
                                rank_ic=w[model].mean(), mse=((labels[model] - labels.target)**2).mean()))
        indices = rng.integers(len(w), size=(rep, (len(w) + block - 1)//block))
        for a, b in pairs:
            diff = w[a] - w[b]
            lo, hi = bootstrap(diff.to_numpy(), block, indices)
            comparisons.append(dict(period=period, model=a, reference=b, weeks=len(w), rows=len(labels),
                                    delta_rank_ic=diff.mean(), ci_low=lo, ci_high=hi))
            if period == "all":
                differences[f"{a}_minus_{b}"] = diff
    weekly.index.name = differences.index.name = "trade_date"
    weekly.join(counts.rename("rows")).join(differences).to_csv(OUT / "weekly_rank_ic.csv")
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "paired_comparisons.csv", index=False)
    pd.DataFrame(trials).assign(rank_ic_rank=lambda t: t.groupby(["year", "shift_weeks", "size"])
        .rank_ic.rank(ascending=False, method="min")).to_csv(OUT / "validation_trials.csv", index=False)
    save_json(OUT / "folds.json", folds)
    coverage = pl.from_pandas(frame[[*KEY, "eligible", "target", "vrb_v1", "month_end"]]).group_by(
        pl.col("trade_date").str.slice(0, 4).alias("year")).agg(
        pl.len().alias("candidate_rows"), pl.col("trade_date").n_unique().alias("weeks"),
        pl.col("stock_code").n_unique().alias("stocks"), pl.col("eligible").sum().alias("signals"),
        pl.col("target").count().alias("usable_labels"),
        (pl.col("eligible") & pl.col("target").is_null()).sum().alias("eligible_missing_labels"),
        (pl.col("eligible") & pl.col("vrb_v1").is_finite()).sum().alias("eligible_with_vrb"),
        pl.col("month_end").count().alias("prior_month_records")
    ).sort("year")
    coverage.write_csv(OUT / "sample_coverage.csv")
    code = [Path(__file__).resolve(), preflight_path, ROOT / "docs/factors/sftp-low-frequency.json",
            *[ROOT / "models/lgbm" / n for n in ("train.py", "build_weekly.py", "report.py", "config.json")]]
    manifest = dict(model_id="lgbm", version=artifact.name, run_id=OUT.name, protocol=protocol, config=config,
                    dataset_version=protocol["dataset_version"], inputs=inputs,
                    features={str(f["year"]): f["models"]["small_multi"]["features"] for f in folds},
                    common=dict(rows=len(common), weeks=len(weekly)), code={p.relative_to(ROOT).as_posix(): digest(p) for p in code},
                    versions=dict(python=sys.version, lightgbm=lgb.__version__, polars=pl.__version__,
                                  numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                    outputs={p.name: digest(p) for p in OUT.iterdir() if p.suffix in (".json", ".csv", ".parquet")},
                    artifacts={p.name: digest(p) for p in artifact.iterdir()})
    save_json(OUT / "manifest.json", manifest)
    save_json(artifact / "manifest.json", manifest)


from sklearn.linear_model import Ridge

if __name__ == "__main__":
    main()

