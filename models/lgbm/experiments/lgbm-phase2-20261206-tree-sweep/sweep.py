"""Fit three progressively smaller LightGBM models on the same weekly panel."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
CONTROL = OUT.parents[3] / "outputs/lgbm-phase2-20261206-4x15"
sys.path.insert(0, str(CONTROL))

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from train_smaller import ROOT, bootstrap, read, tree_depth
from train import KEY, digest, learner, panel, rank_ic, save_json, split, transform


def main():
    protocol = read(OUT / "protocol.json")
    control = read(CONTROL / "manifest.json")
    source_artifact = ROOT / "artifacts/models/lgbm" / control["version"]
    assert control == read(source_artifact / "manifest.json")
    phase2_manifest = ROOT / control["control_manifest"]
    assert digest(phase2_manifest) == control["control_manifest_sha256"]
    for directory, hashes in ((ROOT, control["input_hashes"]), (CONTROL, control["outputs"]),
                              (ROOT, control["code"]), (source_artifact, control["artifacts"])):
        for name, expected in hashes.items():
            assert digest(directory / name) == expected, name
    assert control["dataset_version"] == "2026-12-05"

    sizes = protocol["tree_sizes"]
    artifacts = {
        size: ROOT / f"artifacts/models/lgbm/20261206-depth{depth}-leaf{leaves}-phase2"
        for size, (depth, leaves) in sizes.items()
    }
    assert not (OUT / "manifest.json").exists() and all(not p.exists() for p in artifacts.values())
    data, _ = panel(ROOT / "outputs/lgbm-month-end-20261206",
                    ROOT / "outputs/lgbm-weekly-excess-20261206/samples.parquet")
    frame = data.with_columns(pl.when(pl.col("eligible")).then(pl.col("target")).alias("target")).to_pandas()
    frame[KEY] = frame[KEY].astype(str)
    pred = pd.read_parquet(CONTROL / "predictions.parquet").set_index(KEY, verify_integrity=True)
    for path in artifacts.values():
        path.mkdir(parents=True)
    folds = []
    for ref in read(CONTROL / "folds.json"):
        year = ref["year"]
        config = control["config"]
        _, _, fit, future = split(frame, year, 0, config)
        assert len(fit) == ref["refit"]["rows"] and fit.exit.max() == ref["refit"]["label_end"]
        assert fit.exit.max() < future.trade_date.min()
        future = future.set_index(KEY, verify_integrity=True)
        pd.testing.assert_frame_equal(future[["target", "eligible"]], pred.loc[future.index, ["target", "eligible"]])
        test = future.loc[future.eligible]
        state = read(source_artifact / f"{year}-lgbm-preprocess.json")
        assert state["features"] == ref["features"] and "vrb_v1" in state["features"]
        x, test_x = transform(fit, state), transform(test, state)
        prior_model = lgb.Booster(model_file=str(source_artifact / f"{year}-lgbm.txt"))
        np.testing.assert_allclose(prior_model.predict(test_x), pred.loc[test.index, "lgbm_4x15"], rtol=0, atol=1e-12)
        n = protocol["rounds_by_prediction_year"][str(year)]
        assert n == ref["trees"]
        for size, (depth, leaves) in sizes.items():
            config_size = config | {"max_depth": depth, "num_leaves": leaves}
            booster = learner(config_size, ref["min_child_samples"], n).fit(
                x, fit.target, feature_name=state["features"]).booster_
            path = artifacts[size] / f"{year}-lgbm.txt"
            booster.save_model(str(path))
            frozen = lgb.Booster(model_file=str(path))
            scored = frozen.predict(test_x)
            np.testing.assert_allclose(scored, booster.predict(test_x), rtol=0, atol=1e-12)
            pred.loc[test.index, f"lgbm_{size}"] = scored
            trees = frozen.dump_model()["tree_info"]
            actual_depth = max(tree_depth(t["tree_structure"]) for t in trees)
            actual_leaves = max(t["num_leaves"] for t in trees)
            assert len(trees) == n and actual_depth <= depth and actual_leaves <= leaves
            save_json(artifacts[size] / f"{year}-lgbm-preprocess.json", state)
            folds.append(dict(year=year, size=size, trees=n, max_depth_observed=actual_depth,
                              max_leaves_observed=actual_leaves, total_leaves=sum(t["num_leaves"] for t in trees),
                              refit=ref["refit"], test=ref["test"], features=state["features"],
                              gain=dict(zip(state["features"], frozen.feature_importance(importance_type="gain").tolist()))))
            print(year, size, n, "trees frozen and verified", flush=True)

    new_models = [f"lgbm_{s}" for s in sizes]
    models = ["small_multi", "lgbm_4x15", *new_models, "ridge"]
    assert pred.loc[pred.eligible, models].notna().all().all()
    assert pred.loc[~pred.eligible, new_models].isna().all().all()
    common = pred.loc[pred.eligible & pred.target.notna()].reset_index()
    weekly = rank_ic(common, models)
    weekly.index.name = "trade_date"
    weekly["rows"] = common.groupby("trade_date").size()
    archived = pd.read_csv(CONTROL / "weekly_rank_ic.csv", dtype={"trade_date": str}).set_index("trade_date")
    assert weekly.index.equals(archived.index) and weekly[models].notna().all().all()
    columns = ["small_multi", "lgbm_4x15", "ridge", "rows"]
    np.testing.assert_allclose(weekly[columns], archived[columns], rtol=0, atol=1e-12)
    assert dict(rows=len(common), weeks=len(weekly)) == control["common"]
    pairs = list(zip(new_models, ["lgbm_4x15", *new_models[:-1]]))
    pairs += [(name, "ridge") for name in new_models]
    pairs += [(name, "lgbm_4x15") for name in new_models[1:]]
    for a, b in pairs:
        weekly[f"{a}_minus_{b}"] = weekly[a] - weekly[b]
    plan = control["protocol"]["bootstrap"]
    rng = np.random.default_rng(plan["seed"])
    block = plan["block_weeks"]
    metrics, paired = [], []
    for period in ("all", *map(str, control["config"]["oos_years"])):
        wk = weekly if period == "all" else weekly[weekly.index.str.startswith(period)]
        rows = common if period == "all" else common[common.trade_date.str.startswith(period)]
        for name in models:
            metrics.append(dict(period=period, model=name, weeks=len(wk), rows=len(rows),
                                rank_ic=wk[name].mean(), mse=((rows[name] - rows.target)**2).mean()))
        starts = rng.integers(len(wk), size=(plan["replicates"], (len(wk) + block - 1)//block))
        for a, b in pairs:
            diff = wk[f"{a}_minus_{b}"]
            low, high = bootstrap(diff.to_numpy(), block, starts)
            paired.append(dict(period=period, model=a, reference=b, weeks=len(wk), rows=len(rows),
                               delta_rank_ic=diff.mean(), ci_low=low, ci_high=high))
    pred.reset_index().to_parquet(OUT / "predictions.parquet", index=False)
    weekly.to_csv(OUT / "weekly_rank_ic.csv")
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired_comparisons.csv", index=False)
    save_json(OUT / "folds.json", folds)

    source_files = [Path(__file__).resolve(), CONTROL / "train_smaller.py",
                    *[ROOT / name for name in control["code"] if name !=
                      (CONTROL / "train_smaller.py").relative_to(ROOT).as_posix()],
                    phase2_manifest.parent / "run.py"]
    manifest = dict(model_id="lgbm", run_id=OUT.name, dataset_version=control["dataset_version"],
                    protocol=protocol, bootstrap=plan, common=control["common"], versions=control["versions"],
                    control_manifest=(CONTROL / "manifest.json").relative_to(ROOT).as_posix(),
                    control_manifest_sha256=digest(CONTROL / "manifest.json"), inputs=control["input_hashes"],
                    code={p.relative_to(ROOT).as_posix(): digest(p) for p in source_files},
                    outputs={p.name: digest(p) for p in OUT.iterdir() if p.suffix in (".json", ".csv", ".parquet")})
    manifest["versions"] = manifest["versions"] | {"python": sys.version, "lightgbm": lgb.__version__}
    manifest["models"] = {}
    for size, path in artifacts.items():
        depth, leaves = sizes[size]
        registration = dict(version=path.name, config=control["config"] | {"max_depth": depth, "num_leaves": leaves},
                            features={str(f["year"]): f["features"] for f in folds if f["size"] == size},
                            path=path.relative_to(ROOT).as_posix(),
                            artifacts={p.name: digest(p) for p in path.iterdir()})
        save_json(path / "manifest.json", (manifest | registration) | {"run_manifest":
                    (OUT / "manifest.json").relative_to(ROOT).as_posix(), "models": None})
        manifest["models"][size] = registration | {"manifest_sha256": digest(path / "manifest.json")}
    save_json(OUT / "manifest.json", manifest)


if __name__ == "__main__":
    main()
