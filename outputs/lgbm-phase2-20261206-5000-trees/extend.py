"""Extend the frozen phase-two tree-count experiment to 5,000 boosting rounds."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
LOW = OUT.with_name("lgbm-phase2-20261206-more-trees")
sys.path.insert(0, str(OUT.with_name("lgbm-phase2-20261206-tree-sweep")))

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from sweep import ROOT, bootstrap, read
from train import KEY, digest, learner, panel, rank_ic, save_json, split, transform


def main():
    prior = read(LOW / "manifest.json")
    protocol = read(OUT / "protocol.json")
    levels = protocol["rounds"]
    sizes = protocol["sizes"]
    assert prior["dataset_version"] == "2026-12-05"
    for folder, hashes in ((ROOT, prior["inputs"]), (ROOT, prior["code"]),
                           (LOW, prior["outputs"])):
        for name, expected in hashes.items():
            assert digest(folder / name) == expected, name
    assert digest(ROOT / prior["control_manifest"]) == prior["control_manifest_sha256"]
    source_models = {size: prior["models"][size] for size in sizes}
    for source in source_models.values():
        folder = ROOT / source["path"]
        assert digest(folder / "manifest.json") == source["manifest_sha256"]
        for name, expected in source["artifacts"].items():
            assert digest(folder / name) == expected, name
    artifacts = {size: ROOT / f"artifacts/models/lgbm/20261206-depth{depth}-leaf{leaves}-5000trees"
                 for size, (depth, leaves) in sizes.items()}
    assert not (OUT / "manifest.json").exists() and all(not path.exists() for path in artifacts.values())
    data, _ = panel(ROOT / "outputs/lgbm-month-end-20261206",
                    ROOT / "outputs/lgbm-weekly-excess-20261206/samples.parquet")
    frame = data.with_columns(pl.when(pl.col("eligible")).then(pl.col("target")).alias("target")).to_pandas()
    frame[KEY] = frame[KEY].astype(str)
    preset = ["ridge", *[f"lgbm_{size}" for size in sizes]]
    old_scores = [f"{size}_1000" for size in sizes]
    archive = pd.read_parquet(LOW / "predictions.parquet", columns=[*KEY, "eligible", "target", *preset, *old_scores])
    archive = archive.set_index(KEY, verify_integrity=True)
    pred = archive.drop(columns=old_scores).copy()
    sources = {size: read(ROOT / source_models[size]["path"] / "manifest.json") for size in sizes}
    for path in artifacts.values():
        path.mkdir(parents=True)
    folds = []
    for year in (2023, 2024, 2025):
        _, _, fit, future = split(frame, year, 0, sources["2x3"]["config"])
        future = future.set_index(KEY, verify_integrity=True)
        pd.testing.assert_frame_equal(future[["target", "eligible"]], pred.loc[future.index, ["target", "eligible"]])
        assert fit.exit.max() < future.index.get_level_values("trade_date").min()
        test = future.loc[future.eligible]
        for size, (depth, leaves) in sizes.items():
            source = ROOT / source_models[size]["path"]
            config = sources[size]["config"]
            assert (config["max_depth"], config["num_leaves"]) == (depth, leaves)
            state = read(source / f"{year}-lgbm-preprocess.json")
            assert "vrb_v1" in state["features"]
            model = learner(config, config["min_child_samples"], max(levels)).fit(
                transform(fit, state), fit.target, feature_name=state["features"]).booster_
            assert model.num_trees() == max(levels)
            destination = artifacts[size]
            file = destination / f"{year}-lgbm.txt"
            model.save_model(str(file))
            save_json(destination / f"{year}-lgbm-preprocess.json", state)
            frozen = lgb.Booster(model_file=str(file))
            test_x = transform(test, state)
            assert frozen.num_trees() == max(levels) and frozen.feature_name() == state["features"]
            np.testing.assert_allclose(frozen.predict(test_x), model.predict(test_x), rtol=0, atol=1e-12)
            for n in levels:
                name = f"{size}_{n}"
                scores = frozen.predict(test_x, num_iteration=n)
                pred.loc[test.index, name] = scores
                if name in old_scores:
                    np.testing.assert_allclose(scores, archive.loc[test.index, name], rtol=0, atol=1e-12)
            folds.append(dict(year=year, size=size, fit_rows=len(fit),
                              fit_start=fit.trade_date.min(), fit_end=fit.trade_date.max(),
                              label_end=fit.exit.max(), test_start=test.index.get_level_values("trade_date").min(),
                              test_end=test.index.get_level_values("trade_date").max(),
                              features=state["features"], rounds=frozen.num_trees()))
            print(year, size, "5,000 trees trained, frozen and verified", flush=True)

    models = preset + [f"{s}_{n}" for s in sizes for n in levels]
    assert pred.loc[pred.eligible, models].notna().all().all()
    assert pred.loc[~pred.eligible, models].isna().all().all()
    common = pred.loc[pred.eligible & pred.target.notna()].reset_index()
    weekly = rank_ic(common, models).rename_axis("trade_date")
    assert weekly.notna().all().all()
    weekly["rows"] = common.groupby("trade_date").size()
    assert dict(rows=len(common), weeks=len(weekly)) == prior["common"]
    plan = prior["bootstrap"]
    block = plan["block_weeks"]
    rng = np.random.default_rng(plan["seed"])
    metrics, paired = [], []
    for period in ("all", "2023", "2024", "2025"):
        wk = weekly if period == "all" else weekly[weekly.index.str.startswith(period)]
        rows = common if period == "all" else common[common.trade_date.str.startswith(period)]
        for name in models:
            metrics.append(dict(period=period, model=name, weeks=len(wk), rows=len(rows),
                                rank_ic=wk[name].mean(), mse=((rows[name] - rows.target)**2).mean()))
        starts = rng.integers(len(wk), size=(plan["replicates"], (len(wk) + block - 1)//block))
        for size in sizes:
            cols = [f"{size}_{n}" for n in levels]
            pairs = list(zip(cols[1:], cols[:-1])) + [(name, cols[0]) for name in cols[1:]]
            pairs += [(name, f"lgbm_{size}") for name in cols] + [(name, "ridge") for name in cols]
            for a, b in dict.fromkeys(pairs):
                diff = wk[a] - wk[b]
                low, high = bootstrap(diff.to_numpy(), block, starts)
                paired.append(dict(period=period, size=size, model=a, reference=b, rows=len(rows), weeks=len(wk),
                                   delta_rank_ic=diff.mean(), ci_low=low, ci_high=high))
    pred.reset_index().to_parquet(OUT / "predictions.parquet", index=False)
    weekly.to_csv(OUT / "weekly_rank_ic.csv")
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired_comparisons.csv", index=False)
    save_json(OUT / "folds.json", folds)
    result = dict(model_id="lgbm", run_id=OUT.name, dataset_version=prior["dataset_version"],
                  protocol=protocol, common=prior["common"], bootstrap=plan, inputs=prior["inputs"],
                  control_manifest=(LOW / "manifest.json").relative_to(ROOT).as_posix(),
                  control_manifest_sha256=digest(LOW / "manifest.json"), source_models=source_models,
                  code={**prior["code"], Path(__file__).resolve().relative_to(ROOT).as_posix(): digest(Path(__file__))},
                  outputs={p.name: digest(p) for p in OUT.iterdir() if p.suffix in (".json", ".csv", ".parquet")})
    result["models"] = {}
    for size, path in artifacts.items():
        config = sources[size]["config"] | {"boosting_rounds": [max(levels)]}
        registration = dict(version=path.name, path=path.relative_to(ROOT).as_posix(), config=config,
                            versions=sources[size]["versions"] | {"python": sys.version, "lightgbm": lgb.__version__},
                            features={str(f["year"]): f["features"] for f in folds if f["size"] == size},
                            artifacts={p.name: digest(p) for p in path.iterdir()})
        save_json(path / "manifest.json", (result | registration) | {"models": None})
        result["models"][size] = registration | {"manifest_sha256": digest(path / "manifest.json")}
    save_json(OUT / "manifest.json", result)


if __name__ == "__main__":
    main()
