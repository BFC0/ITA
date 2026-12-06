"""Read back phase-two artifacts and independently recompute the reported metrics."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run import OUT, ROOT, digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify():
    manifest = read(OUT / "manifest.json")
    artifact = ROOT / "artifacts/models/lgbm" / manifest["version"]
    assert read(artifact / "manifest.json") == manifest
    for location, group in ((OUT, "outputs"), (artifact, "artifacts"), (ROOT, "inputs"), (ROOT, "code")):
        for file, sha in manifest[group].items():
            assert digest(location / file) == sha, file
    pred = pd.read_parquet(OUT / "predictions.parquet")
    assert not pred.duplicated(["trade_date", "stock_code"]).any()
    assert (pred.trade_date < pred.entry).all() and (pred.entry < pred.exit).all()
    assert (pred.snapshot_date < pred.trade_date).all()
    assert (pred.month_end.dropna() < pred.loc[pred.month_end.notna(), "trade_date"]).all()
    trials = pd.read_csv(OUT / "validation_trials.csv")
    assert len(trials) == 48 and not trials.duplicated(["year", "shift_weeks", "size", "rounds"]).any()
    for fold in read(OUT / "folds.json"):
        year = fold["year"]
        assert fold["refit"]["label_end"] < fold["test"]["start"]
        selected = fold["models"]
        segments = fold["segments"]
        assert segments["52"]["validation"]["end"] < segments["0"]["validation"]["start"]
        for segment in segments.values():
            assert segment["fit"]["label_end"] < segment["validation"]["start"]
            assert segment["validation"]["label_end"] < segment["validation_cutoff"]
        for name, model in selected.items():
            if name.endswith("fixed_without_vrb"):
                size = model["size"]
                control = selected[f"{size}_multi"]
                assert model["rounds"] == control["rounds"]
                assert model["min_child_samples"] == control["min_child_samples"]
                assert model["features"] == [f for f in control["features"] if f != "vrb_v1"]
                continue
            options = trials[(trials.year == year) & (trials["size"] == model["size"])]
            n_segments = 2 if name.endswith("multi") else 1
            if n_segments == 1:
                options = options[options.shift_weeks == (52 if name.endswith("early") else 0)]
            if name in ("small_mse", "small_ic"):
                options = options[options.rounds.isin([100, 250])]
            aggregated = options.groupby("rounds", as_index=False).agg(
                rank_ic=("rank_ic", "mean"), mse=("mse", "mean"), valid=("rank_ic", "count"))
            if name == "small_mse":
                best = aggregated.sort_values(["mse", "rounds"]).iloc[0]
            else:
                best = aggregated[aggregated.valid == n_segments].sort_values(
                    ["rank_ic", "mse", "rounds"], ascending=[False, True, True]).iloc[0]
            assert model["rounds"] == best.rounds, (year, name)
        for size in ("small", "large"):
            columns = selected[f"{size}_multi"]["features"]
            stand = read(artifact / f"{year}-preprocess.json")
            reduced = read(artifact / f"{year}-preprocess-without-vrb.json")
            assert all(reduced[k] == [v for f, v in zip(columns, values) if f != "vrb_v1"]
                       for k, values in stand.items())
            for variant in (f"{size}_multi", f"{size}_fixed_without_vrb"):
                record = selected[variant]
                booster = lgb.Booster(model_file=str(artifact / record["file"]))
                assert booster.feature_name() == record["features"]
                assert booster.num_trees() == record["rounds"]

    metrics = pd.read_csv(OUT / "metrics.csv", dtype={"period": str})
    pairs = pd.read_csv(OUT / "paired_comparisons.csv", dtype={"period": str})
    weekly = pd.read_csv(OUT / "weekly_rank_ic.csv", dtype={"trade_date": str}).set_index("trade_date")
    models = metrics.model.unique().tolist()
    assert pred.loc[pred.eligible, models].notna().all().all()
    common = pred.loc[pred.eligible & pred.target.notna()]
    assert (len(common), len(weekly)) == (76820, 154)
    independent = pd.DataFrame({
        date: {model: spearmanr(group[model], group.target).statistic for model in models}
        for date, group in common.groupby("trade_date")
    }).T
    np.testing.assert_allclose(weekly[models], independent[models], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(weekly.rows, common.groupby("trade_date").size())
    for row in metrics.itertuples():
        labels = common if row.period == "all" else common[common.trade_date.str.startswith(row.period)]
        stats = independent if row.period == "all" else independent.loc[independent.index.str.startswith(row.period)]
        assert (len(labels), len(stats)) == (row.rows, row.weeks)
        np.testing.assert_allclose(row.rank_ic, stats[row.model].mean(), atol=1e-12)
        np.testing.assert_allclose(row.mse, ((labels[row.model] - labels.target)**2).mean(), atol=1e-12)
    plan = manifest["protocol"]["bootstrap"]
    rng = np.random.default_rng(plan["seed"])
    block = plan["block_weeks"]
    for period, table in pairs.groupby("period", sort=False):
        stats = independent if period == "all" else independent.loc[independent.index.str.startswith(period)]
        starts = rng.integers(len(stats), size=(plan["replicates"], (len(stats) + block - 1) // block))
        indices = np.stack([(starts + offset) % len(stats) for offset in range(block)], axis=-1)
        indices = indices.reshape(plan["replicates"], -1)[:, :len(stats)]
        for row in table.itertuples():
            diff = (stats[row.model] - stats[row.reference]).to_numpy()
            if period == "all":
                np.testing.assert_allclose(weekly[f"{row.model}_minus_{row.reference}"], diff, atol=1e-12)
            np.testing.assert_allclose(row.delta_rank_ic, diff.mean(), atol=1e-12)
            np.testing.assert_allclose([row.ci_low, row.ci_high],
                                       np.percentile(diff[indices].mean(axis=1), [2.5, 97.5]), atol=1e-12)
    print("Verified hashes, 48 trials and fold choices, fixed ablations, 76,820 rows, 154 weeks and all reported metrics.")


if __name__ == "__main__":
    verify()
