"""Independently verify the frozen models and reported metrics."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from extend import OUT, ROOT, digest, read


def verify():
    manifest = read(OUT / "manifest.json")
    for folder, hashes in ((ROOT, manifest["inputs"]), (ROOT, manifest["code"]), (OUT, manifest["outputs"])):
        for file, expected in hashes.items():
            assert digest(folder / file) == expected, file
    for registration in manifest["models"].values():
        artifact = ROOT / registration["path"]
        assert digest(artifact / "manifest.json") == registration["manifest_sha256"]
        for file, expected in registration["artifacts"].items():
            assert digest(artifact / file) == expected, file
        for year, features in registration["features"].items():
            model = lgb.Booster(model_file=str(artifact / f"{year}-lgbm.txt"))
            assert model.num_trees() == max(manifest["protocol"]["rounds"]) and model.feature_name() == features
    prediction = pd.read_parquet(OUT / "predictions.parquet")
    assert not prediction.duplicated(["trade_date", "stock_code"]).any()
    common = prediction.loc[prediction.eligible & prediction.target.notna()]
    weekly = pd.read_csv(OUT / "weekly_rank_ic.csv", dtype={"trade_date": str}).set_index("trade_date")
    assert (len(common), len(weekly)) == (76820, 154)
    np.testing.assert_array_equal(weekly.rows, common.groupby("trade_date").size())
    metrics = pd.read_csv(OUT / "metrics.csv", dtype={"period": str})
    cols = metrics.model.unique().tolist()
    ranks = common.groupby("trade_date")[[*cols, "target"]].rank()
    for name in cols:
        independent = ranks.groupby(common.trade_date).apply(lambda g: g[name].corr(g.target))
        np.testing.assert_allclose(weekly[name], independent, rtol=0, atol=1e-12)
    pairs = pd.read_csv(OUT / "paired_comparisons.csv", dtype={"period": str})
    plan = manifest["bootstrap"]
    rng = np.random.default_rng(plan["seed"])
    b = plan["block_weeks"]
    for period, table in pairs.groupby("period", sort=False):
        wk = weekly if period == "all" else weekly[weekly.index.str.startswith(period)]
        rows = common if period == "all" else common[common.trade_date.str.startswith(period)]
        n = len(wk)
        for row in metrics[metrics.period == period].itertuples():
            assert (row.weeks, row.rows) == (n, len(rows))
            np.testing.assert_allclose(row.rank_ic, wk[row.model].mean(), atol=1e-12)
            np.testing.assert_allclose(row.mse, ((rows[row.model] - rows.target)**2).mean(), atol=1e-12)
        starts = rng.integers(n, size=(plan["replicates"], (n+b-1)//b))
        indices = np.stack([(starts+i) % n for i in range(b)], axis=-1).reshape(len(starts), -1)[:, :n]
        for row in table.itertuples():
            assert (row.weeks, row.rows) == (n, len(rows))
            diff = (wk[row.model]-wk[row.reference]).to_numpy()
            np.testing.assert_allclose(row.delta_rank_ic, diff.mean(), atol=1e-12)
            np.testing.assert_allclose([row.ci_low, row.ci_high],
                                       np.percentile(diff[indices].mean(axis=1), [2.5, 97.5]), atol=1e-12)
    print("Verified six frozen models, artifact and input hashes, all 154 weekly Rank IC values for each model, and all metrics and intervals.")


if __name__ == "__main__":
    verify()
