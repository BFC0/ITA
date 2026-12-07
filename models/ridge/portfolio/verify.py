"""Independently reconcile portfolio, fees, archived passive benchmark and summaries."""
from pathlib import Path
import json

import numpy as np
import polars as pl

from run import OUT, REF, KEY, LAYERS, stage


def close(a, b, atol=1e-8):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def main():
    manifest = stage.read(OUT / "manifest.json")
    for name, expected in manifest["outputs"].items():
        stage.check(OUT / name, expected, {})
    weekly = pl.read_csv(OUT / "performance_weekly.csv",
                         schema_overrides={name: pl.String for name in KEY})
    holdings = pl.scan_parquet(OUT / "holdings.parquet")
    orders = pl.scan_parquet(OUT / "orders.parquet")
    assert weekly.n_unique(KEY) == weekly.height == 1540
    reference = (pl.read_csv(REF / "passive_weekly.csv", schema_overrides={"trade_date":pl.String})
                 .sort("trade_date"))
    benchmark = (weekly.filter(pl.col("model") == "passive").select("trade_date","proxy_benchmark_return")
                 .sort("trade_date"))
    assert reference["trade_date"].equals(benchmark["trade_date"])
    close(reference["benchmark_return"], benchmark["proxy_benchmark_return"], 1e-12)
    blotter = (orders.group_by(KEY).agg(pl.col("filled","cost","slippage","commission","tax",
                                               "requested","unfilled").sum()).collect()
               .join(weekly, on=KEY, how="inner", validate="1:1"))
    assert blotter.height == weekly.height
    close(blotter["filled"], blotter["buy"]+blotter["sell"])
    close(blotter["cost"], blotter["trade_cost"])
    close(blotter["requested"], blotter["filled"]+blotter["unfilled"])
    for cost in ("slippage","commission","tax","requested","unfilled"):
        close(blotter[cost], blotter[cost+"_right"])
    holdings_value = holdings.group_by(KEY).agg(pl.col("value_after").sum()).collect()
    accounting = holdings_value.join(weekly, on=KEY, how="inner", validate="1:1")
    assert accounting.height == weekly.height
    close(accounting["value_after"]+accounting["cash_after"], accounting["post_nav"])
    carried = (holdings.with_columns(pl.col("units_after").shift(1)
                   .over("model","scenario","stock_code",order_by="trade_date").fill_null(0.).alias("last_units"))
               .filter((pl.col("units_before")-pl.col("last_units")).abs() > 1e-10)
               .select(pl.len()).collect().item())
    assert carried == 0
    summary = pl.read_csv(OUT / "performance_summary.csv", schema_overrides={"period":pl.String})
    assert summary.height == 112
    for row in summary.iter_rows(named=True):
        subset = weekly.filter((pl.col("model") == row["model"]) & (pl.col("scenario") == row["scenario"]))
        if row["period"] != "all":
            subset = subset.filter(pl.col("trade_date").str.starts_with(row["period"]))
        subset = subset.sort("trade_date")
        r = subset[LAYERS.get(row["layer"], "net_return")].to_numpy()
        b = subset["proxy_benchmark_return"].to_numpy()
        nav = np.r_[1.,np.cumprod(1+r)]
        active = r-b
        assert len(r) == row["weeks"]
        close(row["annual_return"], nav[-1]**(52/len(r))-1, 1e-12)
        close(row["tracking_error"] if "tracking_error" in row else row["proxy_te"],
              active.std(ddof=1)*np.sqrt(52), 1e-12)
        close(row["max_drawdown"], (nav/np.maximum.accumulate(nav)-1).min(), 1e-12)
    output = {"result":"pass", "common_weeks":154, "weekly_rows":weekly.height,
              "summary_rows":summary.height, "passive_archive_matches_atol":1e-12,
              "cash_holdings_and_cost_reconciled":True}
    (OUT/"verification.json").write_text(json.dumps(output, indent=2))
    print(output)


if __name__ == "__main__":
    main()
