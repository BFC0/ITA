"""Build the local CSI 500 monthly-snapshot research panel."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import worldquant_alpha101 as wq

DB = "input/db"
KEY = ["trade_date", "stock_code"]
DISABLED = {48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 96, 97, 100}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(run):
    manifest = json.loads((run / "inputs.json").read_text(encoding="utf8"))
    assert manifest["dataset_version"] == "2026-12-05"
    for group in ("db", "ref"):
        assert digest(ROOT / manifest[group]["package"]) == manifest[group]["sha256"]
        for name, spec in manifest[group]["tables"].items():
            assert digest(run / "input" / group / name) == spec["sha256"], name
    benchmark = ROOT / "data/benchmarks/csi500"
    files = sorted(benchmark.glob("csi500_month_end_weights_*.parquet"))
    for file in files:
        spec = manifest["benchmark"]["files"][file.name]
        assert digest(file) == spec["sha256"], file
    weights = pl.read_parquet(files).with_columns(
        pl.col("snapshot_date").cast(pl.Date).dt.strftime("%Y%m%d")
    )
    assert weights.height == 60500 and weights.n_unique(["snapshot_date", "stock_code"]) == 60500
    return weights


def scan(run, name):
    table = pl.scan_parquet(run / DB / f"{name}.parquet")
    return table.with_columns(pl.col(pl.Categorical).cast(pl.String))


def weekly_rows(run, weights, weekly_excess=False):
    calendar = scan(run, "eod_prices").select("trade_date").unique().sort("trade_date").collect()
    sessions = calendar.with_columns(pl.col("trade_date").str.to_date("%Y%m%d").alias("date"))
    weeks = (
        sessions.with_columns(
            pl.col("trade_date").shift(-1).alias("entry"),
            pl.col("trade_date").shift(-6).alias("exit"),
            pl.col("date").dt.truncate("1w").alias("week")
        ).group_by("week", maintain_order=True).last()
    )
    if weekly_excess:
        weeks = weeks.with_columns(pl.col("entry").shift(-1).alias("exit"))
    weeks = (
        weeks
        .filter(pl.col("trade_date").is_between(pl.lit("20160101"), pl.lit("20251231")))
        .drop("date", "week")
        .join_asof(weights.select("snapshot_date").unique().sort("snapshot_date"),
                   left_on="trade_date", right_on="snapshot_date", allow_exact_matches=False)
    )
    assert weeks["snapshot_date"].null_count() == 0 and weeks["exit"].null_count() == 0
    rows = weeks.join(weights, on="snapshot_date").rename({"stock_code": "member_code"})
    rows = rows.with_columns(
        pl.when(pl.col("member_code") == "300114.SZ").then(pl.lit("302132.SZ"))
        .otherwise(pl.col("member_code")).alias("stock_code"),
        pl.when((pl.col("member_code") == "300114.SZ") & (pl.col("trade_date") >= "20250217"))
        .then(pl.lit("302132.SZ")).otherwise(pl.col("member_code")).alias("member_code"),
    ).sort(KEY)
    assert rows.n_unique(KEY) == rows.height
    return calendar["trade_date"].to_numpy(), rows


def prices(run):
    eod = scan(run, "eod_prices")
    cap = scan(run, "market_cap").group_by(KEY).agg(pl.col("total_mv").max())
    valid = pl.col("trade_status").is_not_null() & (pl.col("trade_status") != "停牌")
    ratio = pl.col("adjusted_close") / pl.col("close_price")
    fields = dict(open=pl.col("open_price") * ratio, high=pl.col("high_price") * ratio,
                  low=pl.col("low_price") * ratio, close=pl.col("adjusted_close"),
                  volume=pl.col("volume") * 100, amount=pl.col("turnover") * 1000,
                  vwap=pl.col("turnover") * 10 / pl.col("volume") * ratio,
                  cap=pl.col("total_mv") * 10000)
    return eod.join(cap, on=KEY, how="left").select(
        *KEY, "trade_status", "open_price",
        *[pl.when(valid & value.is_finite() & (value > 0)).then(value).alias(name)
          for name, value in fields.items()]
    ).collect()


def labels(run, rows, eod):
    quote = eod.filter(pl.col("open").is_not_null()).select(*KEY, "open_price")
    rows = rows.join(quote.rename({"trade_date": "entry", "open_price": "entry_open"}),
                     on=["entry", "stock_code"], how="left", validate="m:1")
    rows = rows.join(quote.rename({"trade_date": "exit", "open_price": "exit_open"}),
                     on=["exit", "stock_code"], how="left", validate="m:1")
    cash = scan(run, "dividend").filter(
        (pl.col("currency") == "CNY") & (pl.col("progress") == "3")
        & (pl.col("announce_date") <= pl.col("ex_date"))
        & pl.col("div_pre_tax").is_finite() & (pl.col("div_pre_tax") > 0)
    ).select("stock_code", pl.col("ex_date").alias("event_date"), "div_pre_tax").unique().group_by(
        ["stock_code", "event_date"]
    ).agg(pl.col("div_pre_tax").sum().alias("cash")).collect()
    actions = eod.filter(pl.col("trade_status").is_in(["XD", "DR", "XR"])).select(
        "stock_code", pl.col("trade_date").alias("event_date"), "trade_status"
    ).join(cash, on=["stock_code", "event_date"], how="full", coalesce=True)
    holding = (
        rows.select(*KEY, "entry", "exit").join(actions, on="stock_code")
        .filter((pl.col("entry") < pl.col("event_date")) & (pl.col("event_date") <= pl.col("exit")))
        .group_by(KEY).agg(
            pl.col("cash").sum(),
            (pl.col("trade_status").is_in(["DR", "XR"]) |
             ((pl.col("trade_status") == "XD") & pl.col("cash").is_null()))
            .fill_null(False).any().alias("unresolved_action")
        )
    )
    rows = rows.join(holding, on=KEY, how="left").with_columns(
        pl.col("cash").fill_null(0), pl.col("unresolved_action").fill_null(False)
    ).with_columns(
        pl.when(~pl.col("unresolved_action")).then(
            (pl.col("exit_open").cast(pl.Float64) + pl.col("cash")) / pl.col("entry_open") - 1
        ).alias("total_return")
    ).with_columns(
        pl.col("total_return").mean().over("trade_date").alias("constituent_mean"),
        pl.col("total_return").count().over("trade_date").alias("label_members"),
    ).with_columns(
        pl.col("total_return").alias("target"),
        (pl.col("total_return") - pl.col("constituent_mean")).alias("excess_return"),
    )
    return rows


def dense(eod, dates, stocks):
    i = dates.get_indexer(eod["trade_date"].to_numpy())
    j = stocks.get_indexer(eod["stock_code"].to_numpy())
    data = {}
    for col in ("open", "high", "low", "close", "volume", "vwap", "amount", "cap"):
        matrix = np.full((len(dates), len(stocks)), np.nan, dtype=np.float32, order="F")
        matrix[i, j] = eod[col].to_numpy()
        data[col] = matrix
    return data


def alpha158(eod, dates, rows):
    import re
    import qlib.data.ops as ops

    stocks = pd.Index(rows["stock_code"].unique().sort().to_list())
    data = dense(eod.filter(pl.col("stock_code").is_in(stocks.tolist())), dates, stocks)
    start_idx = dates.get_indexer(rows["trade_date"].to_numpy())
    j_idx = stocks.get_indexer(rows["stock_code"].to_numpy())
    formulas = json.loads((ROOT / "docs/factors/alpha158-daily.json").read_text(encoding="utf8"))
    out = {f"a158_{name}": np.full(rows.height, np.nan, np.float32) for name in formulas}
    out["vrb_v1"] = np.full(rows.height, np.nan, np.float32)
    cache = {}

    def load(self, instrument, start, end, *args):
        return pd.Series(data[self._name][start:end + 1, instrument], index=pd.RangeIndex(start, end + 1))

    def evaluate(self, instrument, start, end, *args):
        key = str(self)
        if key not in cache:
            cache[key] = self._load_internal(instrument, start, end, *args)
        return cache[key]

    feature_load, expression_load = ops.Feature._load_internal, ops.Expression.load
    ops.Feature._load_internal, ops.Expression.load = load, evaluate
    try:
        expressions = {name: eval(re.sub(r"\$(\w+)", r"Feature('\1')", formula), vars(ops))
                       for name, formula in formulas.items()}
        for j, _ in enumerate(stocks):
            select = np.flatnonzero(j_idx == j)
            times = start_idx[select]
            last = times.max()
            cache.clear()
            for name, expression in expressions.items():
                series = expression.load(j, 0, last, "day")
                out[f"a158_{name}"][select] = series.reindex(times).to_numpy()
            close = pd.Series(data["close"][:last + 1, j], dtype=float)
            amount = pd.Series(data["amount"][:last + 1, j], dtype=float)
            std = close.rolling(20).std(ddof=0)
            vrb = -np.log(amount.rolling(5).median() / amount.rolling(60).median()).clip(lower=0)
            vrb *= ((close - close.rolling(20).mean()) / (2 * std.where(std > 0))).clip(-2, 2)
            out["vrb_v1"][select] = vrb.iloc[times].to_numpy()
            if j % 100 == 0:
                print(f"Alpha158/VRB {j}/{len(stocks)}", flush=True)
    finally:
        ops.Feature._load_internal, ops.Expression.load = feature_load, expression_load
    return out


def alpha101(eod, dates, rows):
    formulas = json.loads((ROOT / "docs/factors/alpha101-daily.json").read_text(encoding="utf8"))
    trees = {f"a101_{int(i):03d}": wq.syntax(f) for i, f in formulas.items() if int(i) not in DISABLED}
    out = {name: np.full(rows.height, np.nan, dtype=np.float32) for name in trees}
    weeks = rows["trade_date"].to_numpy()
    for year in range(2016, 2026):
        lo, hi = dates.searchsorted([str(year), str(year + 1)])
        window = dates[max(0, lo - wq.LOOKBACK):hi]
        daily = eod.filter(pl.col("trade_date").is_between(pl.lit(window[0]), pl.lit(window[-1])))
        stocks = pd.Index(daily["stock_code"].unique().sort().to_list())
        data = {col: x.astype(float) for col, x in dense(daily, window, stocks).items()}
        data["returns"] = data["close"] / wq.shift(data["close"], 1) - 1
        data["returns"][~np.isfinite(data["returns"])] = np.nan
        select = np.flatnonzero(np.char.startswith(weeks.astype(str), str(year)))
        times = window.get_indexer(weeks[select])
        stock_idx = stocks.get_indexer(rows["stock_code"].to_numpy()[select])
        keep = stock_idx >= 0
        adv = {}
        for name, tree in trees.items():
            result = wq.evaluate(tree, data, adv)
            out[name][select[keep]] = result[times[keep], stock_idx[keep]]
        print(f"Alpha101 {year}", flush=True)
    return out


def main(run, group, weekly_output=None):
    if weekly_output is not None and (group != "samples" or weekly_output.exists()):
        raise ValueError("Weekly labels require a new samples output")
    weights = inputs(run)
    dates, rows = weekly_rows(run, weights, weekly_excess=weekly_output is not None)
    eod = prices(run)
    if group == "samples":
        sample = labels(run, rows, eod).join(
            eod.select(*KEY, pl.col("close").is_not_null().alias("eligible")),
            on=KEY, how="left", validate="m:1"
        ).with_columns(pl.col("eligible").fill_null(False))
        if weekly_output is not None:
            original = pl.read_parquet(run / "samples.parquet", columns=KEY).sort(KEY)
            assert original.equals(sample.select(KEY).sort(KEY))
            sample = sample.with_columns(pl.col("excess_return").alias("target"))
            weekly_output.parent.mkdir(parents=True, exist_ok=True)
        sample.write_parquet(weekly_output or run / "samples.parquet")
        return
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        features = {"a158": alpha158, "a101": alpha101}[group](eod, pd.Index(dates), rows)
    rows.select(KEY).hstack(pl.DataFrame(features)).write_parquet(run / f"{group}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("group", choices=["samples", "a158", "a101"])
    parser.add_argument("--weekly-output", type=Path)
    args = parser.parse_args()
    main(**vars(args))
