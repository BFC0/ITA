"""Reproduce the archived LightGBM portfolio proxy using the frozen linear scores."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else ROOT / "outputs/linear-portfolio-recheck"
REF = ROOT / "models/lgbm/experiments/lgbm-stage3-20261206"
PANEL = ROOT / "outputs/linear-panel-20261207"
RUN = ROOT / "outputs/linear-base-20261207"
REG = ROOT / "outputs/linear-input-20261207"
MODELS = ("ridge", "lasso", "elastic_net")
KEY = ("model", "scenario", "trade_date", "entry", "exit")
LAYERS = {"gross": "gross_same_fills_return", "after_trading": "pre_fund_fee_return",
          "net": "net_return"}

spec = importlib.util.spec_from_file_location("stage", REF / "run.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


def market_inputs(eod, codes, final):
    market = (pl.scan_parquet(eod)
        .select(pl.col("trade_date", "stock_code", "trade_status").cast(pl.String),
                pl.col("open_price", "close_price", "adjusted_close").cast(pl.Float64))
        .filter(pl.col("stock_code").is_in(codes),
                pl.col("trade_date").is_between(pl.lit("20220801"), pl.lit(final)))
        .collect())
    assert market.n_unique(["trade_date", "stock_code"]) == market.height
    days = {date: index for index, date in enumerate(sorted(market["trade_date"].unique()))}
    columns = {code: index for index, code in enumerate(codes)}
    rows = market["trade_date"].replace_strict(days).to_numpy()
    cols = market["stock_code"].replace_strict(columns).to_numpy()
    raw, closes, opens = [np.full((len(days), len(codes)), np.nan) for _ in range(3)]
    reasons = np.full(raw.shape, "missing_quote", dtype="U24")
    op, cl, adj = (market[name].to_numpy() for name in ("open_price", "close_price", "adjusted_close"))
    status = market["trade_status"].to_numpy()
    valid = np.isin(status, ["交易", "XD", "XR", "DR", "N"]) & np.isfinite(op + cl + adj)
    valid &= (op > 0) & (cl > 0) & (adj > 0)
    selected = rows[valid], cols[valid]
    raw[selected] = op[valid]
    closes[selected] = adj[valid]
    opens[selected] = op[valid] / cl[valid] * adj[valid]
    reasons[rows, cols] = np.where(valid, "", np.where(status == "停牌", "suspended", "missing_or_status"))
    marks = opens.copy()
    last = np.full(len(codes), np.nan)
    for row in range(len(days)):
        marks[row] = np.where(np.isfinite(opens[row]), opens[row], last)
        last = np.where(np.isfinite(closes[row]), closes[row], last)
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = closes[1:] / closes[:-1] - 1
    return columns, days, raw, marks, reasons, returns, market.height


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-7)


def nav_drawdown(nav):
    return nav / np.maximum.accumulate(np.r_[1., nav])[1:] - 1


def ratio(mean, sd):
    return mean / sd * np.sqrt(52) if sd > 0 and np.isfinite(sd) else None


def metrics(group, layer, column, period):
    ret, bench = [group[c].to_numpy() for c in (column, "proxy_benchmark_return")]
    n = len(ret)
    nav, benchmark_nav = (np.cumprod(1 + r) for r in (ret, bench))
    relative = nav / benchmark_nav
    active = ret - bench
    ann, ann_bench = (v[-1]**(52 / n) - 1 for v in (nav, benchmark_nav))
    return dict(model=group["model"][0], scenario=group["scenario"][0], period=period, layer=layer,
                weeks=n, first_open=group["entry"][0], final_open=group["exit"][-1],
                cumulative_return=nav[-1]-1, annual_return=ann, proxy_benchmark_annual=ann_bench,
                annual_relative_excess=relative[-1]**(52/n)-1, annual_return_difference=ann-ann_bench,
                annual_volatility=ret.std(ddof=1)*np.sqrt(52), sharpe_zero_rf=ratio(ret.mean(), ret.std(ddof=1)),
                proxy_ir=ratio(active.mean(), active.std(ddof=1)), proxy_te=active.std(ddof=1)*np.sqrt(52),
                max_drawdown=nav_drawdown(nav).min(), relative_max_drawdown=nav_drawdown(relative).min(),
                annual_turnover=group["turnover"].mean()*52,
                unfilled_amount_ratio=group["unfilled"].sum()/group["requested"].sum())


def main():
    if (OUT / "manifest.json").exists():
        raise FileExistsError("Choose a new run directory.")
    OUT.mkdir(parents=True, exist_ok=True)
    verified = {}
    cfg = stage.read(HERE / "config.json")
    reference = stage.read(REF / "manifest.json")
    stage.check(REF / "run.py", "748b6db2a59afd0f3ca42ceb56f2f3da5735431dc68eeaad3be1b1acd7081334", verified)
    stage.check(REF / "config.json", reference["config_sha256"], verified)
    if cfg != stage.read(REF / "config.json"):
        raise ValueError("Portfolio configuration differs from the archived proxy.")
    registration = stage.read(REG / "checksums.json")
    run = stage.read(RUN / "manifest.json")
    assert run["inputs"]["checksum_manifest_sha256"] == stage.digest(REG / "checksums.json")
    stage.check(REG / "combined.zip", registration["zip_sha256"], verified)
    stage.check(PANEL / "inputs.json", run["inputs"]["input_manifest_sha256"], verified)
    eod = PANEL / "input/db/eod_prices.parquet"
    stage.check(eod, registration["members"][eod.name]["sha256"], verified)
    stage.check(RUN / "predictions.parquet", run["outputs"]["predictions.parquet"], verified)
    panel = pl.read_parquet(RUN / "predictions.parquet").sort("trade_date", "stock_code")
    assert panel.n_unique(["trade_date", "stock_code"]) == panel.height == 77000
    assert panel["target"].count() == 76820
    assert panel.select(pl.all_horizontal(*(pl.col(c).is_finite().fill_null(False) == pl.col("eligible")
                                            for c in MODELS)).all()).item()
    weights = ROOT / "data/benchmarks/csi500/csi500_month_end_weights_201601_202512.parquet"
    stage.check(weights, run["inputs"]["input_manifest"]["benchmark"]["files"][weights.name]["sha256"], verified)
    membership = pl.read_parquet(weights).select(pl.col("snapshot_date").dt.strftime("%Y%m%d"),
        pl.col("stock_code").replace({"300114.SZ":"302132.SZ"}), pl.col("weight_pct").alias("registered"))
    checked = panel.join(membership, on=["snapshot_date", "stock_code"], how="left", validate="m:1")
    assert checked.select(pl.col("registered").is_not_null().all() &
                          pl.col("weight_pct").eq(pl.col("registered")).all()).item()
    codes = sorted(panel["stock_code"].unique().to_list())
    columns, days, raw, marks, reasons, returns, market_rows = market_inputs(eod, codes, panel["exit"].max())
    targets = stage.targets(panel.rename({"lasso":"lgbm_7_31", "elastic_net":"lgbm_9_63"}),
                            columns, days, returns, cfg)
    for _, _, _, plans, _ in targets:
        plans["lasso"] = plans.pop("lgbm_7_31")
        plans["elastic_net"] = plans.pop("lgbm_9_63")
        for name, (target, risk) in plans.items():
            assert target.min() >= -1e-12 and abs(target.sum()-1) < 1e-10
            active = target - plans["passive"][0]
            assert abs(active).max() <= cfg["max_absolute_active_per_stock"] + 1e-12
            assert abs(active).sum()/2 <= cfg["max_target_active_share"] + 1e-12
            assert risk <= cfg["annual_target_te"] + 1e-12
    weekly, orders, holdings = [], [], []
    for model in ("passive", *MODELS):
        scenarios = {"reference": 0} if model == "passive" else cfg["one_way_slippage_bps"]
        for scenario, bps in scenarios.items():
            p, o, h = stage.simulate(model, scenario, bps, targets, codes, days, raw, marks, reasons, cfg)
            weekly.extend(p)
            orders.extend(o)
            holdings.extend(h)
    orders = pl.DataFrame(orders)
    holdings = pl.DataFrame(holdings)
    assert not orders.filter((pl.col("filled") > 1e-7) &
          (pl.col("raw_open").is_null() | pl.col("reason").is_in(["missing_quote","suspended","missing_or_status"]))).height
    assert holdings["units_after"].min() >= -1e-10
    cost = orders.group_by(KEY).agg(pl.col("slippage", "commission", "tax").sum(),
                                   pl.col("cost").sum().alias("trade_cost_check"))
    weekly = pl.DataFrame(weekly).join(cost, on=KEY, how="left", validate="1:1").sort(KEY)
    for name in ("slippage", "commission", "tax", "trade_cost_check"):
        weekly = weekly.with_columns(pl.col(name).fill_null(0.))
    close(weekly["trade_cost"], weekly["trade_cost_check"])
    close(weekly["trade_cost"], weekly["slippage"]+weekly["commission"]+weekly["tax"])
    close(weekly["post_nav"], weekly["start_nav"]-weekly["trade_cost"]-weekly["fund_fee"])
    close(weekly["end_nav"], weekly["start_nav"]*(1+weekly["net_return"]))
    benchmark = (weekly.filter(pl.col("model") == "passive").select("trade_date", "entry", "exit",
                    pl.col("net_return").alias("proxy_benchmark_return")).sort("trade_date"))
    prior_passive = REF / "passive_weekly.csv"
    stage.check(prior_passive, reference["outputs"][prior_passive.name], verified)
    archived = pl.read_csv(prior_passive, schema_overrides={"trade_date":pl.String,"entry":pl.String,"exit":pl.String})
    if "net_return" in archived.columns:
        assert benchmark.select("trade_date","entry","exit").equals(
            archived.select("trade_date","entry","exit").sort("trade_date"))
        np.testing.assert_allclose(benchmark["proxy_benchmark_return"],
            archived.sort("trade_date")["net_return"], atol=1e-12, rtol=0)
    weekly = weekly.join(benchmark, on=["trade_date","entry","exit"], how="left", validate="m:1").sort(KEY)
    weekly = weekly.with_columns(
        pl.when(pl.col("model") != "passive").then(pl.col("start_nav") * cfg["annual_management_bps"]
            / 10000 / cfg["weekly_fee_periods"]).otherwise(0.).alias("management_fee"),
        pl.when(pl.col("model") != "passive").then(pl.col("start_nav") * cfg["annual_custody_bps"]
            / 10000 / cfg["weekly_fee_periods"]).otherwise(0.).alias("custody_fee"),
        pl.lit(0.).alias("performance_fee_scenario"), pl.lit(None, pl.Float64).alias("impact_cost"),
        *[pl.lit(None, pl.Float64).alias(c) for c in ("official_benchmark_return","risk_free_return","mkt_rf","smb","hml")])
    close(weekly["fund_fee"], weekly["management_fee"] + weekly["custody_fee"])
    paths, summaries = [], []
    for group in weekly.partition_by("model","scenario", maintain_order=True):
        assert group.height == benchmark.height == 154
        assert group.select("trade_date","entry","exit").equals(benchmark.select("trade_date","entry","exit"))
        close(group["start_nav"][1:], group["end_nav"][:-1])
        assert group["cash_after"].min() >= -1e-7
        group = group.with_columns((1+pl.col("proxy_benchmark_return")).cum_prod().alias("proxy_benchmark_nav"))
        for layer, column in LAYERS.items():
            r = group[column].to_numpy()
            assert np.isfinite(r).all()
            nav = np.cumprod(1+r)
            relative = nav / group["proxy_benchmark_nav"].to_numpy()
            group = group.with_columns(pl.Series(f"{layer}_nav",nav), pl.Series(f"{layer}_drawdown",nav_drawdown(nav)),
                pl.Series(f"{layer}_relative_nav",relative), pl.Series(f"{layer}_relative_drawdown",nav_drawdown(relative)),
                (pl.col(column)-pl.col("proxy_benchmark_return")).alias(f"{layer}_excess_return"))
        paths.append(group.with_columns(pl.Series("proxy_benchmark_drawdown",nav_drawdown(group["proxy_benchmark_nav"].to_numpy()))))
        layers = LAYERS if group["model"][0] != "passive" else {"benchmark":"net_return"}
        for period in ("all","2023","2024","2025"):
            g = group if period == "all" else group.filter(pl.col("trade_date").str.starts_with(period))
            for layer, col in layers.items():
                summaries.append(metrics(g, layer, col, period))
    pl.concat(paths).drop("trade_cost_check").write_csv(OUT / "performance_weekly.csv")
    pl.DataFrame(summaries).write_csv(OUT / "performance_summary.csv")
    orders.write_parquet(OUT / "orders.parquet")
    holdings.write_parquet(OUT / "holdings.parquet")
    files = ["performance_weekly.csv","performance_summary.csv","orders.parquet","holdings.parquet"]
    manifest = dict(mode="monthly_weights_research_proxy", source_run=run["run_id"], dataset="2026-12-05",
                    config=cfg, inputs=verified, market_rows=market_rows, common_weeks=154,
                    code_sha256=stage.digest(Path(__file__)),
                    outputs={name: stage.digest(OUT/name) for name in files})
    (OUT/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"{len(paths)} portfolio/scenario ledgers, {len(summaries)} summary rows, "
          f"{orders.height} orders and {holdings.height} holdings.")


if __name__ == "__main__":
    main()
