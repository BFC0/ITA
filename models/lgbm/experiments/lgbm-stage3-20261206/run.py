"""Paired local proxy. Run from project root after freezing config.json."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
MAIN = Path("outputs/lgbm-weekly-excess-20261206")
SMALL = Path(str(MAIN) + "-small")
BASE = Path("outputs/lgbm-month-end-20261206")
OUT = Path("outputs") / HERE.name


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected, verified):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    verified[path.as_posix()] = actual


def tilt(base, score, daily, cfg):
    eligible = np.isfinite(score)
    ranks = np.zeros_like(base)
    order = np.argsort(score[eligible], kind="stable")
    ranks[np.flatnonzero(eligible)[order]] = np.linspace(-1, 1, len(order))
    cap = cfg["max_absolute_active_per_stock"]
    positive = np.maximum(ranks, 0) * cap
    negative = np.minimum(np.maximum(-ranks, 0) * cap, base)
    total = min(positive.sum(), negative.sum(), cfg["max_target_active_share"])
    if total == 0:
        return base.copy(), 0.
    active = total * (positive / positive.sum() - negative / negative.sum())
    centered = daily - daily.mean(axis=0)
    shrink = cfg["risk_diagonal_shrinkage"]
    variance = (1 - shrink) * np.var(centered @ active, ddof=1)
    variance += shrink * (np.var(centered, axis=0, ddof=1) @ active**2)
    risk = np.sqrt(252 * variance)
    scale = min(1., cfg["annual_target_te"] / risk) if risk > 0 else 1.
    return base + scale * active, risk * scale


def execute(units, cash, marks, target, reasons, slip, commission, tax, reserve=0.):
    before = units * marks
    nav = cash + before.sum()
    requested = target * nav - before
    tradable = reasons == ""
    sell = np.where(tradable, np.maximum(-requested, 0), 0)
    sell_rate = slip + commission + tax
    cash += sell.sum() * (1 - sell_rate)
    buy = np.where(tradable, np.maximum(requested, 0), 0)
    buy_rate = slip + commission
    if buy.sum() > 0:
        buy *= min(1., max(0., cash - reserve) / (buy.sum() * (1 + buy_rate)))
    cash -= buy.sum() * (1 + buy_rate)
    amounts = buy + sell
    rates = np.where(requested > 0, buy_rate, sell_rate)
    orders = []
    for idx in np.flatnonzero(abs(requested) > 1e-7):
        remaining = max(0., abs(requested[idx]) - amounts[idx])
        orders.append({
            "idx": int(idx), "side": "buy" if requested[idx] > 0 else "sell",
            "requested": float(abs(requested[idx])), "filled": float(amounts[idx]),
            "unfilled": float(remaining),
            "reason": str(reasons[idx]) if reasons[idx] else ("cash" if remaining > 1e-7 else ""),
            "slippage": float(amounts[idx] * slip),
            "commission": float(amounts[idx] * commission),
            "tax": float(sell[idx] * tax), "cost": float(amounts[idx] * rates[idx]),
        })
    new_units = np.where(sell >= before, buy / marks, units + (buy - sell) / marks)
    assert cash >= -1e-7
    assert np.isclose(new_units @ marks + cash + amounts @ rates, nav, rtol=1e-12)
    return new_units, max(0., cash), orders


def inputs(verified):
    manifest_path = BASE / "inputs.json"
    meta = read(manifest_path)
    eod = BASE / "input/db/eod_prices.parquet"
    combined = read(Path("outputs/combined-data-20261205/manifest.json"))
    expected = combined["members"][eod.name]["sha256"]
    assert expected == meta["db"]["tables"][eod.name]["sha256"]
    check(Path(meta["db"]["package"]), meta["db"]["sha256"], verified)
    check(eod, expected, verified)
    frames = []
    for root in (MAIN, SMALL):
        manifest = read(root / "manifest.json")
        check(manifest_path, manifest["input_manifest_sha256"], verified)
        path = root / "predictions.parquet"
        check(path, manifest["outputs"][path.name], verified)
        frames.append(pl.read_parquet(path).sort("trade_date", "stock_code"))
    main, small = frames
    keys = ["trade_date", "stock_code", "entry", "exit", "snapshot_date", "weight_pct", "eligible", "ridge"]
    assert main.select(keys).equals(small.select(keys))
    assert main.height == main.n_unique(["trade_date", "stock_code"])
    weights_path = Path("data/benchmarks/csi500/csi500_month_end_weights_201601_202512.parquet")
    check(weights_path, meta["benchmark"]["files"][weights_path.name]["sha256"], verified)
    weights = pl.read_parquet(weights_path).select(
        pl.col("snapshot_date").dt.strftime("%Y%m%d"),
        pl.col("stock_code").replace({"300114.SZ": "302132.SZ"}),
        pl.col("weight_pct").alias("registered_weight"),
    )
    joined = main.join(weights, on=["snapshot_date", "stock_code"], how="left", validate="m:1")
    assert joined.select(pl.col("weight_pct").eq_missing(pl.col("registered_weight")).all()).item()
    main = main.rename({"lgbm": "lgbm_9_63"}).with_columns(small["lgbm"].alias("lgbm_7_31"))
    scores = ["ridge", "lgbm_7_31", "lgbm_9_63"]
    assert main.select(pl.all_horizontal(*(pl.col(c).is_finite() for c in scores)).eq_missing(
        pl.when(pl.col("eligible")).then(True).otherwise(None)).all()).item()
    codes = sorted(main["stock_code"].unique().to_list())
    market = (pl.scan_parquet(eod).select(
        pl.col("stock_code", "trade_date", "trade_status").cast(pl.String),
        pl.col("open_price", "close_price", "adjusted_close").cast(pl.Float64))
        .filter(pl.col("stock_code").is_in(codes), pl.col("trade_date").is_between(
            pl.lit("20220801"), pl.lit(main["exit"].max()))).collect())
    assert market.height == market.n_unique(["trade_date", "stock_code"])
    dates = sorted(market["trade_date"].unique().to_list())
    columns = {code: index for index, code in enumerate(codes)}
    day_index = {day: index for index, day in enumerate(dates)}
    rows = market["trade_date"].replace_strict(day_index).to_numpy()
    cols = market["stock_code"].replace_strict(columns).to_numpy()
    shape = (len(dates), len(codes))
    opens = np.full(shape, np.nan)
    close = np.full(shape, np.nan)
    real_open = np.full(shape, np.nan)
    reasons = np.full(shape, "missing_quote", dtype="U24")
    raw, raw_close, adj = (market[c].to_numpy() for c in ("open_price", "close_price", "adjusted_close"))
    status = market["trade_status"].to_numpy()
    valid_status = np.isin(status, ["交易", "XD", "XR", "DR", "N"])
    eligible_price = np.isfinite(raw + raw_close + adj) & (raw > 0) & (raw_close > 0) & (adj > 0)
    good = valid_status & eligible_price
    real_open[rows[good], cols[good]] = raw[good]
    opens[rows[good], cols[good]] = raw[good] / raw_close[good] * adj[good]
    close[rows[good], cols[good]] = adj[good]
    reasons[rows, cols] = np.where(good, "", np.where(status == "停牌", "suspended", "missing_or_status"))
    marks = opens.copy()
    last = np.full(len(codes), np.nan)
    for row in range(len(dates)):
        marks[row] = np.where(np.isfinite(opens[row]), opens[row], last)
        last = np.where(np.isfinite(close[row]), close[row], last)
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = close[1:] / close[:-1] - 1
    return main, codes, columns, day_index, real_open, marks, reasons, returns, market.height


def targets(panel, columns, day_index, returns, cfg):
    models = ["ridge", "lgbm_7_31", "lgbm_9_63"]
    result = []
    for group in panel.partition_by("trade_date", maintain_order=True):
        signal, entry, exit = (group[c].item(0) for c in ("trade_date", "entry", "exit"))
        assert group.height == 500
        assert group["entry"].n_unique() == group["exit"].n_unique() == 1
        assert group["snapshot_date"].max() < signal < entry < exit
        assert day_index[entry] == day_index[signal] + 1
        idx = group["stock_code"].replace_strict(columns).to_numpy()
        weight = group["weight_pct"].to_numpy()
        base = np.zeros(len(columns))
        base[idx] = weight / weight.sum()
        end = day_index[signal]
        daily = returns[end - cfg["risk_window_days"]:end].copy()
        assert len(daily) == cfg["risk_window_days"]
        has_history = np.isfinite(daily).sum(axis=0) >= cfg["risk_min_observations"]
        daily[~np.isfinite(daily)] = 0.
        plans = {"passive": (base, 0.)}
        for model in models:
            score = np.full(len(base), np.nan)
            score[idx] = group[model].to_numpy()
            score[~has_history] = np.nan
            plans[model] = tilt(base, score, daily, cfg)
        result.append((signal, entry, exit, plans, int((~has_history[idx]).sum())))
    assert all(a[2] == b[1] for a, b in zip(result, result[1:]))
    return result


def simulate(model, scenario, bps, dates, codes, day_index, raw, marks, reasons, cfg):
    cash = float(cfg["initial_cash_cny"])
    units = np.zeros(len(codes))
    portfolio, blotter, holdings = [], [], []
    for signal, entry, exit, plans, risk_exclusions in dates:
        position = day_index[entry]
        blocked = reasons[position].copy()
        prices = marks[position].copy()
        assert np.isfinite(prices[units > 0]).all()
        prices[~np.isfinite(prices)] = 1.
        nav = float(cash + units @ prices)
        target, risk = plans[model]
        fee = 0. if model == "passive" else nav * (
            cfg["annual_management_bps"] + cfg["annual_custody_bps"]) / 10_000 / cfg["weekly_fee_periods"]
        tax = 0. if model == "passive" else cfg["sell_tax_scenarios_bps"][
            "before_20230828" if entry < "20230828" else "from_20230828"] / 10_000
        commission = 0. if model == "passive" else cfg["commission_bps"] / 10_000
        prior_units = units
        units, cash, orders = execute(units, cash, prices, target, blocked, bps / 10_000,
                                       commission, tax, reserve=fee)
        cash -= fee
        assert cash >= -1e-7, "Fee reserve insufficient; this proxy does not borrow cash"
        next_prices = marks[day_index[exit]]
        assert np.isfinite(next_prices[units > 0]).all()
        end_nav = float(cash + units @ np.nan_to_num(next_prices))
        post_nav = float(cash + units @ prices)
        cost = sum(o["cost"] for o in orders)
        assert np.isclose(nav - cost - fee, post_nav, rtol=1e-12)
        key = dict(model=model, scenario=scenario, trade_date=signal, entry=entry, exit=exit)
        for order in orders:
            idx = order.pop("idx")
            blotter.append(dict(**key, stock_code=codes[idx], **order,
                                raw_open=raw[position, idx] if np.isfinite(raw[position, idx]) else None))
        for idx in np.flatnonzero((prior_units > 0) | (units > 0) | (target > 0)):
            holdings.append(dict(**key, stock_code=codes[idx], units_before=prior_units[idx],
                                 units_after=units[idx], value_after=units[idx] * prices[idx],
                                 target_weight=target[idx], mark=prices[idx],
                                 stale_mark=bool(blocked[idx] and units[idx] > 0)))
        buy = sum(o["filled"] for o in orders if o["side"] == "buy")
        sell = sum(o["filled"] for o in orders if o["side"] == "sell")
        portfolio.append(dict(**key, start_nav=nav, post_nav=post_nav, end_nav=end_nav,
                              cash_after=cash, net_return=end_nav / nav - 1,
                              pre_fund_fee_return=(end_nav + fee) / nav - 1,
                              gross_same_fills_return=(end_nav + fee + cost) / nav - 1,
                              holding_count=int(np.count_nonzero(units)), exposure=float(units @ prices / post_nav),
                              target_te=float(risk), risk_history_exclusions=risk_exclusions,
                              stale_value=float((units * prices)[blocked != ""].sum()),
                              stale_end_value=float((units * np.nan_to_num(next_prices))[reasons[day_index[exit]] != ""].sum()),
                              buy=buy, sell=sell, turnover=(buy + sell) / (2 * nav), trade_cost=cost,
                              fund_fee=fee, requested=sum(o["requested"] for o in orders),
                              unfilled=sum(o["unfilled"] for o in orders),
                              orders=len(orders), unfilled_orders=sum(o["unfilled"] > 1e-7 for o in orders),
                              zero_fill_orders=sum(o["filled"] <= 1e-7 for o in orders)))
    return portfolio, blotter, holdings


def metrics(frame):
    records = []
    for group in frame.partition_by("model", "scenario", maintain_order=True):
        for year in ("all", "2023", "2024", "2025"):
            g = group if year == "all" else group.filter(pl.col("trade_date").str.starts_with(year))
            ret, bench, ridge = (g[c].to_numpy() for c in ("net_return", "benchmark_return", "ridge_return"))
            annual = 52 / len(ret)
            nav = np.r_[1., np.cumprod(1 + ret)]
            bnav = np.prod(1 + bench)
            active = ret - bench
            std = active.std(ddof=1)
            records.append(dict(model=g["model"][0], scenario=g["scenario"][0], year=year,
                weeks=len(ret), total_return=nav[-1] - 1, annual_return=nav[-1]**annual - 1,
                benchmark_annual_return=bnav**annual - 1,
                annual_relative_excess=(nav[-1] / bnav)**annual - 1,
                paired_ridge_gain=(nav[-1] / np.prod(1 + ridge))**annual - 1,
                ir=active.mean() / std * np.sqrt(52) if std > 0 else None,
                te=std * np.sqrt(52), volatility=ret.std(ddof=1) * np.sqrt(52),
                max_drawdown=(nav / np.maximum.accumulate(nav) - 1).min(),
                annual_turnover=g["turnover"].mean() * 52,
                unfilled_by_amount=g["unfilled"].sum() / g["requested"].sum(),
                unfilled_by_count=g["unfilled_orders"].sum() / g["orders"].sum(),
                zero_fill_by_count=g["zero_fill_orders"].sum() / g["orders"].sum(),
                max_stale_weight=max(g["stale_value"] / g["post_nav"]),
                terminal_stale_weight=g["stale_end_value"][-1] / g["end_nav"][-1]))
    return pl.DataFrame(records)


def main():
    cfg = read(HERE / "config.json")
    verified = {}
    panel, codes, columns, day_index, raw, marks, reasons, returns, market_rows = inputs(verified)
    dates = targets(panel, columns, day_index, returns, cfg)
    rows, orders, holdings = [], [], []
    for model in ("passive", "ridge", "lgbm_7_31", "lgbm_9_63"):
        scenarios = {"reference": 0} if model == "passive" else cfg["one_way_slippage_bps"]
        for scenario, bps in scenarios.items():
            p, o, h = simulate(model, scenario, bps, dates, codes, day_index, raw, marks, reasons, cfg)
            rows.extend(p)
            orders.extend(o)
            holdings.extend(h)
    portfolio = pl.DataFrame(rows)
    benchmark = portfolio.filter(pl.col("model") == "passive").select(
        "trade_date", pl.col("net_return").alias("benchmark_return"))
    ridge = portfolio.filter(pl.col("model") == "ridge").select(
        "trade_date", "scenario", pl.col("net_return").alias("ridge_return"))
    compared = (portfolio.filter(pl.col("model") != "passive")
        .join(benchmark, on="trade_date", validate="m:1")
        .join(ridge, on=["trade_date", "scenario"], validate="m:1")
        .sort("model", "scenario", "trade_date")
        .with_columns(
            (1 + pl.col("net_return")).cum_prod().over("model", "scenario").alias("nav"),
            ((1 + pl.col("net_return")) / (1 + pl.col("benchmark_return"))).cum_prod()
                .over("model", "scenario").alias("relative_nav"))
        .with_columns((pl.col("nav") / pl.col("nav").cum_max().over("model", "scenario").clip(lower_bound=1)
                       - 1).alias("drawdown")))
    result = metrics(compared)
    OUT.mkdir(parents=True, exist_ok=True)
    result.write_csv(OUT / "metrics.csv")
    compared.write_parquet(OUT / "weekly.parquet")
    benchmark.write_csv(OUT / "passive_weekly.csv")
    pl.DataFrame(orders).write_parquet(OUT / "orders.parquet")
    pl.DataFrame(holdings).write_parquet(OUT / "holdings.parquet")
    full = result.filter(pl.col("year") == "all")
    base_ridge = full.filter((pl.col("model") == "ridge") & (pl.col("scenario") == "base")).row(0, named=True)
    gates = {}
    criteria = cfg["switch_gate"]
    for model in ("lgbm_7_31", "lgbm_9_63"):
        subset = full.filter(pl.col("model") == model)
        base = subset.filter(pl.col("scenario") == "base").row(0, named=True)
        gates[model] = dict(
            formal_inputs=False,
            base_gain=base["paired_ridge_gain"] >= criteria["base_min_paired_annualized_relative_gain"],
            base_ir_gain=base["ir"] - base_ridge["ir"] >= criteria["base_min_ir_gain"],
            realized_te=subset["te"].max() <= criteria["max_realized_te_each_scenario"],
            gain_all_slippage=subset["paired_ridge_gain"].min() > 0,
            promote=False,
        )
    manifest = dict(dataset=cfg["dataset"], inputs=verified,
                    config_sha256=digest(HERE / "config.json"), code_sha256=digest(Path(__file__)),
                    common_weeks=len(dates), candidate_security_weeks=panel.height,
                    eligible_security_weeks=panel["eligible"].sum(), source_market_rows=market_rows,
                    securities=len(codes), first_open=dates[0][1], final_open=dates[-1][2],
                    opening_limits_verified_orders=0, switches=gates)
    manifest["outputs"] = {name: digest(OUT / name) for name in
                           ("metrics.csv", "weekly.parquet", "passive_weekly.csv", "orders.parquet", "holdings.parquet")}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(full.select("model", "scenario", "annual_relative_excess", "paired_ridge_gain", "ir", "te",
                      "annual_turnover", "unfilled_by_amount", "terminal_stale_weight"))
    print(gates)


if __name__ == "__main__":
    main()
