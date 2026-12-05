"""Additional low-frequency formulas using point-in-time financial statements."""
import numpy as np
import pandas as pd


def history(con, keys, steps, annual=False):
    con.register("history_keys", keys)
    if annual:
        period = "cast(cast(latest_period as integer) - 10000*lag as varchar)"
    else:
        period = """cast((quarter_number//4)*10000 + [331,630,930,1231][quarter_number%4+1] as varchar)"""
    try:
        return con.sql(f"""
        with periods as (
            select row_id, stock_code, month_end, lag, {period} as report_period
            from (
                select *, (cast(left(latest_period,4) as integer)*4
                    + list_position(['0331','0630','0930','1231'], right(latest_period,4))-1-lag)
                    as quarter_number
                from history_keys cross join range({steps}) as l(lag)
            )
        )
        select p.row_id, p.lag, p.report_period,
            case when i.superseded_date is null or i.superseded_date>p.month_end then i.net_profit_all end as profit,
            case when i.superseded_date is null or i.superseded_date>p.month_end then i.revenue end as revenue,
            case when i.superseded_date is null or i.superseded_date>p.month_end then i.operating_cost end as cost,
            case when i.superseded_date is null or i.superseded_date>p.month_end then i.operating_profit end as operating_profit,
            case when c.superseded_date is null or c.superseded_date>p.month_end then c.operating_cf end as ocf
        from periods p
        asof left join (select * from income qualify row_number() over
            (partition by stock_code,report_period,visible_date order by version desc)=1) i
            on p.stock_code=i.stock_code and p.report_period=i.report_period and p.month_end>=i.visible_date
        asof left join (select * from cashflow qualify row_number() over
            (partition by stock_code,report_period,visible_date order by version desc)=1) c
            on p.stock_code=c.stock_code and p.report_period=c.report_period and p.month_end>=c.visible_date
        order by p.row_id,p.lag
        """).df()
    finally:
        con.unregister("history_keys")


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)


def extend_catalog(con, panel, catalog):
    derived_inputs = {}

    def put(name, value, **inputs):
        derived_inputs.update(inputs)
        catalog[name] = (pd.Series(value, index=panel.index), " ".join(inputs))

    def keys(period):
        return panel[["stock_code", "month_end", period]].rename(
            columns={period: "latest_period"}).assign(row_id=panel.index)

    def wide(frame, field, periods):
        return frame[field].to_numpy(dtype=float).reshape(len(panel), periods)

    y = history(con, keys("latest_annual_period"), 5, annual=True)
    for name, field in (("NetProfit", "profit"), ("OCF", "ocf"), ("Revenue", "revenue")):
        annual = wide(y, field, 5)
        put(f"{name}_LYR_YoY", divide(annual[:, 0], annual[:, 1]) - 1,
            **{f"{field}_annual": annual[:, 0], f"{field}_annual_ly": annual[:, 1]})
        for n in (3, 5):
            values = annual[:, :n]
            # Columns are newest first, so the centered time coordinate decreases.
            time = np.arange(n, dtype=float)[::-1]
            time -= time.mean()
            mean = values.mean(axis=1)
            growth = divide(values @ time / (time @ time), np.abs(mean))
            put(f"{name}_{n}Y_Gr", growth,
                **{f"{field}_annual_{k}": values[:, k] for k in range(n)})

    q = history(con, keys("report_period"), 9)
    q1 = q.report_period.fillna("").str.endswith("0331").to_numpy().reshape(len(panel), 9)
    series = {}
    for field in ("profit", "ocf", "operating_profit", "revenue", "cost"):
        cumulative = wide(q, field, 9)
        series[field] = cumulative[:, :-1] - np.where(q1[:, :-1], 0, cumulative[:, 1:])
    for name, field in (("NetProfit", "profit"), ("OCF", "ocf"), ("OperProfit", "operating_profit"),
                        ("Revenue", "revenue")):
        v = series[field]
        put(f"{name}_SQ_QoQ", divide(v[:, 0], v[:, 1])-1,
            **{f"{field}_quarter_{k}": v[:, k] for k in (0, 1)})
        put(f"{name}_SQ_Acc", divide(v[:, 0], v[:, 4])-divide(v[:, 1], v[:, 5]),
            **{f"{field}_quarter_{k}": v[:, k] for k in (0, 1, 4, 5)})

    profits = series["profit"]
    time = np.arange(8, dtype=float)[::-1]
    quadratic = np.linalg.pinv(np.column_stack([np.ones(8), time, time**2]))[2]
    put("NetProft_8Q_Acc", profits @ quadratic,
        **{f"profit_quarter_{k}": profits[:, k] for k in range(8)})

    revenue, cost = series["revenue"], series["cost"]
    x = cost - cost.mean(axis=1, keepdims=True)
    y_centered = revenue - revenue.mean(axis=1, keepdims=True)
    scale = (x*x).sum(axis=1)
    residual = y_centered[:, 0] - x[:, 0]*(x*y_centered).sum(axis=1)/np.where(scale > 0, scale, np.nan)
    put("PROC", residual, **{f"{field}_quarter_{k}": series[field][:, k]
                             for field in ("revenue", "cost") for k in range(8)})

    ordered = panel.sort_values(["stock_code", "month_end"])
    months = pd.PeriodIndex(ordered.month_end.str[:6], freq="M").asi8
    for field, factor in (("ROE_ttm","ROE_TTM_CV"), ("ROA_ttm","ROA_TTM_CV"),
                          ("gross_margin","GrossMargin_TTM_CV")):
        by_stock = ordered.groupby("stock_code", sort=False)
        rolling = by_stock[field].rolling(60)
        mean = rolling.mean().droplevel(0)
        std = rolling.std().droplevel(0)
        prior = pd.Series(months, index=ordered.index).groupby(ordered.stock_code).shift(59)
        complete = (months - prior == 59) & np.isfinite(mean) & np.isfinite(std)
        cv = (std / mean.where(mean.ne(0))).where(complete)
        put(factor, cv.reindex(panel.index),
            **{f"{field}_monthly_window_count": complete.map({True: 60.0, False: np.nan}).reindex(panel.index)})
    return derived_inputs
