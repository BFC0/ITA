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

    for name, field in (("NetProfit", "profit"), ("OCF", "ocf"),
                        ("OperProfit", "operating_profit"), ("Revenue", "revenue")):
        values = series[field]
        put(f"{name}_SQ_QoQ", divide(values[:, 0], values[:, 1]) - 1,
            **{f"{field}_quarter_{k}": values[:, k] for k in (0, 1)})
        current_yoy = divide(values[:, 0], values[:, 4])
        previous_yoy = divide(values[:, 1], values[:, 5])
        put(f"{name}_SQ_Acc", current_yoy - previous_yoy,
            **{f"{field}_quarter_{k}": values[:, k] for k in (0, 1, 4, 5)})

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

    month = panel.month_end.str[:6]
    year = month.str[:4].astype(int).to_numpy()
    latest_year = year - month.str[4:].ne("12").to_numpy(dtype=int)
    year_end = month.str[4:].eq("12")
    samples = (panel.loc[year_end].assign(sample_year=year[year_end])
               .sort_values("month_end").drop_duplicates(["stock_code", "sample_year"], keep="last")
               .set_index(["stock_code", "sample_year"]))
    for field, factor in (("ROE_ttm", "ROE_TTM_CV"), ("ROA_ttm", "ROA_TTM_CV"),
                          ("gross_margin", "GrossMargin_TTM_CV")):
        values = np.column_stack([
            samples[field].reindex(pd.MultiIndex.from_arrays([
                panel.stock_code, latest_year - lag
            ])).to_numpy(dtype=float)
            for lag in range(5)
        ])
        mean = values.mean(axis=1)
        cv = divide(values.std(axis=1, ddof=1), mean)
        complete = np.isfinite(values).all(axis=1)
        put(factor, cv, **{f"{field}_annual_window_count": np.where(complete, 5.0, np.nan)})
    return derived_inputs
