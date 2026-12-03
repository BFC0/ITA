import argparse
import hashlib
import json
from pathlib import Path

import duckdb


def read_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(out):
    market = Path("outputs/full-market-20261129")
    aligned = Path("outputs/disclosure-coarse-20261203/aligned")
    financial = Path("outputs/csmar-financials-clean-20261127")
    lib = Path("../factor-library/warehouse")
    market_db = market / "full_market.duckdb"
    reports = aligned / "report_alignment.parquet"
    balance = financial / "FS_Combas.parquet"
    income = financial / "FS_Comins.parquet"
    calendar = Path("outputs/final-factor-data-20261116/calendar.parquet")
    migration = {
        row["path"].replace("\\", "/"): row["sha256"]
        for line in Path("../../migration/warehouse_files.jsonl").read_bytes().splitlines()
        if (row := json.loads(line))["path"].startswith("raw\\l7\\")
    }
    catalog = lib / "factor_catalog.json"
    l7_parts = [lib / f"raw/l7/{year}.parquet" for year in range(2016, 2026)]
    inputs = {
        market_db: read_json(market / "manifest.json")["output_sha256"][market_db.name],
        reports: read_json(aligned / "manifest.json")["output_sha256"][reports.name],
        calendar: read_json(calendar.parent / "manifest.json")["output_sha256"][calendar.name],
        **{p: read_json(financial / "manifest.json")[p.stem]["sha256"] for p in (balance, income)},
        catalog: "b366389484e5a3469402d9e02c05bb7cab429db8bcc85a327227ec00367e378c",
        **{p: migration[p.relative_to(lib).as_posix()] for p in l7_parts},
    }
    for path, expected in inputs.items():
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
    print("Input hashes verified", flush=True)

    factors = sorted(item["id"].removeprefix("l7.") for item in read_json(catalog)
                     if item["category"].startswith("基本面"))
    proxies = ["Rev_YoY", "Revenue_TTM_YoY", "ROA_TTM_YoY", "ROE_TTM"]
    assert set(factors) == {*proxies, "EP_TTM", "BP_LF", "股息率_TTM"}
    db = duckdb.connect(config={"threads": 4, "memory_limit": "4GB"})
    q = db.execute
    q(f"attach '{market_db.resolve().as_posix()}' as market (read_only)")
    q("""create table scope as select code, strptime(date,'%Y%m%d')::date as day
         from market.scope""")
    stock_days = 10_113_478
    assert q("""select count(*), count(distinct (code,day)), count(distinct code),
                       count(distinct day) from scope""").fetchone() == (stock_days, stock_days, 5408, 2430)
    assert q("""select count(*) from scope s where not exists (
                   select 1 from read_parquet(?) c where c.date = strftime(s.day, '%Y%m%d'))""",
             [str(calendar)]).fetchone()[0] == 0

    copied = ", ".join(f'"l7.{f}" as "{f}"' for f in factors)
    q(f"""create table l7 as
        select right(instrument,6)||'.'||left(instrument,2) as code,
               date::date as day, {copied}, PETTM, PBLF, "股息率TTM"
        from read_parquet(?) where left(instrument,2) in ('SH','SZ')""",
      [[str(p) for p in l7_parts]])
    assert q("select count(*) = count(distinct (code,day)) from l7").fetchone()[0]
    original = """
        case when isfinite(PETTM) and PETTM <> 0 then 1/PETTM end as EP_TTM,
        case when isfinite(PBLF) and PBLF <> 0 then 1/PBLF end as BP_LF,
        "股息率TTM" as "股息率_TTM"
    """
    differences = " or ".join(
        f'(case when isfinite(a."{f}") then a."{f}" end) is distinct from '
        f'(case when isfinite(b."{f}") then b."{f}" end)'
        for f in ("EP_TTM", "BP_LF", "股息率_TTM")
    )
    assert q(f"""select count(*) from scope join l7 a using(code,day)
          join (select code,day,{original} from l7) b using(code,day)
          where {differences}""").fetchone()[0] == 0

    q("""create table reports as
         select r.Stkcd||case r.exchange_label when '上海' then '.SH' when '深圳' then '.SZ' end as code,
                r.Accper as period_end, r.proxy_signal_day as available,
                B001101000::double as revenue, B002000000::double as net_income,
                B002000101::double as parent_income, A001000000::double as assets,
                A003100000::double as parent_equity
         from read_parquet(?) r
         join read_parquet(?) b using(Stkcd,Accper,Typrep)
         join read_parquet(?) i using(Stkcd,Accper,Typrep)
         where r.Typrep='A' and r.alignment_status='proxy_available'""",
      [str(reports), str(balance), str(income)])
    assert q("""select count(*)=count(distinct (code,period_end))
                 and countif(code is null or available <= period_end)=0 from reports""").fetchone()[0]
    q("""create table financial_daily as
        with daily_events as (
            select code, available, max(period_end) as period_end from reports group by 1,2
        ), events as (
            select code, available, max(period_end) over(partition by code order by available) as period_end
            from daily_events
        ), matched as (
            select s.*, e.period_end
            from scope s asof left join events e on s.code=e.code and s.day>=e.available
        ), inputs as (
            select s.*, r.available, r.revenue, y.revenue as previous_revenue,
                   case when month(r.period_end)=12 then r.revenue
                        else r.revenue+a.revenue-y.revenue end as rev_ttm,
                   case when month(y.period_end)=12 then y.revenue
                        else y.revenue+b.revenue-z.revenue end as prev_rev_ttm,
                   case when month(r.period_end)=12 then r.net_income
                        else r.net_income+a.net_income-y.net_income end / nullif(r.assets,0) as roa,
                   case when month(y.period_end)=12 then y.net_income
                        else y.net_income+b.net_income-z.net_income end / nullif(y.assets,0) as prev_roa,
                   case when month(r.period_end)=12 then r.parent_income
                        else r.parent_income+a.parent_income-y.parent_income end as parent_ttm,
                   r.parent_equity
            from matched s
            left join reports r on r.code=s.code and r.period_end=s.period_end and r.available<=s.day
            left join reports y on y.code=s.code and y.period_end=r.period_end-interval '1 year' and y.available<=s.day
            left join reports z on z.code=s.code and z.period_end=r.period_end-interval '2 years' and z.available<=s.day
            left join reports a on a.code=s.code and a.period_end=make_date(year(r.period_end)-1,12,31) and a.available<=s.day
            left join reports b on b.code=s.code and b.period_end=make_date(year(r.period_end)-2,12,31) and b.available<=s.day
        )
        select code, day, period_end, available,
               revenue/nullif(previous_revenue,0)-1 as Rev_YoY,
               rev_ttm/nullif(prev_rev_ttm,0)-1 as Revenue_TTM_YoY,
               (roa-prev_roa)/nullif(abs(prev_roa),0) as ROA_TTM_YoY,
               parent_ttm/nullif(parent_equity,0) as ROE_TTM
        from inputs""")
    assert q("""select count(*), count(distinct (code,day)),
                       countif(available>day or (period_end is not null and available is null))
                from financial_daily""").fetchone() == (stock_days, stock_days, 0)

    out.mkdir(exist_ok=False)
    for label, columns, relation in (
        ("l7", factors, "scope left join l7 using(code,day)"),
        ("csmar_proxy", proxies, "financial_daily"),
    ):
        metrics = ", ".join(
            f"""count(*) filter(where isfinite("{f}")) as "{f}_finite_days",
                count(distinct code) filter(where isfinite("{f}")) as "{f}_stocks",
                count(distinct day) filter(where isfinite("{f}")) as "{f}_dates" """
            for f in columns
        )
        q(f"""copy (select coalesce(year(day)::varchar,'ALL') as year,
                   count(*) as stock_days, {metrics} from {relation}
                   group by grouping sets ((),(year(day))) order by year)
              to ? (header true)""", [str(out / f"{label}_coverage.csv")])
        print(label, q(f"select {metrics} from {relation}").fetchone(), flush=True)
    q("""copy (select * from financial_daily
               where day = date '2025-12-31' order by code)
         to ? (format parquet, compression zstd)""", [str(out / "proxy_last_day.parquet")])
    (out / "manifest.json").write_text(json.dumps({
        "purpose": "exploratory full-market execution and coverage check",
        "duckdb": duckdb.__version__,
        "script_sha256": sha256(Path(__file__)),
        "input_sha256": {p.as_posix(): digest for p, digest in inputs.items()},
        "output_sha256": {p.name: sha256(p) for p in sorted(out.iterdir())},
        "stock_days": stock_days,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
