"""Build snapshot reconciliation and raw-source exception tables."""
import argparse
import hashlib
import json
from pathlib import Path

import duckdb

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
src = args.source.resolve()
out = args.output.resolve()
out.mkdir(exist_ok=True)
db = duckdb.connect()
db.execute("SET memory_limit='3GB'; SET threads=4")

def literal(path):
    return "'" + str(path).replace("'", "''") + "'"

def csv(name):
    return f"read_csv({literal(src / name)}, all_varchar=true)"

def parquet(name):
    return f"read_parquet({literal(src / name)})"

def export(name, query):
    db.execute(f"COPY ({query}) TO {literal(out / name)} (HEADER, FORMAT CSV)")
    print(name, flush=True)

db.execute(f"CREATE TEMP TABLE fq AS SELECT * FROM {csv('tasks/financial-keys.csv')} WHERE \"group\"='2'")
db.execute(f"CREATE TEMP TABLE mq AS SELECT * FROM {csv('tasks/minute-keys.csv')} WHERE \"group\"='2'")
for queue, key in [('fq','report_period'), ('mq','date')]:
    assert db.execute(f"SELECT count(*)=count(DISTINCT (code,{key})) FROM {queue}").fetchone()[0]

export("在途排除.csv", "SELECT * FROM fq WHERE work_status='relay_030' ORDER BY code, report_period")
tables = ['FS_Combas', 'FS_Comins', 'FS_Comscfd']
for table in tables:
    db.execute(f"""CREATE TEMP TABLE {table} AS
        SELECT Stkcd, Accper, count(*) AS clean_rows,
               count(*) FILTER (WHERE Typrep='A') AS consolidated_rows,
               count(*) FILTER (WHERE Typrep='B') AS parent_rows
        FROM {parquet(f'financial/clean/{table}.parquet')} GROUP BY ALL""")
    db.execute(f"""CREATE TEMP TABLE {table}_raw AS
        SELECT Stkcd, try_cast(Accper AS DATE) AS Accper, count(*) AS raw_rows
        FROM {csv(f'financial/raw/{table}.csv')} GROUP BY ALL""")
fields = ", ".join(f"coalesce({t}.{col},0) AS {t}_{col}" for t in tables for col in
                   ['clean_rows','consolidated_rows','parent_rows'])
fields += ", " + ", ".join(f"coalesce({t}_raw.raw_rows,0) AS {t}_raw_rows" for t in tables)
joins = " ".join(f"LEFT JOIN {t} ON {t}.Stkcd=left(q.code,6) AND {t}.Accper=try_cast(q.report_period AS DATE)"
                 for t in [*tables, *(f'{t}_raw' for t in tables)])
gap = literal(src / 'financial/report-periods-without-local-pdf.json')
export("财报逐期对账.csv", f"""
    SELECT q.*, {fields},
      CASE WHEN g.code IS NOT NULL THEN '缺本地PDF'
           ELSE '需核公告原文和字段版本' END AS evidence_status,
      false AS research_eligible
    FROM fq q {joins}
    LEFT JOIN (SELECT DISTINCT code, report_period FROM read_json_auto({gap}, columns={{code:'VARCHAR',report_period:'VARCHAR'}})) g
      USING(code, report_period)
    WHERE q.work_status <> 'relay_030' ORDER BY q.code,q.report_period
""")

days = parquet('minute/days.parquet')
export("分钟待核对账.csv", f"""
    SELECT q.*, d.status AS daily_status,d.source_rows,d.positive_rows,d.daily_close,d.daily_shares,
       CASE WHEN q.work_status='missing_source_daily_trade' THEN '缺分钟源'
            ELSE '需核停复牌公告和区间' END AS evidence_status
    FROM mq q LEFT JOIN {days} d USING(code,date) ORDER BY q.code,q.date
""")
for year in range(2016,2026):
    minute = parquet(f'minute/source/{year}.parquet')
    export(f"分钟原始异常-{year}.csv", f"""
    WITH per_day AS (
      SELECT code, replace(left(trade_time,10),'-','') AS date, count(*) AS rows_seen,
        count(DISTINCT trade_time) AS distinct_labels,
        count(*) FILTER (WHERE NOT regexp_full_match(right(trade_time,8),
            '(09:(3[0-9]|[45][0-9])|10:[0-5][0-9]|11:([012][0-9]|30)|13:(0[1-9]|[1-5][0-9])|14:[0-5][0-9]|15:00):00')) AS off_grid,
        count(*) FILTER (WHERE vol IS NULL OR amount IS NULL OR NOT isfinite(vol) OR NOT isfinite(amount)
            OR vol<0 OR amount<0 OR ((vol=0)<>(amount=0))) AS bad_quantity,
        count(*) FILTER (WHERE vol>0 AND (open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL
           OR NOT isfinite(open) OR NOT isfinite(high) OR NOT isfinite(low) OR NOT isfinite(close)
           OR low<=0 OR low>least(open,close) OR high<greatest(open,close))) AS bad_ohlc,
        count(*) FILTER (WHERE vol>0 AND (amount::DOUBLE/vol < low-0.001 OR amount::DOUBLE/vol > high+0.001)) AS vwap_outside,
        count(DISTINCT trade_time) FILTER (WHERE right(trade_time,8) BETWEEN '13:56:00' AND '14:56:00') AS window_labels,
        sum(vol::DOUBLE) AS raw_shares,
        arg_max(close, trade_time) FILTER (WHERE vol>0) AS raw_last_positive_close
      FROM {minute} GROUP BY ALL
    )
    SELECT p.*, d.daily_close,d.daily_shares,d.status,
       p.raw_last_positive_close - d.daily_close AS close_diff,
       p.raw_shares - d.daily_shares AS shares_diff
    FROM per_day p LEFT JOIN {days} d USING(code,date)
    WHERE rows_seen<>241 OR distinct_labels<>rows_seen OR off_grid>0 OR bad_quantity>0 OR bad_ohlc>0 OR vwap_outside>0
       OR window_labels<>61 OR abs(close_diff)>0.001 OR abs(shares_diff)>greatest(1,abs(d.daily_shares)*0.000001)
       OR d.code IS NULL
    ORDER BY p.code,p.date
    """)

def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()

manifest = {
    "snapshot": "2026-12-03",
    "group": 2,
    "minute_snapshot": "halt batch 014",
    "financial_snapshot": "accepted batch 029; relay_030 excluded",
    "financial_excluded": db.execute("SELECT count(*) FROM fq WHERE work_status='relay_030'").fetchone()[0],
    "source_manifest_sha256": sha(src / "manifest.json"),
    "audit_code_sha256": sha(Path(__file__)),
    "duckdb_version": duckdb.__version__,
    "research_eligible": False,
    "outputs": {p.name: sha(p) for p in sorted(out.glob("*.csv"))},
}
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
