from pathlib import Path
import hashlib,json,sys
import duckdb,polars as pl
D=Path(__file__).resolve().parent
R=D.parents[1]
run=R/'outputs/lgbm-month-end-20261206'
db=run/'input/db'
def hashfile(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h):
    if hashfile(p)!=h: raise ValueError(p)
def read(p): return json.loads(p.read_text(encoding='utf8'))
def prepare():
    mf=read(R/'outputs/combined-data-20261205/manifest.json')
    verify(R/'outputs/combined-data-20261205/combined.zip',mf['zip_sha256'])
    for name in ['eod_prices.parquet','market_cap.parquet']:verify(db/name,mf['members'][name]['sha256'])
    c=duckdb.connect(config={'threads':4})
    c.execute(f"create view e as select * from '{(db/'eod_prices.parquet').as_posix()}'")
    c.execute("""create table calendar as with t as(select distinct trade_date d from e) select d,lag(d) over(order by d) prev,lead(d) over(order by d) ent,lead(d,6) over(order by d) ex, row_number() over(partition by date_trunc('week',strptime(d,'%Y%m%d')) order by d desc) r from t""")
    c.execute(f"""copy (with quotes as(select stock_code,trade_date,open_price::double*adjusted_close/close_price op from e where trade_status!='停牌' and open_price>0 and close_price>0 and adjusted_close>0 and volume>0) select e.stock_code,d trade_date,prev,ent,ex,b.op/a.op-1 ret from calendar join e on d=e.trade_date left join quotes a on ent=a.trade_date and e.stock_code=a.stock_code left join quotes b on ex=b.trade_date and e.stock_code=b.stock_code where r=1 and d between '20160101' and '20251231' and regexp_full_match(e.stock_code,'(6[0-9]{{5}}[.]SH|[03][0-9]{{5}}[.]SZ|[0-9]{{6}}[.]BJ)') and e.trade_status!='停牌' and e.volume>0 and e.adjusted_close>0 and e.turnover>0 order by d,e.stock_code) to '{(D/'keys.parquet').as_posix()}'""")
if __name__=='__main__':prepare()
