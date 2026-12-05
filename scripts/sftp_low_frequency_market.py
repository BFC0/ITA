import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from numpy.lib.stride_tricks import sliding_window_view

from sftp_low_frequency_io import start, write_coverage

ARGS, OUT, DB, REF = start("market")
import duckdb


con=duckdb.connect()
con.execute("set threads=4")
con.execute("create view eod_prices as from read_parquet(" + "'" + (DB/"eod_prices.parquet").as_posix().replace("'", "''") + "')")
d=con.sql("""
select stock_code,trade_date,close_price,adjusted_close,high_price,low_price,volume,turnover,trade_status
from eod_prices order by 1,2
""").df()

def rank_corr(left, right, window):
    result = np.full(len(left), np.nan)
    if len(left) < window:
        return result
    a = rankdata(sliding_window_view(left.to_numpy(), window), axis=1)
    b = rankdata(sliding_window_view(right.to_numpy(), window), axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    scale = np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
    result[window-1:] = (a*b).sum(axis=1) / np.where(scale > 0, scale, np.nan)
    return result

def slope(series, window):
    t = np.arange(window, dtype=float)
    t -= t.mean()
    values = np.full(len(series), np.nan)
    if len(values) >= window:
        values[window-1:] = np.convolve(series.to_numpy(), t[::-1], mode="valid") / (t @ t)
    return pd.Series(values, index=series.index)

calendar=pd.Index(d.trade_date.unique()).sort_values()
year_labels=sorted(set(x[:4] for x in calendar))
year_slices=[slice(*calendar.searchsorted([x,str(int(x)+1)])) for x in year_labels]
source=pd.read_parquet(REF/"AShareDescription.parquet").set_index("stock_code")
summary={}
writer=None
fields_by_factor={}
for stock,g in d.groupby("stock_code",sort=False):
    if stock in source.index:
        lo=source.loc[stock,"list_date"]
        hi=source.loc[stock,"delist_date"] or calendar[-1]
    else:
        lo,hi=g.trade_date.iloc[[0,-1]]
    g=g.set_index("trade_date").reindex(calendar)
    listed=(calendar>=lo)&(calendar<=hi)
    eligible=g.trade_status.notna()&g.trade_status.ne("停牌")&listed
    def pos(col):
        x=g[col].astype(float)
        return x.where((x>0)&np.isfinite(x)&eligible)
    px=pos("adjusted_close")
    raw=pos("close_price")
    vol=pos("volume")*100
    amount=pos("turnover")*1000
    ret=px/px.shift()-1
    high_low=pos("high_price")/pos("low_price")
    r=px.diff()
    cl=raw/pos("low_price")-1
    inputs=dict(close=px,raw_close=raw,volume=vol,amount=amount,returns=ret,high_low=high_low,
                low=pos("low_price"), five_day_return=px/px.shift(5)-1)
    out={
      "Close_Ln":(np.log(raw),"raw_close"),
      "MaxReturn_20D":(ret.rolling(20).max(),"returns"),
      "Close2MaxClose_240D":(px/px.rolling(240).max()-1,"close"),
      "CL":(cl.rolling(5).sum(),"raw_close low"),
      "CloseTrend_240D_Reg":(slope(np.log(px),240),"close"),
      "DayReturn_5D_Reg":(slope(inputs["five_day_return"],5),"five_day_return"),
    }
    for k in [1,5,20,60,120,180,240,720,1200]:
        out[f"RTN_{k}D"]=(px/px.shift(k)-1,"close")
    for k in [5,20,60]:
        out[f"High2Low_{k}D"]=(px.rolling(k).max()/px.rolling(k).min(),"close")
        out[f"Bias_{k}D"]=((px-px.rolling(k).mean())/px,"close")
        up=r.clip(lower=0).rolling(k).mean()
        down=(-r.clip(upper=0)).rolling(k).mean()
        out[f"RSI_{k}D"]=(100*up/(up+down),"close")
    for k in [20,60,240]:
        out[f"RealizedVolatility_{k}D"]=(ret.rolling(k).std(),"returns")
    for k in [60,240]:
        out[f"RealizedSkewness_{k}D"]=(ret.rolling(k).skew(),"returns")
        out[f"RealizedKurtosis_{k}D"]=(ret.rolling(k).kurt()+3,"returns")
    for k in [20,240]:
        out[f"Amount_{k}D_Avg"]=(amount.rolling(k).mean(),"amount")
        out[f"ILLIQ_{k}D"]=((ret.abs()/amount).rolling(k).mean(),"returns amount")
    out["Vol_20D_240D_Avg"]=(vol.rolling(20).mean()/vol.rolling(240).mean(),"volume")
    out["Vol_20D_CV"]=(vol.rolling(20).std()/vol.rolling(20).mean(),"volume")
    for k in (5,20,60):
        out[f"High2Low_Vol_{k}D_Corr"] = (rank_corr(high_low, vol, k), "high_low volume")
    if ARGS.values:
        import pyarrow as pa
        import pyarrow.parquet as pq
        frame = pd.DataFrame({name: np.where(eligible & np.isfinite(value), value, np.nan)
                              for name, (value, _) in out.items()}, index=calendar)
        frame.insert(0, "stock_code", stock)
        frame.insert(1, "trade_date", calendar)
        table = pa.Table.from_pandas(frame.loc[listed].reset_index(drop=True), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUT/"market.parquet", table.schema)
        writer.write_table(table)
    for name,(value,fields) in out.items():
        required=fields.split()
        fields_by_factor[name]=required
        masks=np.column_stack([listed,eligible,eligible&np.isfinite(value)]+
                              [eligible&~np.isfinite(inputs[x]) for x in required])
        stats=np.array([masks[s].sum(axis=0) for s in year_slices])
        if name not in summary:
            summary[name]=stats
        else:
            summary[name]+=stats
rows=[]
for name,stats in summary.items():
    req=fields_by_factor[name]
    for year,count in zip(year_labels,stats):
        rows.append(dict(family="外部低频目录式重算",factor=name,year=year,expected=count[0],
                         eligible=count[1],finite=count[2],required_fields=" ".join(req),
                         invalid_inputs_on_eligible=json.dumps(dict(zip(req,count[3:].tolist()))),blocker=""))
if writer is not None:
    writer.close()
write_coverage(rows, OUT, "market")

