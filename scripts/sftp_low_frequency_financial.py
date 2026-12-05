import json
import duckdb
import numpy as np
import pandas as pd

from sftp_low_frequency_io import start, write_coverage

ARGS, OUT, DB, REF = start("financial")
con=duckdb.connect()
con.execute("set threads=4")
for table in ["fin_pit_monthly","eod_prices","market_cap","income","cashflow","dividend"]:
    path = (DB/(table+".parquet")).as_posix().replace("'", "''")
    con.execute(f"create view {table} as from read_parquet('{path}')")
listing = (REF/'AShareDescription.parquet').as_posix().replace("'", "''")
m=con.sql(f"""
with obs as (select stock_code,min(trade_date) lo,max(trade_date) hi from eod_prices group by 1),
bounds as (
  select coalesce(s.stock_code,o.stock_code) stock_code,
         coalesce(s.list_date,o.lo) lo, coalesce(s.delist_date,case when s.stock_code is null then o.hi end,'99999999') hi
  from '{listing}' s full join obs o using(stock_code)),
months as (select distinct month_end from fin_pit_monthly),
price_days as (select left(trade_date,6) ym,max(trade_date) trade_date from eod_prices group by 1),
cap as (select stock_code,trade_date,max(total_mv) total_mv,max(float_mv) float_mv from market_cap
        where trade_date in (select trade_date from price_days) group by 1,2),
div as (
 select f.stock_code,f.month_end,sum(d.total_cash_div) cash_div,count(*) events,
        count_if(d.total_cash_div is null) null_events
 from fin_pit_monthly f join dividend d on f.stock_code=d.stock_code
 and d.ex_date<=f.month_end and cast(d.ex_date as integer)>cast(f.month_end as integer)-10000
 and d.announce_date<=f.month_end group by 1,2)
select b.stock_code, m.month_end,
  f.* exclude (stock_code,month_end), c.total_mv, c.float_mv,
  y.revenue revenue_ytd_ly, d.cash_div, d.events, d.null_events,
  a.report_period latest_annual_period, a.net_profit_parent annual_net_profit, a.revenue annual_revenue, cf.operating_cf annual_ocf, cf.fcff annual_fcff,
  i0.selling_expenses selling_ytd,i0.admin_expenses admin_ytd,i0.financial_expenses financial_ytd,
  i0.selling_expenses+i1.selling_expenses-i2.selling_expenses selling_ttm_old,
  i0.admin_expenses+i1.admin_expenses-i2.admin_expenses admin_ttm_old,
  i0.financial_expenses+i1.financial_expenses-i2.financial_expenses financial_ttm_old,
  c0.fcff fcff_ytd,c0.fcff+c1.fcff-c2.fcff fcff_ttm_old
from months m join bounds b on m.month_end between b.lo and b.hi
left join fin_pit_monthly f on f.stock_code=b.stock_code and f.month_end=m.month_end and f.report_visible_date<=m.month_end
left join income y on y.stock_code=b.stock_code
 and cast(y.report_period as integer)=try_cast(f.report_period as integer)-10000
 and y.visible_date<=m.month_end and coalesce(y.superseded_date,'99999999')>m.month_end
left join income i0 on i0.stock_code=b.stock_code and i0.report_period=f.report_period
 and i0.visible_date<=m.month_end and coalesce(i0.superseded_date,'99999999')>m.month_end
left join income i1 on i1.stock_code=b.stock_code and try_cast(i1.report_period as integer)=
 ((try_cast(left(f.report_period,4) as integer)-1)*10000+1231)
 and i1.visible_date<=m.month_end and coalesce(i1.superseded_date,'99999999')>m.month_end
left join income i2 on i2.stock_code=b.stock_code and try_cast(i2.report_period as integer)=try_cast(f.report_period as integer)-10000
 and i2.visible_date<=m.month_end and coalesce(i2.superseded_date,'99999999')>m.month_end
left join cashflow c0 on c0.stock_code=b.stock_code and c0.report_period=f.report_period
 and c0.visible_date<=m.month_end and coalesce(c0.superseded_date,'99999999')>m.month_end
left join cashflow c1 on c1.stock_code=b.stock_code and try_cast(c1.report_period as integer)=
 ((try_cast(left(f.report_period,4) as integer)-1)*10000+1231)
 and c1.visible_date<=m.month_end and coalesce(c1.superseded_date,'99999999')>m.month_end
left join cashflow c2 on c2.stock_code=b.stock_code and try_cast(c2.report_period as integer)=try_cast(f.report_period as integer)-10000
 and c2.visible_date<=m.month_end and coalesce(c2.superseded_date,'99999999')>m.month_end
left join price_days p on p.ym=left(m.month_end,6)
left join cap c on c.stock_code=b.stock_code and c.trade_date=p.trade_date
left join div d on d.stock_code=b.stock_code and d.month_end=m.month_end
left join lateral (
 select report_period,net_profit_parent,revenue from income i where i.stock_code=b.stock_code
 and right(i.report_period,4)='1231' and i.visible_date<=m.month_end
 and coalesce(i.superseded_date,'99999999')>m.month_end
 order by report_period desc, visible_date desc, version desc limit 1
) a on true
left join lateral (
 select operating_cf,fcff from cashflow i where i.stock_code=b.stock_code
 and right(i.report_period,4)='1231' and i.visible_date<=m.month_end
 and coalesce(i.superseded_date,'99999999')>m.month_end
 order by report_period desc, visible_date desc, version desc limit 1
) cf on true
""").df()
assert not m.duplicated(["stock_code","month_end"]).any()
m=m.astype({c:"float64" for c in m.select_dtypes("number").columns})
mv=m.total_mv.where(m.total_mv>0)*10000
m["cash_div"]=m.cash_div.where(m.null_events.eq(0))
catalog={
"DP_LTM":(m.cash_div/mv,"cash_div total_mv"),
"EP_TTM":(m.net_profit_parent_ttm/mv,"net_profit_parent_ttm total_mv"),
"BP_LR":(m.equity_parent/mv,"equity_parent total_mv"),
"EP_LYR":(m.annual_net_profit/mv,"annual_net_profit total_mv"),
"OCFP_TTM":(m.operating_cf_ttm/mv,"operating_cf_ttm total_mv"),
"OCFP_LYR":(m.annual_ocf/mv,"annual_ocf total_mv"),
"FCFP_LYR":(m.annual_fcff/mv,"annual_fcff total_mv"),
"SP_TTM":(m.revenue_ttm/mv,"revenue_ttm total_mv"),
"SP_LYR":(m.annual_revenue/mv,"annual_revenue total_mv"),
"MarketCap": (mv,"total_mv"),"MktCap_Ln":(np.log(mv),"total_mv"),
"FloatCap": (m.float_mv.where(m.float_mv>0)*10000,"float_mv"),
"FloatCap_Ln": (np.log(m.float_mv.where(m.float_mv>0)*10000),"float_mv"),
"Asset_LR":(m.total_assets,"total_assets"),"Asset_LR_Ln":(np.log(m.total_assets.where(m.total_assets>0)),"total_assets"),
"Revenue_TTM":(m.revenue_ttm,"revenue_ttm"),"Revenue_TTM_Ln":(np.log(m.revenue_ttm.where(m.revenue_ttm>0)),"revenue_ttm"),
"ROE_TTM":(2*m.net_profit_all_ttm/(m.equity_all+m.equity_all_ly),"net_profit_all_ttm equity_all equity_all_ly"),
"ROA_TTM":(2*m.net_profit_all_ttm/(m.total_assets+m.total_assets_ly),"net_profit_all_ttm total_assets total_assets_ly"),
"CFROE_TTM":(2*m.operating_cf_ttm/(m.equity_all+m.equity_all_ly),"operating_cf_ttm equity_all equity_all_ly"),
"CFROA_TTM":(2*m.operating_cf_ttm/(m.total_assets+m.total_assets_ly),"operating_cf_ttm total_assets total_assets_ly"),
"Revenue2Asset":(2*m.revenue_ttm/(m.total_assets+m.total_assets_ly),"revenue_ttm total_assets total_assets_ly"),
"GrossMargin_TTM":((m.revenue_ttm-m.operating_cost_ttm)/m.revenue_ttm,"revenue_ttm operating_cost_ttm"),
"OperProfitMargin_TTM":(m.operating_profit_ttm/m.revenue_ttm,"operating_profit_ttm revenue_ttm"),
"NetProfitMargin_TTM":(m.net_profit_all_ttm/m.revenue_ttm,"net_profit_all_ttm revenue_ttm"),
"OCF2OperProfit_TTM":(m.operating_cf_ttm/m.operating_profit_ttm,"operating_cf_ttm operating_profit_ttm"),
"Capex2Revenue":(m.capex_ttm/m.revenue_ttm,"capex_ttm revenue_ttm"),
}
for prefix,col in [("NetProfit","net_profit_all"),("OCF","operating_cf"),("OperProfit","operating_profit"),("Revenue","revenue")]:
    for flavor in ["sq","ttm"]:
        a=f"{col}_{flavor}"
        b=f"{a}_ly"
        catalog[f"{prefix}_{flavor.upper()}_YoY"]=(m[a]/m[b]-1,f"{a} {b}")
for factor,f in [("Debt_LR_Gr","total_liabilities"),("Equity_LR_Gr","equity_all"),("Asset_LR_Gr","total_assets")]:
    catalog[factor]=((m[f]-m[f+"_ly"])/m[f+"_ly"].abs(),f"{f} {f}_ly")
is_annual=m.report_period.fillna("").str.endswith("1231")
for col,annual in {"selling":"selling_ytd",
                   "admin":"admin_ytd","financial":"financial_ytd","fcff":"fcff_ytd"}.items():
    m[col+"_ttm"]=np.where(is_annual,m[annual],m[col+"_ttm_old"])
catalog.update({
    "FCFP_TTM":(m.fcff_ttm/mv,"fcff_ttm total_mv"),
    "GrossProfit2SalesExpenses_TTM":((m.revenue_ttm-m.operating_cost_ttm)/m.selling_ttm,
                                    "revenue_ttm operating_cost_ttm selling_ttm"),
    "ThreeCosts2Revenue_TTM":((m.selling_ttm+m.admin_ttm+m.financial_ttm)/m.revenue_ttm,
                              "selling_ttm admin_ttm financial_ttm revenue_ttm"),
})
for name,profit,base in [("ROA","net_profit_all_ttm","total_assets"),("ROE","net_profit_all_ttm","equity_all")]:
    # Exact month lag on the already point-in-time ratio history.
    ratio=2*m[profit]/(m[base]+m[base+"_ly"])
    history=pd.Series(ratio.to_numpy(),index=pd.MultiIndex.from_arrays([m.stock_code,m.month_end.str[:6]]))
    lag_ym=(m.month_end.str[:6].astype(int)-100).astype(str)
    m[name+"_ttm"]=ratio.replace([np.inf,-np.inf],np.nan)
    lag=history.reindex(pd.MultiIndex.from_arrays([m.stock_code,lag_ym])).to_numpy()
    m[name+"_ttm_last_year"]=np.where(np.isfinite(lag),lag,np.nan)
    catalog[name+"_TTM_YoY"]=(m[name+"_ttm"]/m[name+"_ttm_last_year"]-1,
                               name+"_ttm "+name+"_ttm_last_year")
m["gross_margin"]=catalog["GrossMargin_TTM"][0].replace([np.inf,-np.inf],np.nan)
history=pd.Series(m.gross_margin.to_numpy(),index=pd.MultiIndex.from_arrays([m.stock_code,m.month_end.str[:6]]))
m["gross_margin_ly"]=history.reindex(pd.MultiIndex.from_arrays([m.stock_code,lag_ym])).to_numpy()
catalog["GrossMargin_TTM_YoY"]=(m.gross_margin/m.gross_margin_ly-1,"gross_margin gross_margin_ly")
from sftp_low_frequency_financial_history import extend_catalog
derived_inputs = extend_catalog(con, m, catalog)

if ARGS.values:
    keys = m[["stock_code", "month_end"]]
    values = pd.DataFrame({name: value.where(np.isfinite(value))
                           for name, (value, _) in catalog.items()})
    pd.concat([keys, values], axis=1).to_parquet(OUT/"financial.parquet", index=False)

rows=[]
for name, (result, fields) in catalog.items():
    for year, idx in m.groupby(m.month_end.str[:4]).groups.items():
        finite = int(np.isfinite(result.loc[idx]).sum())
        missing = {k: int((~np.isfinite(np.asarray(derived_inputs[k])[idx] if k in derived_inputs
                                       else m.loc[idx,k])).sum()) for k in fields.split()}
        if "total_mv" in missing:
            missing["total_mv"] = int((~np.isfinite(mv.loc[idx])).sum())
        rows.append(dict(factor=name,year=year,expected=len(idx),eligible=len(idx),finite=finite,
                         required_fields=fields,invalid_inputs_on_eligible=json.dumps(missing)))
write_coverage(rows, OUT, "financial")

