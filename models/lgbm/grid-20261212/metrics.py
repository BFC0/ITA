from evaluate import *
def ann(x):return (1+x).prod()**(52/len(x))-1
def dd(x):
 v=(1+x).cumprod()
 return (v/v.cummax().clip(lower=1)-1).min()
def ratio(x):return x.mean()/x.std()*np.sqrt(52) if x.std()>0 else np.nan
def measure(g,period):
 b=g.benchmark
 for name in ['gross','net','fund','benchmark','fund_active','relative']:
    x=(1+g.fund)/(1+b)-1 if name=='relative' else g[name]
    active=x-b if name not in ['relative','fund_active'] else g.fund-b
    yield dict(model=g.model.iloc[0],period=period,series=name,N=len(x),first=g.signal.iloc[0],last=g.end.iloc[-1],total=(1+x).prod()-1,annual=ann(x),excess=ann(x)-ann(b) if name not in ['relative','fund_active'] else ann(g.fund)-ann(b),relative_annual=ann((1+active+b)/(1+b)-1),vol=x.std()*np.sqrt(52),sharpe=ratio(x),IR=ratio(active),TE=active.std()*np.sqrt(52),MDD=dd(x),arithmetic_excess=active.mean()*52)
def regress(g,period):
 A=np.column_stack([np.ones(len(g)),g[['MKT','SMB','HML']]])
 inv=np.linalg.inv(A.T@A)
 for k in ['fund','benchmark','fund_active']:
    y=g[k].values
    beta=inv@A.T@y
    u=y-A@beta
    xu=A*u[:,None];S=xu.T@xu
    for lag in range(1,5):
        c=xu[lag:].T@xu[:-lag]
        S+=(1-lag/5)*(c+c.T)
    se=np.sqrt(np.diag(inv@S@inv))
    yield dict(model=g.model.iloc[0],period=period,series=k,N=len(y),alpha52=beta[0]*52,R2=1-u@u/((y-y.mean())**2).sum(),**{n+s:v for n,b,e in zip(['alpha','market','size','value'],beta,se) for s,v in [('',b),('_se',e),('_lo',b-1.96*e),('_hi',b+1.96*e)]})
def main():
 stats=[];risk=[];ff=[];rolling=[];allw=[]
 proxy=pd.read_csv('proxy.csv')
 lin=pd.read_csv('linear.csv')
 for path in sorted(Path('weekly').glob('*.csv')):
    a=pd.read_csv(path).merge(proxy,on=['signal','end'],validate='1:1')
    assert len(a)==len(orig) and not a.isna().any().any()
    assert np.allclose(a.fee,(a.buy+a.sell)*.001)
    assert np.allclose(a.fund_nav,(1+a.fund).cumprod())
    assert np.allclose(a.fund_relative_nav,a.fund_nav/a.benchmark_nav)
    assert np.allclose(a.benchmark,orig['index'])
    assert (a.end.values[:-1]==a.signal.values[1:]).all()
    orders=pd.read_parquet('ledger/'+path.stem+'.parquet')
    assert np.allclose(orders.groupby('signal').commission.sum(),a.fee,atol=.001)
    assert (orders.loc[orders.reason.isin(['up','down','no_quote']),'filled'].abs()<1e-6).all()
    allw.append(a)
    for period,g in [('all',a),*a.groupby('year')]:
        stats.extend(measure(g,period))
        ff.extend(regress(g,period))
        risk.append(dict(model=path.stem,period=period,IC=g.ic.mean(),linear_IC=lin[lin.signal.isin(g.signal)].ic.mean(),turnover=g.two_way_turnover.mean()*52,unfilled=g.unfilled.sum()/g.requested.sum(),max_part=g.max_part.max(),unknown=g.unknown_adv.sum(),target=g.holdings.mean(),actual=g.actual_n.mean(),utilization=g.invested.mean(),sector_gap=g.actual_gap.max(),**{k:g[k].sum() for k in 'buy sell fee slippage impact management custody up_n up_amt down_n down_amt delist_writeoff'.split()}))
    if path.stem=='chosen':
        for i in range(52,len(a)+1):rolling.extend(regress(a.iloc[i-52:i],a.signal.iloc[i-1]))
        exposure(orders)
 pd.concat(allw).to_csv('all-weeks.csv',index=False)
 for data,name in [(stats,'metrics'),(risk,'execution'),(ff,'ff-proxy'),(rolling,'rolling')]:pd.DataFrame(data).to_csv(name+'.csv',index=False)
def exposure(orders):
 p=Panel();s=pd.read_parquet('style.parquet')
 out=[]
 for d,h in s.groupby('trade_date'):
    ref=p.b[p.snaps[p.snaps.searchsorted(d)-1]]
    a=orders[orders.signal==d].set_index('code').actual.reindex(p.stocks).fillna(0).values
    h=h.set_index('stock_code').reindex(p.stocks)
    for n in ['size','bp']:
        x=h[n].fillna(0).values
        out.append([d,n,a@x,ref@x,(a-ref)@x,a@h[n].isna(),ref@h[n].isna(),abs(a-ref).max()])
 pd.DataFrame(out,columns='signal style actual index active missing_actual missing_index max_stock_gap'.split()).to_csv('exposures.csv',index=False)
if __name__=='__main__':main()
