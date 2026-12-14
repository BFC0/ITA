import engine as e
from engine import *
import lightgbm as lgb
import time
orig=pd.read_csv(D/'portfolio.csv',dtype={'signal':str,'end':str})
years=[2023,2024,2025]
def run(p,g,name,sl=.0001,impact=0,size=10_000_000):
    e.BUDGET=size
    periods=[];ic=[]
    for d,h in g.groupby('trade_date',sort=True):
        h=h.sort_values('stock_code')
        nd=orig.loc[orig.signal==d,'end'].item()
        periods.append((d,nd,p.period(d,h,nd)))
        ic.append((d,len(h),h.ret.count(),h.score.corr(h.ret,method='spearman')))
    assert [x[0] for x in periods]==list(orig.signal)
    state=None;out=[];exp=[];orders=[]
    for yr in years:
        tc=orig[orig.signal.str.startswith(str(yr))].tc.unique().item()
        r,x,state,o=simulate(p,[a for a in periods if a[0].startswith(str(yr))],tc,True,state,sl,impact)
        out.append(r);exp.extend(x);orders.extend(o)
    a=pd.concat(out,ignore_index=True)
    assert np.allclose(a.start.iloc[1:],(a.start*(1+a.net)).iloc[:-1])
    if name=='base':assert np.allclose(a.net,orig.net,atol=1e-9)
    a['gross']=a.net+(a.fee+a.slippage+a.impact)/a.start
    a['management']=a.start*.008/52
    a['custody']=a.start*.001/52
    a['tax']=a['performance_fee']=0
    a['fund']=a.net-(a.management+a.custody)/a.start
    a['benchmark']=a['index']
    a['model']=name
    a['year']=a.signal.str[:4]
    a['ic']=[x[-1] for x in ic]
    a['universe']=[x[1] for x in ic]
    a['labels']=[x[2] for x in ic]
    a['execution']=[p.dates[x[2][0]+1] for x in periods]
    a['end_assets']=a.start*(1+a.net)
    for k in ['benchmark','gross','net','fund']:
        v=(1+a[k]).cumprod()
        a[k+'_nav']=v
        a[k+'_dd']=v/v.cummax().clip(lower=1)-1
        if k!='benchmark':
            rel=v/a.benchmark_nav
            a[k+'_active']=a[k]-a.benchmark
            a[k+'_relative_nav']=rel
            a[k+'_relative_dd']=rel/rel.cummax().clip(lower=1)-1
    pd.concat(orders).to_parquet(f'ledger/{name}.parquet',index=False)
    pd.DataFrame(exp,columns=['signal','sector','benchmark','target','actual']).to_csv(f'ledger/{name}.csv',index=False)
    a.to_csv(f'weekly/{name}.csv',index=False)
    print(time.ctime(),name,a.fund_nav.iloc[-1])
def main():
    for n in ['weekly','ledger']:Path(n).mkdir(exist_ok=True)
    p=Panel()
    assert p.index.index.is_unique
    b=pd.read_parquet(D/'predictions.parquet')
    run(p,b[b.split=='test'],'base')
    trials=[];selected={};shift={}
    for yr in years:
        for dep in range(5,10):
            z=pd.read_parquet(f'{yr}-{dep}.parquet')
            g=z[z.validation&z.ret.notna()]
            for n in [500,1000,1500,2000]:
                for skip in [0,4]:
                    h=g[g.trade_date>=sorted(g.trade_date.unique())[skip]]
                    trials.append(dict(year=yr,depth=dep,trees=n,skip=skip,start=h.trade_date.min(),end=h.trade_date.max(),last_label=h.ex.max(),weeks=h.trade_date.nunique(),N=len(h),mse=np.mean((h.ret-h[str(n)])**2)))
        table=pd.DataFrame(trials).sort_values(['mse','depth','trees'])
        for skip,sel in [(0,selected),(4,shift)]:
            top=table[(table.year==yr)&(table.skip==skip)].iloc[0]
            sel[yr]=(int(top.depth),int(top.trees))
    table.to_csv('validation.csv',index=False)
    print(selected,shift)
    def load(yr,dep,n):
        z=pd.read_parquet(f'{yr}-{dep}.parquet',columns=['trade_date','stock_code','ret','validation',str(n)])
        return z[~z.validation].rename(columns={str(n):'score'})
    for name,sel in [('chosen',selected),('shift',shift)]:
        g=pd.concat([load(y,*sel[y]) for y in years])
        g.to_parquet(name+'.parquet',index=False)
        run(p,g,name)
        if name=='chosen':
            for sl in [.00005,.0002]:run(p,g,'low' if sl<.0001 else 'high',sl)
            for size in [10,50,100]:run(p,g,'size'+str(size),impact=.001,size=size*1000000)
    for dep in range(5,10):
        for n in [500,1000,1500,2000]:
            run(p,pd.concat([load(y,dep,n) for y in years]),f'd{dep}t{n}')
if __name__=='__main__':main()
