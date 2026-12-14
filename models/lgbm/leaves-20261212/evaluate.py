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
        ic.append((d,len(h),h.ret.count()))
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

leaves=[7,15,31]
def load(y,l):
    z=pd.read_parquet(f'{y}-{l}.parquet')
    return z.rename(columns={'1500':'score'})
def main():
    for n in ['weekly','ledger']:Path(n).mkdir(exist_ok=True)
    p=Panel()
    assert p.index.index.is_unique
    if len(sys.argv)>1:
        cases={f'L{l}':dict.fromkeys(years,l) for l in map(int,sys.argv[1:])}
    else:
        trials=[]
        for l in leaves:
            for y in years:
                z=load(y,l)
                g=z[z.validation&z.ret.notna()]
                for skip in [0,4]:
                    h=g[g.trade_date>=sorted(g.trade_date.unique())[skip]]
                    assert h.ex.max()<str(y)
                    trials.append(dict(year=y,depth=6,trees=1500,leaves=l,skip=skip,start=h.trade_date.min(),end=h.trade_date.max(),last_label=h.ex.max(),weeks=h.trade_date.nunique(),N=len(h),mse=np.mean((h.ret-h.score)**2)))
        table=pd.DataFrame(trials).sort_values(['mse','leaves'])
        table.to_csv('validation.csv',index=False)
        cases={f'L{l}':dict.fromkeys(years,l) for l in leaves}
        if all(Path(f'weekly/L{l}_size100.csv').exists() for l in leaves):cases={}
        for skip,name in [(0,'chosen'),(4,'shift')]:
            cases[name]=table[table.skip==skip].drop_duplicates('year').set_index('year').leaves.to_dict()
    for name,sel in cases.items():
        g=pd.concat([load(y,sel[y]).query('not validation') for y in years])
        g.to_parquet(name+'.parquet',index=False)
        run(p,g,name)
        if name=='L15':assert np.allclose(pd.read_csv('weekly/L15.csv').net,pd.read_csv('../lgbm-grid-20261212/weekly/d6t1500.csv').net,atol=1e-10,rtol=0)
        if name.startswith('L'):
            for sl in [.00005,.0002]:run(p,g,name+('_low' if sl<.0001 else '_high'),sl)
            for size in [10,50,100]:run(p,g,name+'_size'+str(size),impact=.001,size=size*1000000)
if __name__=='__main__':main()

