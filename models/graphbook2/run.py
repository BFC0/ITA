import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS']:os.environ[k]='1'
from prepare import *
from concurrent.futures import ProcessPoolExecutor
def run(task):
 model,case=task
 s,sl,size,impact=cases[case]
 p=joblib.load(out/'panel.joblib',mmap_mode='r')
 e.BUDGET=size*1e6
 states={};books={k:[] for k in methods};weeks={k:[] for k in methods}
 for year in range(2023,2026):
    c=cfg['profiles'][cfg['schedule']['B']['main'][str(year)]]
    e.LIMIT=c['limit'];e.ANNUAL=max(104,c['annual']);e.CAP=c['cap'];e.GAMMA=c['gamma']
    version='20261221-shift4' if s else '20261221-main'
    p.scale=read(R/f'artifacts/models/graphva2/{version}/{year}-{s}-Graph.json')['alpha']
    f=pd.read_parquet(out/f'{year}-{s}-test.parquet',columns=['trade_date','stock_code','ent','nd',model]).sort_values(['trade_date','stock_code'])
    x=f.pivot(index='trade_date',columns='stock_code',values=model)
    a=x.rank(axis=1,pct=True)
    contexts={}
    for method in methods:
        shot=method in ('formula','raw','m2all')
        e.Q=0 if shot else c['q'];e.BUF=c['buf'];e.BON=0 if shot else c['bonus']/1e4
        mode='raw' if method in ('off','raw') else 'm2' if method=='m2all' else c['mode']
        if mode not in contexts:
            v={'raw':lambda:x,'m2':lambda:a.rolling(2,min_periods=1).mean(),'e30':lambda:a.ewm(alpha=.3,adjust=False,ignore_na=False).mean()}[mode]()
            f['score']=v.to_numpy()[v.index.get_indexer(f.trade_date),v.columns.get_indexer(f.stock_code)]
            contexts[mode]=[(d,g.nd.iloc[0],p.period(d,g,g.nd.iloc[0])) for d,g in f.groupby('trade_date')]
        w,_,states[method],o=e.simulate(p,contexts[mode],c['tc']/1e4,True,states.get(method),sl/1e4,impact)
        books[method].extend(o);weeks[method].append(w.assign(year=year,mode=mode,alpha=p.scale))
 for method in methods:
    tag=f'{case}-{model}-{method}'
    w=pd.concat(weeks[method],ignore_index=True)
    t=pd.concat(books[method],ignore_index=True)
    assert len(w)==153 and np.allclose(w.start.values[1:],(w.start*(1+w.net)).values[:-1])
    assert np.allclose(t.groupby('signal').commission.sum(),w.fee) and np.allclose(w.fee,.001*(w.buy+w.sell))
    assert w.target_share.min()>=.60 and (t.loc[t.filled!=0,'raw_open']>0).all()
    t.to_parquet(out/f'{tag}.parquet',index=False)
    w.to_csv(out/f'{tag}.csv',index=False)
 print(task,'done',flush=True)
if __name__=='__main__':
 verify(out/'panel.joblib',read(out/'design.json')['panel'])
 with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(m,c) for c in cases for m in ('Graph',)]))

