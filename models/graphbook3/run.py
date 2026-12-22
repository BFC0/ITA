import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS']:os.environ[k]='1'
from settings import *
from concurrent.futures import ProcessPoolExecutor
def run(task):
 model,case=task
 s,sl,size,impact=cases[case]
 p=joblib.load(out/'panel.joblib',mmap_mode='r')
 e.BUDGET=size*1e6
 states={};books={k:[] for k in methods};weeks={k:[] for k in methods}
 for year in range(2023,2026):
    version='20261222-shift4' if s else '20261222-main'
    p.scale=read(R/f'artifacts/models/graphva3/{version}/{year}-{s}-Graph.json')['alpha']
    f=pd.read_parquet(out/f'{year}-{s}-test.parquet',columns=['trade_date','stock_code','ent','nd',model]).sort_values(['trade_date','stock_code'])
    cache={}
    for method in methods:
        c=original(year) if method=='B' else read(out/'schedule.json')[str(year)]
        setup(c)
        mode=c['mode']
        if mode not in cache:cache[mode]=contexts(p,f,mode)
        w,_,states[method],o=e.simulate(p,cache[mode],c['tc']/1e4,True,states.get(method),sl/1e4,impact)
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
 for version in ('main','shift4'):
    for k,h in read(R/f'artifacts/models/graphva3/20261222-{version}/manifest.json')['files'].items():verify(R/k,h)
 verify(out/'panel.joblib',read(out/'design.json')['panel'])
 with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(m,c) for c in cases for m in ('Graph',)]))


