from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/finegpu'
ART=ROOT/'artifacts/models/finegpu/20261214-gpu'
U=OUT.parent/'lgbm-unified-20261213'
sys.path.extend([str(U),str(U/'.deps')])
import study as st
from study import *
from functools import lru_cache
import json,time
cfg=read(OUT.parent/'lgbm-plan-20261213/recommended.json')
EXEC_OUT=OUT if os.environ.get('ITA_LEGACY_GAP')=='1' else OUT/'simple_limits'
years=(2023,2024,2025)
def build():
    bench=ROOT/'data/benchmarks/csi500'
    for k,h in read(OUT.parent/'csi500-check-20261213/audit.json')['files'].items():verify(bench/k,h)
    if EXEC_OUT==OUT:
        raise ValueError('Legacy replay uses the archived panel only')
    EXEC_OUT.mkdir(exist_ok=True)
    panel=e.Panel()
    joblib.dump(panel,EXEC_OUT/'panel.joblib')
    print(panel.dates[[0,-1]],len(panel.stocks),len(panel.b))
@lru_cache(1)
def panel():return joblib.load(EXEC_OUT/'panel.joblib',mmap_mode='r')
@lru_cache(3)
def prepare_data(loss,s,y,stage,all_modes=False):
    name=f'{y}-{s}'
    g=pd.read_parquet(OUT/(name+'-keys.parquet'))
    g['score']=np.load(OUT/f'{name}-{loss}.npy')
    g=g[g.split==('val' if stage=='val' else 'test')].copy()
    if stage=='reset':g=g[g.ex.astype(int)<(y+1)*10000]
    p=panel()
    g=g[g.trade_date>=p.dates[0]]
    scale=read(ART/f'{name}-{loss}.json')['alpha']
    p.scale=scale
    ctx=[]
    for d,a in g.groupby('trade_date'):
        nd=a.nd.iloc[0]
        i,j,sec,budget,ref,_,v,*_=p.period(d,a,nd)
        ctx.append((d,nd,i,j,sec,budget,ref,v))
    import cache
    before=cache.modes
    if not all_modes:cache.modes=['raw','m2','e30']
    try:return ctx,ranks(p,g),scale
    finally:cache.modes=before
def pick(y,method):
    c=C(**cfg['profiles'][cfg['schedule']['B']['main'][str(y)]])
    if method in ('raw','formula','m2all'):c=c._replace(buf=0,bonus=0,q=0,hard=False)
    if method in ('off','raw'):c=c._replace(mode='raw')
    if method=='m2all':c=c._replace(mode='m2')
    return c
def compare(loss,s,stage='continuous',sl=1,size=10,impact=0,tuned=False):
    folder=EXEC_OUT/'books';folder.mkdir(exist_ok=True)
    tag=f'{loss}-{s}-{stage}-{sl}-{size}-{impact}'+('-tuned' if tuned else '')
    path=folder/(tag+'.csv')
    if path.exists():return
    detail=True
    states={};rows=[];stats=[]
    for y in years:
        data=prepare_data(loss,s,y,stage,tuned)
        st.load=lambda name:panel() if name.endswith('panel') else data
        for method in (['B','raw'] if tuned else ['B','off','raw','formula','m2all']):
            if tuned:
                choice=EXEC_OUT/'search'/loss/method/f'choice{y}.json'
                if not choice.exists() or not read(choice).get('params'):continue
                c=C(**read(choice)['params'])
            else:c=pick(y,method)
            state=states.get(method) if stage=='continuous' else None
            f,x,states[method],o=simulate(c,s,y,stage,detail,state,sl,size,impact)
            if detail:
                orders=pd.concat(o)
                assert np.allclose(orders.groupby('signal').commission.sum(),f.fee)
                assert (orders.loc[orders.rank_pct<=.1,'target']<1e-8).all()
                assert (orders.loc[orders.filled.abs()>0,'raw_open']>0).all()
                orders.to_parquet(folder/f'{tag}-{method}-{y}.parquet',index=False)
                pd.DataFrame(x,columns=['signal','industry','benchmark','target','actual']).to_csv(folder/f'{tag}-{method}-{y}.csv',index=False)
            rows.append(f.assign(year=y,method=method,config=key(c)))
    if not rows:return
    frame=pd.concat(rows,ignore_index=True)
    for method,a in frame.groupby('method'):
        if stage=='continuous' and len(a.year.unique())==3:
            assert np.array_equal(a.end.values[:-1],a.signal.values[1:])
            assert np.allclose(a.start.values[1:],(a.start*(1+a.net)).values[:-1])
        for k in ('fund','index','net','gross'):frame.loc[a.index,k+'_nav']=(1+a[k]).cumprod()
        for y,f in [(0,a),*a.groupby('year')]:
            if not y and len(a.year.unique())<3:continue
            stats.append(dict(loss=loss,shift=s,stage=stage,method=method,sl=sl,size=size,impact_coeff=impact,tuned=tuned,year=y,**metric(f)))
    frame['relative']=frame.fund_nav/frame.index_nav
    frame['drawdown']=frame.fund_nav/frame.groupby('method').fund_nav.cummax().clip(lower=1)-1
    frame.to_parquet(folder/(tag+'.parquet'),index=False)
    pd.DataFrame(stats).to_csv(path,index=False)
    print(tag,[(r['method'],round(r['annual_excess'],4)) for r in stats if not r['year']],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:
        for loss in sys.argv[1:]:
            for s in (0,4):
                if all((ART/f'{y}-{s}-{loss}.json').exists() for y in years):
                    for stage in ('continuous','reset'):compare(loss,s,stage)




