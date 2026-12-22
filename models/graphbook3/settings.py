import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'graphbook2'))
from prepare import *
out=R/'outputs/graphv3'
methods=['B','V']
grid=[dict(limit=3,annual=104,cap=cap,gamma=.05,mode=mode,q=.025,buf=.30,bonus=10,tc=tc)
      for mode in ['m2','e30'] for cap in [.012,.02] for tc in [14,32]]
def original(year):return cfg['profiles'][cfg['schedule']['B']['main'][str(year)]]
def setup(c):
    e.LIMIT=c['limit'];e.ANNUAL=max(104,c['annual']);e.CAP=c['cap'];e.GAMMA=c['gamma']
    e.Q=c['q'];e.BUF=c['buf'];e.BON=c['bonus']/1e4
def contexts(p,f,mode):
    x=f.pivot(index='trade_date',columns='stock_code',values='Graph')
    a=x.rank(axis=1,pct=True)
    v={'raw':lambda:x,'m2':lambda:a.rolling(2,min_periods=1).mean(),'e30':lambda:a.ewm(alpha=.3,adjust=False,ignore_na=False).mean()}[mode]()
    f['score']=v.to_numpy()[v.index.get_indexer(f.trade_date),v.columns.get_indexer(f.stock_code)]
    return [(d,g.nd.iloc[0],p.period(d,g,g.nd.iloc[0])) for d,g in f.groupby('trade_date')]
def validate(year):
    p=joblib.load(out/'panel.joblib',mmap_mode='r')
    e.BUDGET=100e6
    p.scale=read(R/f'artifacts/models/graphva3/20261222-main/{year}-0-Graph.json')['alpha']
    f=pd.read_parquet(out/f'{year}-0-keys.parquet')
    f['Graph']=np.load(out/f'{year}-0-Graph.npy')
    f=f[f.split=='val'].sort_values(['trade_date','stock_code'])
    assert f.ex.max()<str(year)+'0101'
    cache={};rows=[]
    for i,c in enumerate(grid+[original(year)]):
        setup(c)
        mode=c['mode']
        if mode not in cache:cache[mode]=contexts(p,f,mode)
        w,*_=e.simulate(p,cache[mode],c['tc']/1e4,sl=.0001,impact=.001)
        act=w.net-.009/52-w['index']
        miss=w.unfilled.sum()/w.requested.sum()
        score=act.mean()*52-act.std()*52**.5*.5
        eligible=miss<=.05 and w.max_part.max()<=.05 and not w.unknown_adv.sum() and w.actual_share.min()>=.60
        rows.append(dict(year=year,id=i,score=score,eligible=eligible,miss=miss,part=w.max_part.max(),weeks=len(w),**c))
    return rows
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    for k,h in read(R/'artifacts/models/graphva3/20261222-main/manifest.json')['files'].items():verify(R/k,h)
    old=R/'outputs/graphv2'
    design=read(old/'design.json')
    verify(old/'panel.joblib',design['panel'])
    p=joblib.load(old/'panel.joblib')
    cap=db/'market_cap.parquet'
    verify(cap,design['inputs']['sources'][cap.name])
    g=pd.read_parquet(cap,columns=['trade_date','stock_code','total_mv'],filters=[('trade_date','>=','20220101'),('trade_date','<=','20251231')])
    mv=g.pivot(index='trade_date',columns='stock_code',values='total_mv').reindex(index=p.dates,columns=p.stocks).values/10000
    p.bucket=np.where((mv>0)&np.isfinite(mv),np.searchsorted([50,100,200,300,500,1000],mv,side='right'),7).astype('int16')
    joblib.dump(p,out/'panel.joblib')
    design.update(grid=grid,methods=methods,panel=e.hashfile(out/'panel.joblib'),rule='main val 100m annual active mean minus 0.5 TE among liquid candidates, same schedule on shift')
    (out/'design.json').write_text(json.dumps(design,indent=2))
    with ProcessPoolExecutor(3) as pool:df=pd.DataFrame(sum(pool.map(validate,range(2023,2026)),[]))
    df.to_csv(out/'validation.csv',index=False)
    best=df[df.eligible].sort_values('score').groupby('year').tail(1)
    assert len(best)==3
    (out/'schedule.json').write_text(json.dumps({str(r.year):(grid+[original(r.year)])[r.id] for r in best.itertuples()},indent=2))
