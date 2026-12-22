import os,sys,json,hashlib,joblib
from pathlib import Path
R=Path(__file__).resolve().parents[2]
out=R/'outputs/graphv2'
src=R/'outputs/dual1218'
sys.path.extend([str(R/'outputs/leaf611'),str(R/'outputs/lgbm-unified-20261213/.deps')])
import engine as e
from engine import np,pd,read,verify,db
cfg=read(R/'outputs/lgbm-plan-20261213/recommended.json')
methods=['B']
cases=dict(main=(0,1,10,0),shift=(4,1,10,0),low=(0,.5,10,0),high=(0,3,10,0),cap10=(0,1,10,.001),cap50=(0,1,50,.001),cap100=(0,1,100,.001))
if __name__=='__main__':
 for version in ['main','shift4']:
    frozen=read(R/f'artifacts/models/graphva2/20261221-{version}/manifest.json')
    for k,h in frozen['files'].items():verify(R/k,h)
 m=read(src/'manifest.json')
 for k,h in {**m['inputs']['files'],**m['files']}.items(): verify(R/k,h)
 b=read(R/'outputs/csi500-check-20261213/audit.json')['files']
 for k,h in b.items():verify(R/'data/benchmarks/csi500'/k,h)
 cap=db/'market_cap.parquet'
 verify(cap,m['inputs']['sources'][cap.name])
 p=e.Panel()
 g=pd.read_parquet(cap,columns=['trade_date','stock_code','total_mv'],filters=[('trade_date','>=','20230101'),('trade_date','<=','20251231')])
 mv=g.pivot(index='trade_date',columns='stock_code',values='total_mv').reindex(index=p.dates,columns=p.stocks).values/10000
 p.bucket=np.where((mv>0)&np.isfinite(mv),np.searchsorted([50,100,200,300,500,1000],mv,side='right'),7).astype('int16')
 joblib.dump(p,out/'panel.joblib')
 design=dict(size=.02,industry=.014,fallback_industry_size=[[.024,.032],[.028,.044],[.03,.05]],position_adv=.03,min_annual_budget=104,projection_cost=[1,.30,-.10],inputs=m['inputs'],benchmark=b,simple=read(R/'outputs/combined-data-20261205/simple_limits.json')['sha256'],profiles=[cfg['profiles'][i] for i in cfg['schedule']['B']['main'].values()],methods=methods,cases=cases,capacity='max participation <=.05, unfilled <=.05, positive annual fund excess, no unknown filled ADV',source=e.hashfile(src/'manifest.json'),panel=e.hashfile(out/'panel.joblib'))
 (out/'design.json').write_text(json.dumps(design,indent=2))
 print('panel ready')


