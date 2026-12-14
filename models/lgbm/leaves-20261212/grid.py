import sys,time,gc
sys.path.insert(0,'../lgbm-5d-20261212')
from base import *
import lightgbm as lgb,numpy as np,pandas as pd
M=read(Path('inputs.json'))
old=R/'outputs/lgbm-grid-20261212'
om=read(old/'manifest.json')
assert M['matrix']==om['matrix']
X=np.load(D/'features.npy',mmap_mode='r')
k=pl.read_parquet(D/'keys.parquet')
s=pl.read_parquet(D/'status.parquet')
assert s.select('trade_date','stock_code').equals(k.select('trade_date','stock_code'))
f=k.to_pandas()
y=f.ret.to_numpy()
ok=~s['flagged'].to_numpy()
params=dict(objective='regression',metric='None',learning_rate=.035,num_leaves=15,min_data_in_leaf=1500,max_bin=63,num_threads=6,verbosity=-1,deterministic=True,force_col_wise=True,seed=42)
for row in M['folds']:
 yr=row['year'];cut=row['validation']
 if len(sys.argv)>1 and yr!=int(sys.argv[1]):continue
 for ext in ['txt','parquet']:
    path=old/f'{yr}-6.{ext}'
    verify(path,om['artifacts'][path.relative_to(R).as_posix()])
 lgb.Booster(model_file=str(old/f'{yr}-6.txt')).save_model(f'{yr}-15.txt',num_iteration=1500)
 pd.read_parquet(old/f'{yr}-6.parquet').drop(columns=['500','1000','2000']).to_parquet(f'{yr}-15.parquet',index=False)
 tr=ok&(f.trade_date>=row['first'])&(f.trade_date<cut)&(f.ex<cut)&np.isfinite(y)
 va=ok&(f.trade_date>=cut)&(f.trade_date<str(yr))&(f.ex<str(yr))
 te=ok&f.trade_date.str.startswith(str(yr))
 assert (tr.sum(),(va&np.isfinite(y)).sum(),te.sum())==(row['train'],row['val'],row['test'])
 feats=pd.read_csv(D/f'features-{yr}.csv')
 cols=np.flatnonzero(feats.included)
 def take(mask):return np.ascontiguousarray(X[np.ix_(np.flatnonzero(mask),cols)])
 print(time.ctime(),yr)
 ds=lgb.Dataset(take(tr),label=y[tr],feature_name=list(feats.feature[feats.included]),params=params).construct()
 pred=f.loc[va|te].copy();pred['validation']=va[va|te]
 Z=take(va|te)
 for leaves in [7,31]:
    path=Path(f'{yr}-{leaves}.parquet')
    if path.exists():continue
    model=lgb.Booster(dict(params,max_depth=6,num_leaves=leaves),train_set=ds)
    score=np.zeros(len(pred))
    for i in range(1,1501):
        model.update()
        if i%100==0:print(time.ctime(),yr,leaves,i)
        if i%1500==0:
            score+=model.predict(Z,start_iteration=0,num_iteration=1500,num_threads=6)
            pred[str(i)]=score.copy()
    model.save_model(f'{yr}-{leaves}.txt')
    assert np.allclose(score[:100],model.predict(Z[:100]))
    pred.to_parquet(path,index=False)
    del model
 del ds,Z;gc.collect()
