from pathlib import Path
import json,sys,joblib
import polars as pl
import numpy as np
import lightgbm as lg
def predict(key,source,out):
    root=Path(__file__).resolve().parents[2]/'artifacts/models/eightgpu/20261214-gpu'
    meta=json.loads((root/(key+'.json')).read_text())
    f=pl.read_parquet(source)
    X=f.select(meta['features']).to_numpy().astype('f')
    X[~np.isfinite(X)]=np.nan
    if key.endswith('ridge64'):
        mu,sd,m=joblib.load(root/(key+'.joblib'))
        score=m.predict(np.nan_to_num((X-mu)/sd).clip(-5,5))
    else:score=lg.Booster(model_file=str(root/(key+'.txt'))).predict(X)
    f.select('trade_date','stock_code').with_columns(pl.Series('score',score),pl.Series('pred',meta['slope']*score+meta['intercept'])).write_parquet(out)
if __name__=='__main__':predict(*sys.argv[1:])


