from pathlib import Path
import json,sys,hashlib
import pandas as pd,numpy as np,lightgbm as lg
root=Path(__file__).resolve().parents[2]
out=root/'outputs/graphv3'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
s=int(sys.argv[1])
version='20261222-shift4' if s else '20261222-main'
art=root/'artifacts/models/graphva3'/version
log=out/('shift.log' if s else 'main.log')
assert log.read_text().count('Using GPU Device:')>=3 or 'CPU' in log.read_text()
files=[log,out/'inputs.json',out/'network.csv',*Path(__file__).parent.glob('*.py'),*list((out.parent/'leaf611').glob('*.py')),root/'shared/main_factors.py']
rows=[]
for y in range(2023,2026):
    tag=f'{y}-{s}'
    key=tag+'-Graph'
    j=read(art/(key+'.json'))
    m=lg.Booster(model_file=str(art/(key+'.txt')))
    assert m.num_trees()==j['trials'][0]['trees'] and m.feature_name()==j['features']
    f=pd.read_parquet(out/(tag+'-keys.parquet'))
    f['Graph']=np.load(out/(key+'.npy'))
    f=f[f.split=='test'].reset_index(drop=True)
    old=out.parent/'dual1218'/(tag+'-test.parquet')
    assert sha(old)==read(old.parent/'manifest.json')['files'][old.relative_to(root).as_posix()]
    b=pd.read_parquet(old).reset_index(drop=True)
    assert f[b.columns.intersection(f.columns)].equals(b[b.columns.intersection(f.columns)])
    for k in ['VA','Ridge','L2']:f[k]=b[k]
    f['Graph_pct']=f.groupby('trade_date').Graph.rank(pct=True)
    f.to_parquet(out/(tag+'-test.parquet'),index=False)
    for d,g in f.groupby('trade_date'):
        z=g.dropna(subset=['label'])
        rows.append(dict(year=y,date=d,n=len(g),valid=len(z),**{k:z[k].corr(z.label,method='spearman') if len(z)>1 else np.nan for k in ['Graph','VA','Ridge','L2']}))
    files.extend([old,*out.glob(tag+'-*'),*art.glob(key+'.*')])
w=pd.DataFrame(rows)
w.to_csv(out/f'ic{s}.csv',index=False)
print(w.groupby('year').mean(numeric_only=True),w.mean(numeric_only=True))
import importlib.metadata as md
manifest=dict(model='graphva3',version=version,run='graphv3',python=sys.version,dependencies={k:md.version(k) for k in ['torch','lightgbm','numpy','pandas','scipy','polars','duckdb','pyarrow','joblib']},preprocessing='ordered features per annual json, nonfinite to NaN, native missing',files={p.relative_to(root).as_posix():sha(p) for p in files})
(art/'manifest.json').write_text(json.dumps(manifest,indent=2))

