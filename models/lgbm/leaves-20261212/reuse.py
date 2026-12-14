from evaluate import *
import shutil
old=R/'outputs/lgbm-grid-20261212'
m=read(old/'manifest.json')
assert read(Path('inputs.json'))['matrix']==m['matrix']
for n in ['windows.csv','features.csv','linear.csv','proxy.csv','coverage.csv','style.parquet','weekly/d6t1500.csv']:
    verify(old/n,m['artifacts'][(old/n).relative_to(R).as_posix()])
    if '/' not in n:shutil.copy2(old/n,n)
idx=pd.read_csv(D/'H00905.csv',dtype={'tradeDate':str})
assert idx.indexCode.eq('H00905').all() and idx.tradeDate.is_unique and idx.close.gt(0).all()
assert set(orig.signal)|set(orig.end) <=set(idx.tradeDate)
print(pd.read_csv('features.csv').groupby(['year','status']).size())
