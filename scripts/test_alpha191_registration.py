"""Check the actual panel loader without importing model training dependencies."""
import ast,json,tempfile
from pathlib import Path
import polars as pl
ROOT=Path(__file__).resolve().parents[1]
KEY=['trade_date','stock_code']
source=ROOT/'models/lgbm/train.py'
node=next(n for n in ast.parse(source.read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='panel')
ns=dict(ROOT=ROOT,KEY=KEY,pl=pl,json=json)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
registry=json.loads((ROOT/'docs/factors/alpha191-daily.json').read_text(encoding='utf8'))
assert [e['id'] for e in registry['entries']]==list(range(1,192))
assert {e['id'] for e in registry['entries'] if e['status']=='disabled'}=={30,75,149,181,182}
assert all(e['formula_source'] and 11<=e['source_page']<=17 for e in registry['entries'])
a191=[e['feature'] for e in registry['entries'] if e['status']=='enabled']
sftp=json.loads((ROOT/'docs/factors/sftp-low-frequency.json').read_text(encoding='utf8'))
snames=[e['feature'] for e in sftp['entries'] if e['status']=='enabled']
with tempfile.TemporaryDirectory(prefix='test-a191-') as d:
 run=Path(d);(run/'factors').mkdir()
 def frame(cols):return pl.DataFrame({'trade_date':['20260925'],'stock_code':['000001.SZ'],**{c:[1.] for c in cols}})
 frame(['target']).write_parquet(run/'samples.parquet')
 frame(['vrb_v1']).write_parquet(run/'vrb.parquet')
 frame([f'a101_{i:03d}' for i in range(82)]).write_parquet(run/'a101.parquet')
 disabled=[e["feature"] for e in sftp["entries"] if e["status"]=="disabled"]
 assert len(disabled)==9 and len(snames)==161
 frame(snames+disabled).write_parquet(run/'factors/sftp.parquet')
 good=frame(a191+['a191_030'])
 good.write_parquet(run/'a191.parquet')
 data,names=ns['panel'](run)
 assert set(disabled).isdisjoint(data.columns) and set(disabled).isdisjoint(names)
 assert len(names)==430 and 'a191_030' not in names and 'a191_030' not in data.columns
 for invalid in [good.drop(a191[0]),pl.concat([good,good])]:
  invalid.write_parquet(run/'a191.parquet')
  try:ns['panel'](run)
  except (pl.exceptions.ColumnNotFoundError,pl.exceptions.ComputeError):pass
  else:raise AssertionError('invalid values accepted')
 (run/'a191.parquet').unlink()
 try:ns['panel'](run)
 except FileNotFoundError:pass
 else:raise AssertionError('missing values silently omitted')
print('PASS: registry, 430 candidates, disabled exclusion, missing column/file and duplicate-key rejection')
