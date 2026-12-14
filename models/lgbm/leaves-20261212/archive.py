from evaluate import *
import shutil,platform
version='20261212-leaves'
out=R/'artifacts/models/lgbm'/version
code=R/'models/lgbm/leaves-20261212'
for path in [out,code]:path.mkdir(exist_ok=True,parents=True)
M=read(Path('inputs.json'))
M.update(run='outputs/lgbm-leaves-20261212',model_id='lgbm-5d-industry',version=version,source='outputs/lgbm-5d-20261212',commission=[.001,.001],slip_bp=[.5,1,2],fund_rates=[.008,.001,0],runtime=dict(python=platform.python_version(),lightgbm=lgb.__version__,numpy=np.__version__,pandas=pd.__version__,polars=pl.__version__),source_folds=M.pop('folds'))
M.pop('models');M['source_artifacts']=M.pop('artifacts')
M['folds']=pd.read_csv('windows.csv').to_dict('records')
M['selection']=pd.read_csv('validation.csv').sort_values(['mse','leaves']).drop_duplicates(['year','skip']).to_dict('records')
M['costs']=pd.read_csv('execution.csv').query("period=='all'")[['model','buy','sell','fee','slippage','impact']].to_dict('records')
X=np.load(D/'features.npy',mmap_mode='r')
verify(D/'features.npy',M['matrix'])
k=pl.read_parquet(D/'keys.parquet').with_row_index('idx')
imp=[]
for y in years:
 feat=pd.read_csv(D/f'features-{y}.csv')
 feat.to_csv(out/f'features-{y}.csv',index=False)
 for dep in leaves:
    file=f'{y}-{dep}.txt'
    model=lgb.Booster(model_file=file)
    assert model.num_trees()==1500 and model.params['max_depth']==6 and model.params['num_leaves']==dep
    assert model.feature_name()==list(feat[feat.included].feature)
    p=pl.read_parquet(f'{y}-{dep}.parquet').sample(512,seed=42).join(k.select('trade_date','stock_code','idx'),on=['trade_date','stock_code'])
    z=X[np.ix_(p['idx'].to_numpy(),np.flatnonzero(feat.included))]
    for n in [1500]:
        assert np.allclose(model.predict(z,num_iteration=n),p[str(n)].to_numpy(),atol=1e-11,rtol=1e-10)
        imp.extend((y,dep,n,name,gain) for name,gain in zip(model.feature_name(),model.feature_importance('gain',iteration=n)))
    shutil.copy2(file,out/file)
    for s in M['selection']:
        if s['year']==y and s['leaves']==dep:model.save_model(str(out/('shift' if s['skip'] else 'chosen'))+f'-{y}.txt',num_iteration=s['trees'])
pd.DataFrame(imp,columns=['year','leaves','trees','feature','gain']).to_csv('importance.csv',index=False)
for p in Path('.').glob('*.py'):
 if p.name not in ['extend.py','audit.py']:shutil.copy2(p,code/p.name)
shutil.copy2('plan.md',code/'plan.md')
(code/'README.md').write_text("""# lgbm-5d-industry / 20261212-leaves
[本地报告](../../../outputs/lgbm-leaves-20261212/report.html) · [冻结版本](../../../artifacts/models/lgbm/20261212-leaves/manifest.json)
仅限授权本地研究。依赖相邻 outputs/lgbm-5d-20261212 快照，Python、LightGBM、Polars、NumPy、Pandas 版本见清单，另需 scipy、duckdb、pyarrow、matplotlib。将此目录脚本和 plan.md 复制到新的 outputs 子目录，在其中依次运行 python -B check.py、reuse.py、grid.py、evaluate.py、signal_stats.py、metrics.py、report.py（每个脚本独立运行）。归档脚本 archive.py 绑定当前版本，新版本须改路径。固定深度 6，1500 树。15 叶复用相邻 lgbm-grid-20261212 的 1500 树前缀，7 和 31 叶重训。原生缺值，验证 MSE 最小。仅复现 166 项低频版本，成交限制和估计偏差详见报告。
推理时按年度 chosen-YYYY.txt 读取权重，X 为同口径已对齐的候选因子 DataFrame，非有限值转 NaN。
```python
import lightgbm as lgb
import numpy as np
m=lgb.Booster(model_file='chosen-2025.txt')
score=m.predict(X[m.feature_name()].replace([np.inf,-np.inf],np.nan).astype('float32'))
```
""",encoding='utf8')
M['experiment']=dict(learning_rate=.035,min_data_in_leaf=1500,max_bin=63,seed=42,objective='regression',max_depth=6,trees=1500,num_leaves=leaves,baseline='outputs/lgbm-grid-20261212',validation_shift_weeks=4,fee_free_IR_only=True,label='next open to five sessions later, absolute')
M['artifacts']={str(p.resolve().relative_to(R).as_posix()):hashfile(p) for root in [code,out,Path('.')] for p in root.rglob('*') if p.is_file() and p.name!='manifest.json' and p.suffix not in ['.log','.pyc']}
for p in [out,Path('.')]: (p/'manifest.json').write_text(json.dumps(M,indent=2,ensure_ascii=False),encoding='utf8')
assert len(pd.read_csv('metrics.csv'))==20*4*6
print('verified 9 checkpoints x 512 rows and 480 metric rows')

