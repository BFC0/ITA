from report import *
import platform
code=Path(__file__).resolve().parent
extra=[U/k for k in ['base.py','cache.py','solver.py']]+[OUT.parent/'leaf611'/k for k in ['screen.py','verify.py','base.py','manifest.json']+[f'ic{i}.csv' for i in range(4)]]
extra+=[OUT.parent/k for k in ['combined-data-20261205/simple_limits.json','csi500-check-20261213/audit.json','lgbm-plan-20261213/recommended.json','factor-library-20261212/aliases.csv']]
def hashes(paths):return {p.relative_to(ROOT).as_posix():hashfile(p) for p in paths if p.is_file() and p.name!='manifest.json' or p in extra}
m=dict(id='eightgpu',version=ART.name,run='outputs/eightgpu',python=platform.python_version(),dependencies={k:version(k) for k in 'torch lightgbm numpy pandas polars scipy duckdb scikit-learn joblib plotly'.split()},config=cfg['schedule']['B'],profiles={str(y):cfg['profiles'][str(y)] for y in years},commission=[.001,.001],slippage_bp=[.5,1,3],annual_fund=.009,device='OpenCL + PyTorch CUDA',limits=read(OUT.parent/'combined-data-20261205/simple_limits.json')['sha256'],labels=read(OUT.parent/'leaf611/manifest.json')['labels'],code=hashes([*code.glob('*.py'),code/'README.md',*extra]),weights=hashes(ART.iterdir()),outputs=hashes(OUT.rglob('*')))
assert len(m['weights'])==108
for p in [ART,OUT]:(p/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf8')
for section in ['weights','outputs','code']:
    for k,h in read(ART/'manifest.json')[section].items():verify(ROOT/k,h)
print('verified',len(m['outputs']))

