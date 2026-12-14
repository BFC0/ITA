from pathlib import Path
import json,hashlib,shutil,subprocess,sys
root=Path(__file__).resolve().parents[2]
out=root/'outputs/pctmix'
old=out.parent/'eightgpu'
art=root/'artifacts/models/pctmix/20261214-gpu'
subprocess.run([sys.executable,'-B','../leaf611/verify.py'],cwd=out,check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((old/'manifest.json').read_text())
assert sha(old/'inputs.json')==sha(out/'inputs.json')
for k,h in {**m['weights'],**m['outputs'],**m['code']}.items():
    p=root/k
    if (k in m['weights'] or p.parent==old and p.suffix=='.npy') and p.stem.split('-')[-1] in ['P1','B0','P12','ridge64'] or p.parent==old and k.endswith('-keys.parquet'):
        assert sha(p)==h
        shutil.copy2(p,art if k in m['weights'] else out)
    if k in m['code'] or p.name=='initial_engine.py':assert sha(p)==h
(out/'source.json').write_text(json.dumps(dict(source='eightgpu',manifest=sha(old/'manifest.json'))))
print('verified')
