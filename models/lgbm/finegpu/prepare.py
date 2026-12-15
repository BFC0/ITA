from pathlib import Path
import json,hashlib,shutil,subprocess,sys
from grid import extra
root=Path(__file__).resolve().parents[3]
out=root/'outputs/finegpu'
art=root/'artifacts/models/finegpu/20261214-gpu'
subprocess.run([sys.executable,'-B','../leaf611/verify.py'],cwd=out,check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources={}
for src in ['pctmix','eightgpu']:
    old=out.parent/src
    m=json.loads((old/'manifest.json').read_text())
    assert sha(old/'inputs.json')==sha(out/'inputs.json')
    for k,h in {**m['weights'],**m['outputs'],**m['code']}.items():
        p=root/k
        if (k in m['weights'] or p.parent==old and p.suffix=='.npy') and (src=='pctmix' or p.stem.split('-')[-1] in extra) or p.parent==old and k.endswith('-keys.parquet'):
            assert sha(p)==h
            dest=(art if k in m['weights'] else out)/p.name
            if dest.exists():assert sha(dest)==h
            else:shutil.copy2(p,dest)
        if k in m['code']:assert sha(p)==h
    sources[src]=sha(old/'manifest.json')
(out/'source.json').write_text(json.dumps(sources))
print('verified')
