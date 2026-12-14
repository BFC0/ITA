import sys,zipfile
sys.path.insert(0,'../lgbm-5d-20261212')
from base import *
M=read(D/'manifest.json')
pack=R/'outputs/combined-data-20261205/combined.zip'
with zipfile.ZipFile(pack) as z:
 for n,h in M['inputs'].items():
    if n.startswith('ref'):assert hashlib.sha256(z.read(n)).hexdigest()==h
    else:verify(pack if n=='combined.zip' else db/n,h)
    print(n)
for n,h in M['artifacts'].items():
 if n.endswith(('.csv','.parquet','.py','.json')):verify(D/n,h)
for n,h in M['sftp'].items():verify(R/f'outputs/sftp-download-20261208/parquet/{n}.parquet',h)
root=R/'data/benchmarks/csi500'
for n,x in read(root/'manifest.json')['files'].items():verify(root/n,x['sha256'])
verify(R/'outputs/sw-l1-20261212/daily.parquet',M['industry_hash'])
verify(D/'a191.parquet',read(D/'a191-acceptance.json')['sha256'])
M['matrix']=hashfile(D/'features.npy')
Path('inputs.json').write_text(json.dumps(M,indent=2))
print('OK')
