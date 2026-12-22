from base import *
import numpy as np,pandas as pd,zipfile
old=D.parent/'lgbm-5d-20261212';lib=D.parent/'factor-library-20261212';bench=R/'data/benchmarks/csi500'
if __name__=='__main__':
 m=read(old/'manifest.json');pack=D.parent/'combined-data-20261205/combined.zip'
 verify(pack,m['inputs']['combined.zip'])
 with zipfile.ZipFile(pack) as z:
  for k,h in m['inputs'].items():
   if k.startswith('ref_data/'):assert hashlib.sha256(z.read(k)).hexdigest()==h
   elif k.endswith('.parquet'):verify(db/k,h)
 hashes={}
 for root,files in [(lib,read(lib/'manifest.json')['hashes']),(bench,{k:x['sha256'] for k,x in read(bench/'manifest.json')['files'].items()}),(old,{k:m['artifacts'][k] for k in ['keys.parquet','status.parquet','risk-input.parquet','H00905.csv','delist.csv']})]:
  for k,h in files.items():verify(root/k,h);hashes[str((root/k).relative_to(R))]=h
 Path('inputs.json').write_text(json.dumps(dict(version='ITA 2026-12-05',sources=m['inputs'],files=hashes),indent=2))

 w=D.parent/'lgbm-weekly-opt-20261213';verify(w/'labels.parquet',read(w/'manifest.json')['labels.parquet']);print('verified')
