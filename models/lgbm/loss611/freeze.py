from queue_runs import *
import platform,lightgbm
os.chdir(OUT)
files={}
for s in [0,4]:
    for y in years:
        for loss in tasks:
            key=f'{y}-{s}-{loss}'
            meta=ART/(key+'.json')
            if not meta.exists():continue
            item=read(meta)
            model=ART/(key+('.joblib' if loss=='ridge64' else '.txt'))
            pred=OUT/(key+'.npy')
            assert np.isfinite(np.load(pred)).all()
            files[key]=dict(year=y,shift=s,source='outputs/loss611',hashes={p.name:hashfile(p) for p in [meta,model,pred,OUT/f'{y}-{s}-keys.parquet']})
manifest=dict(model='loss611',version='20261214-gpu',python=platform.python_version(),lightgbm=lightgbm.__version__,gpu='NVIDIA GeForce RTX 5060 Laptop GPU',backend='OpenCL + CuPy 13.6 / CUDA 12.9',code={p.name:hashfile(p) for p in Path(__file__).parent.glob('*.py')},inputs=hashfile(OUT/'inputs.json'),expected=len(tasks)*6,completed=len(files),runs=files)
(ART/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('Frozen',len(files),'of',len(tasks)*6)

