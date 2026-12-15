import portfolio as port,report as rep
from portfolio import *
import shutil
base=OUT;old=ART
dest=base.parent/'l1l2-611'
art=old.parent/'20261214-l1l2'
os.chdir(dest)
port.EXEC_OUT=dest/'directional5'
controls=['L02','L01','B0']
grid=['mix01','mix03','mix1','mix3','mix10']
def run(loss,s):
    print('evaluate',loss,s,flush=True)
    a=rep.predictions(loss,s)
    a.to_csv(dest/f'ic-{loss}-{s}.csv',index=False)
    for stage in ['continuous','reset']:
        compare(loss,s,stage)
    if loss in controls+['mix1','chosen']:
        for sl in [.5,2,3,5]:compare(loss,s,sl=sl)
        for size in [5,10,30,50,100,200,500]:compare(loss,s,size=size,impact=.001)
if __name__=='__main__':
    if not (port.EXEC_OUT/'panel.joblib').exists():port.build()
    assert port.panel().simple_limits
    manifest=read(old/'manifest.json')['runs']
    if sys.argv[1]=='base':
        for loss in controls:
            for s in [0,4]:
                for y in years:
                    tag=f'{y}-{s}'
                    k=tag+'-'+loss
                    for p in [old/(k+'.json'),base/(k+'.npy'),base/(tag+'-keys.parquet')]:verify(p,manifest[k]['hashes'][p.name])
                # Recompute evaluation from the verified raw scores.
                for y in years:
                    tag=f'{y}-{s}'
                    for p in [base/f'{tag}-{loss}.npy',base/f'{tag}-keys.parquet']:
                        if not (dest/'control'/p.name).exists():
                            (dest/'control').mkdir(exist_ok=True)
                            shutil.copyfile(p,dest/'control'/p.name)
                rep.OUT=dest/'control'
                run(loss,s)
    else:
        port.OUT=rep.OUT=dest
        port.ART=rep.ART=art
        for s in [0,4]:
            for y in years:
                tag=f'{y}-{s}'
                assert pd.read_parquet(dest/f'{tag}-keys.parquet').equals(pd.read_parquet(base/f'{tag}-keys.parquet'))
                def info(k):return read(art/f'{tag}-{k}.json')
                for k in grid:
                    assert info(k)['features']==read(old/f'{tag}-L01.json')['features']
                best=max(grid,key=lambda k:info(k)['ic'])
                for suffix,path in [('.txt',art),('.json',art),('.npy',dest)]:
                    shutil.copyfile(path/f'{tag}-{best}{suffix}',path/f'{tag}-chosen{suffix}')
                print('selected',tag,best)
            for k in ['mix1','chosen','mix01','mix03','mix3','mix10']:run(k,s)


