from run import *
from grid import weights
import shutil
def choose():
    rows=[]
    for s in [0,4]:
        for y in years:
            tag=f'{y}-{s}-'
            candidates=[k for k in losses if k not in ['B0','P1']]
            ms={k:read(ART/(tag+k+'.json')) for k in candidates}
            assert len(ms)==9
            assert all(m['boundaries']['val'][2]<y*10000 for m in ms.values())
            winner=max(candidates,key=lambda k:ms[k]['ic'])
            rows.append(dict(shift=s,year=y,chosen=winner,lambda_l2=weights[winner],validation_rank_ic=ms[winner]['ic']))
            for folder,ext in [(OUT,'.npy'),(ART,'.txt')]:
                shutil.copyfile(folder/(tag+winner+ext),folder/(tag+'VAL'+ext))
            (ART/(tag+'VAL.json')).write_text(json.dumps(dict(ms[winner],source_model=tag+winner),indent=2))
        for sl in ([1,.5,3] if not s else [1]):compare('VAL',s,sl=sl)
        if not s:
            for size in [10,50,100]:compare('VAL',s,size=size,impact=.001)
    pd.DataFrame(rows).to_csv(OUT/'chosen.csv',index=False)
if __name__=='__main__':choose()
