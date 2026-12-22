import numpy as np, torch as t
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
base=dict(M=8,K=16,market=8,industry=4,correlated=4,weeks=52,shrink=1/3,alpha=1,beta=.5,tau=.5,eps=1e-12,seed=42)

def factors(h):
    mask=np.isfinite(h)
    x=np.where(mask,h,0.)
    n=mask.sum(1,keepdims=True)
    x=(x-x.sum(1,keepdims=True)/n.clip(1))*mask
    length=np.linalg.norm(x,axis=1,keepdims=True)
    return np.where((n>=2)&(length>1e-10),x/length.clip(1e-10),0.)

def neighbors(x,sector,seed,device):
    rng=np.random.default_rng(seed)
    n=len(x)
    u=t.tensor(x,dtype=t.float32,device=device)
    r=u@u.T
    r.fill_diagonal_(-2)
    val,idx=r.topk(32)
    corr=np.where(val.cpu().numpy()>0,idx.cpu().numpy(),-1)
    # Shuffle the 32 strongest positive links into eight disjoint sets.
    corr=rng.permuted(corr,axis=1).reshape(n,8,4)
    peers=np.full((n,8,4),-1)
    for k in np.unique(sector):
        ids=np.flatnonzero(sector==k)
        if k<0 or len(ids)<2:continue
        for j in range(8):
            a=rng.permutation(ids)
            for z in range(min(4,len(a)-1)):peers[a,j,z]=np.roll(a,z+1)
    # Random cycles guarantee strong connectivity. Preserve cycle on collisions.
    market=np.empty((n,8,20),dtype=np.int32)
    for j in range(8):
        a=rng.permutation(n)
        market[a,j]=a[(np.arange(n)[:,None]+np.arange(1,21))%n]
    cand=np.concatenate([market[:,:,:1],corr,peers,market[:,:,1:]],2).astype('int32')
    # Keep first occurrence in priority order.
    order=cand.argsort(axis=2,kind='stable')
    sorted_ids=np.take_along_axis(cand,order,2)
    keep=(sorted_ids>=0)&(np.diff(sorted_ids,axis=2,prepend=-2)!=0)
    ok=np.empty_like(keep)
    np.put_along_axis(ok,order,keep,axis=2)
    idx=cand[ok&(ok.cumsum(2)<=16)].reshape(n,8,16)
    assert (idx!=np.arange(n)[:,None,None]).all() and (np.diff(np.sort(idx),axis=2)>0).all()
    assert (np.diff(np.sort(idx,axis=2),axis=1)!=0).any(2).all()
    return idx,int((~ok[:,:,1:5]).sum()),int((~ok[:,:,5:9]).sum())

def risk(x,v,idx):
    a=x*v[:,None]
    diff=a[:,None,:]-a[idx].mean(2)
    diag=v*v*(1-(2/3)*(x*x).sum(1))
    return (2/3)*(diff*diff).sum(2)+diag[:,None]+diag[idx].sum(2)/256

def build(f,sector,device):
    import pandas as pd
    hist=f.pivot(index='ex',columns='stock_code',values='ret').sort_index()
    rows=[]
    for date,g in f.groupby('trade_date'):
        path=Path('cache')/(date+'.npz')
        if path.exists():continue
        h=hist.loc[hist.index<date].tail(52)
        x=factors(h.reindex(columns=g.stock_code).values.T)
        idx,c,i=neighbors(x,sector[g.index],42+int(date),device)
        np.savez(path,x=x.astype('f'),idx=idx.astype('int16'),ids=g.index.values)
        rows.append([date,len(g),len(h),h.index.max() if len(h) else '',(np.linalg.norm(x,axis=1)==0).sum(),c,i])
        if len(rows)%50==0:print(date,len(rows))
    if rows:pd.DataFrame(rows,columns='date n weeks last_exit diagonal corr_replaced sector_replaced'.split()).to_csv('network.csv',index=False,mode='a',header=not Path('network.csv').exists())

def objective(y,d,vol,ids,device,tag):
    vol=np.where((vol>0)&np.isfinite(vol),vol,np.nan)
    med=np.nanmedian(vol)
    v=np.nan_to_num(vol/med,nan=1.).astype('f')
    edges=np.r_[0,np.flatnonzero(np.diff(d))+1,len(d)]
    links=np.empty((len(y),8,16),'int32')
    w=np.empty((len(y),8),'f')
    for a,b in zip(edges,edges[1:]):
        with np.load(f'../graph1221/cache/{d[a]}.npz') as z:
            assert np.array_equal(z['ids'],ids[a:b])
            idx=z['idx'].astype('int32')
            links[a:b]=idx+a
            w[a:b]=(y[a:b,None]-y[a:b][idx].mean(2))/(risk(z['x'],v[a:b],idx)+1e-12)**(base["beta"]/2)
    ix=t.as_tensor(links,device=device)
    weights=t.as_tensor(w,device=device)
    unit=np.ones(len(y),'f')
    rms=None
    def grad(p,ds):
        nonlocal rms
        s=t.as_tensor(p,dtype=t.float32,device=device)
        delta=s[:,None]-s[ix].mean(2)
        q=-weights*t.sigmoid(-weights.sign()*delta/base["tau"])/base["tau"]
        g=q.sum(1)
        g.index_add_(0,ix.flatten(),(-q[:,:,None]/16).expand_as(ix).reshape(-1))
        if rms is None:
            rms=g.square().mean().sqrt().item()
            assert np.isfinite(rms) and rms>0
            Path(tag+'-risk.txt').write_text(f'RV20_median={med} missing={np.isnan(vol).sum()} initial_rms={rms} comparisons={w.size}')
        return (g/rms).cpu().numpy(),unit
    return grad

