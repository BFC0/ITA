import numpy as np
import torch as t

def options(loss):
    return [.1,.3,1.,3.,10.] if loss.startswith('C') else [.3 if loss=='mix03' else 1.]

def objective(loss,h,y,dates,vol):
    def gpu(x,dtype=t.float32):
        return t.as_tensor(x,dtype=dtype,device='cuda')
    Y=gpu(y)
    edges=np.r_[0,np.flatnonzero(np.diff(dates))+1,len(y)]
    lengths=gpu(np.diff(edges),t.long)
    group=gpu(np.repeat(np.arange(len(edges)-1),np.diff(edges)),t.long)
    def avg(x):
        return t.segment_reduce(x,'mean',lengths=lengths,unsafe=True)[group]
    def standard(x,eps):
        c=x-avg(x)
        sd=(avg(c*c)+eps).sqrt()
        return c/sd,sd
    target=standard(Y,1e-8)[0]
    if loss in ('E04','C04','C05'):
        rng=np.random.default_rng(42)
        pairs=[]
        for i,j in zip(edges,edges[1:]):
            a,b=rng.integers(i,j,size=(2,min(65536,(j-i)*(j-i-1)//2)),dtype='i')
            ok=y[a]!=y[b]
            high=y[a]>y[b]
            pairs.append(np.array([np.where(high,a,b)[ok],np.where(high,b,a)[ok]]))
        a,b=gpu(np.concatenate(pairs,axis=1),t.int32)
        weight=1.
        if loss=='E04':
            v=np.where(np.isfinite(vol)&(vol>0),vol,np.nan)
            V=gpu(np.nan_to_num(v/np.nanmedian(v),nan=1.).clip(.1,10))
            weight=(Y[a]-Y[b])/(V[a]**2+V[b]**2).sqrt()
            weight/=weight.mean()
    scales={}
    def norm(k,x):
        if k=='ic' or k not in scales:
            scales[k]=x.square().mean().sqrt().clamp_min(1e-7)
        return x/scales[k]
    def fn(pred,data):
        p=gpu(pred)
        if loss=='mix03':
            r=p-Y
            g=(r.sign()+2*h*r)/(1+2*h)
        else:
            if loss in ('L07','C05'):
                z,s=standard(p,1e-4)
                g=norm('ic',(z*avg(z*target)-target)/s)
            if loss=='C04':
                g=norm('huber',(p-Y).clamp(-1,1))
            if loss!='L07':
                delta=-weight*t.sigmoid(p[b]-p[a])
                pair=norm('pair',t.zeros_like(Y).index_add_(0,a,delta).index_add_(0,b,delta,alpha=-1))
                g=pair if loss=='E04' else (g+h*pair)/(1+h)
        grad=g.cpu().numpy()
        assert np.isfinite(grad).all()
        return grad,np.ones_like(grad)
    return fn
