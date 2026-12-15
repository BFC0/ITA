"""GPU custom objectives. All reductions are within signal dates."""
import sys,os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
gpu=Path(__file__).resolve().parents[3]/'outputs/loss611/gpu'
sys.path.insert(0,str(gpu))
os.environ['CUDA_PATH']=str(gpu/'nvidia/cuda_runtime')
os.environ['CUPY_CACHE_DIR']=str(gpu/'cache')
handles=[os.add_dll_directory(str(p)) for p in (gpu/'nvidia').glob('*/bin')]
import ctypes
nvbin=gpu/'nvidia/cuda_nvrtc/bin'
os.environ['PATH']=str(nvbin)+os.pathsep+os.environ['PATH']
builtins_dll=ctypes.WinDLL(str(next(nvbin.glob('nvrtc-builtins*.dll'))))
import cupy as cp
def options(loss):
    if loss.startswith('C'):return [.1,.3,1,3,10]
    if loss=='L06':return [0,.5,1]
    if loss in ('L03','L05','L10','L11','L12','E05'):return [.1,.5,1.]
    return [1.]
def objective(loss,h,y,dates,vol):
    edges=np.r_[0,np.flatnonzero(np.diff(dates))+1,len(y)]
    n=np.diff(edges)
    groups=cp.asarray(np.repeat(np.arange(len(n),dtype='i'),n))
    count=cp.asarray(n,dtype='f')
    Y=cp.asarray(y,dtype='f')
    reduce=cp.RawKernel(r"""
    extern "C" __global__ void weekly(const float* a,const int* idx,float* sums){
      int i=blockIdx.x,k=threadIdx.x;
      __shared__ double v[256];
      double s=0;
      for(int j=idx[i]+k;j<idx[i+1];j+=256)s+=a[j];
      v[k]=s; __syncthreads();
      for(int m=128;m;m/=2){if(k<m)v[k]+=v[k+m];__syncthreads();}
      if(!k)sums[i]=v[0];
    }""","weekly")
    bounds=cp.asarray(edges,dtype='i')
    def total(a):
        result=cp.empty_like(count)
        reduce((len(n),),(256,),(cp.ascontiguousarray(a,dtype='f'),bounds,result))
        return result
    def avg(a):return (total(a)/count)[groups]
    starts=cp.asarray(edges[:-1])
    def standard(a,eps=1e-8):
        b=a-avg(a);s=cp.sqrt(avg(b*b)+eps)
        return b/s,s
    def ic(p,t):
        z,s=standard(p,1e-4)
        return (z*avg(z*t)-t)/s
    target=standard(Y)[0]
    v=np.asarray(vol,float)
    v=np.where(np.isfinite(v)&(v>0),v,np.nan)
    v=np.nan_to_num(v/numpy_median(v),nan=1.).clip(.1,10)
    if loss=='E02':Y/=cp.asarray(v,dtype='f')
    if loss in ('L12','E05','E03'):
        ranks=np.concatenate([rankdata(y[i:j])/(j-i) for i,j in zip(edges,edges[1:])])
        rt=standard(cp.asarray(ranks,dtype='f'))[0]
    if loss in ('L09','L10','E01','E03','E04','C03','C04','C05','L12'):
        rng=np.random.default_rng(42)
        pairs=[]
        for i,j in zip(edges,edges[1:]):
            a,b=rng.integers(i,j,size=(2,min(65536,(j-i)*(j-i-1)//2)),dtype='i')
            ok=y[a]!=y[b] if loss!='L12' else a!=b
            a,b=a[ok],b[ok]
            high=y[a]>y[b]
            pairs.append(np.array([np.where(high,a,b),np.where(high,b,a)]))
        a,b=cp.asarray(np.concatenate(pairs,axis=1))
        weight=cp.ones(a.size,dtype='f')
        if loss in ('E01','E04'):weight=Y[a]-Y[b]
        if loss=='E04':
            V=cp.asarray(v,dtype='f')
            weight/=cp.sqrt(V[a]**2+V[b]**2)
        if loss=='E03':weight+=cp.asarray(ranks>=.9)[a]
        weight/=weight.mean()
        def scatter(i,x):
            r=cp.zeros_like(Y);cp.add.at(r,i,x);return r
        degree=cp.maximum(scatter(a,cp.ones_like(weight))+scatter(b,cp.ones_like(weight)),1)
        def pair(p):
            diff=p[a]-p[b]
            if loss=='L12':
                s=1/(1+cp.exp(-diff/h))
                r=(scatter(a,s)+scatter(b,1-s))/degree
                g=ic(r,rt)/degree
                delta=(g[a]-g[b])*s*(1-s)/h
            else:
                delta=-weight*((diff<h) if loss=='L10' else 1/(1+cp.exp(diff)))
            return scatter(a,delta)-scatter(b,delta)
    def softsort(p):
        # Quantile subsampling of SoftSort rows, squared distance kernel.
        order=cp.lexsort(cp.stack((p,groups)))
        anchors=order[cp.asarray((edges[:-1,None]+(n[:,None]-1)*np.linspace(0,1,16)).astype('i'))]
        def row(idx):
            diff=p-p[idx][groups]
            w=cp.exp(-cp.minimum(diff**2/h,70))
            return diff,w/avg(w)
        r=cp.zeros_like(p)
        for k,idx in enumerate(anchors.T):
            _,w=row(idx);r+=w*(k-7.5)/16
        g=ic(r,rt);out=cp.zeros_like(p)
        for k,idx in enumerate(anchors.T):
            diff,w=row(idx)
            dx=(-2/h)*(k-7.5)/16*w*diff*(g-avg(g*w))
            out+=dx;out[idx]-=total(dx)
        return out
    def grad(p,k,t):
        if k in ('L01','E02'):return p-Y
        if k=='L03':return cp.clip(p-Y,-t,t)
        if k in ('L05','L06'):
            s=cp.sign(Y);tau=t if k=='L05' else 1.
            return -s/(tau*(1+cp.exp(s*p/tau)))*(cp.abs(Y)**t if k=='L06' else 1)
        if k in ('L07','L08'):return ic(p,target)*(2 if k=='L08' else 1)
        if k=='L11':
            def soft(x):
                a=cp.exp(cp.clip(x/t,-30,30));return a/cp.maximum(avg(a),1e-20)
            return (soft(p)-soft(Y))/t
        if k=='E05':return softsort(p)
        return pair(p)
    combo={'C01':('L01','L05'),'C02':('L03','L05'),'C03':('L01','L09'),'C04':('L03','L09'),'C05':('L07','L09')}
    terms=combo.get(loss,(loss,))
    scales={}
    def fn(pred,ds):
        p=cp.asarray(pred,dtype='f')
        g=0
        for i,k in enumerate(terms):
            # Correlations and soft ranks are singular at the initial constant.
            init=k in ('L07','L08','L12','E05') and not bool(cp.any(p))
            x=(-rt if k in ('L12','E05') else -target) if init else grad(p,k,1 if len(terms)>1 else h)
            if k not in scales:scales[k]=max(float(cp.sqrt(cp.mean(x*x))),1e-7)
            s=max(float(cp.sqrt(cp.mean(x*x))),1e-7) if k in ('L07','L08','L12','E05') else scales[k]
            g=g+x/s*(h if i else 1)
        g=cp.asnumpy(g/(1+h if len(terms)>1 else 1))
        if not np.isfinite(g).all():raise FloatingPointError(loss)
        return g,np.ones_like(g)
    return fn
def numpy_median(x):
    return np.nanmedian(x) if np.isfinite(x).any() else 1.
if __name__=='__main__':
    print(cp.cuda.runtime.getDeviceProperties(0)['name'])
    y=np.random.default_rng(3).normal(size=80);p=y[::-1].copy()
    for k in ['L03']+['L%02d'%i for i in range(5,13)]+[f'{a}0{i}' for a in 'CE' for i in range(1,6)]:
        fn=objective(k,1,y,np.repeat([0,1],40),np.ones(80))
        print(k,fn(np.zeros(80),None)[0].std(),fn(p,None)[0].std())




