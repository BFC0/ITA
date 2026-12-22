import os,tempfile
from graph import *
rng=np.random.default_rng(123)
n=96
h=rng.normal(size=(n,52))
h[0]=np.nan
h[1,10:]=np.nan
x=factors(h)
idx,_,_=neighbors(x,np.arange(n)%5,42,'cpu')
C=np.repeat(np.eye(n),8,axis=0)
C[np.arange(n*8)[:,None],idx.reshape(-1,16)]=-1/16
assert np.linalg.matrix_rank(C)==n-1
v=rng.uniform(.1,2,n)
v/=np.median(v)
R=x@x.T
np.fill_diagonal(R,1)
S=v[:,None]*(2*R+np.eye(n))*v/3
assert np.linalg.eigvalsh(S).min()>0 and np.allclose(S,S.T)
D=np.sqrt(((C@S)*C).sum(1)+1e-12)
assert np.allclose(D**2,risk(x,v,idx).ravel())
perm=rng.permutation(n)
assert np.allclose(risk(x[perm],v[perm],np.argsort(perm)[idx[perm]]),risk(x,v,idx)[perm])
y=rng.normal(size=n)
p=rng.normal(size=n)
a=C@y
def loss(s):return (abs(a)/D**base["beta"])@np.logaddexp(0,-np.sign(a)*(C@s)/base["tau"])
def exact(s):return C.T@(-a/D**base["beta"]/base["tau"]/(1+np.exp(np.sign(a)*(C@s)/base["tau"])))
with tempfile.TemporaryDirectory() as path:
    cwd=os.getcwd()
    os.chdir(path)
    Path('graph1221/cache').mkdir(parents=True)
    Path('trial').mkdir()
    os.chdir('trial')
    np.savez('../graph1221/cache/1.npz',x=x,ids=np.arange(n),idx=idx)
    for device in ['cpu']+(['cuda'] if t.cuda.is_available() else []):
        obj=objective(y,np.ones(n,int),v,np.arange(n),device,'test')
        obj(p*0,None)
        g,b=obj(p,None)
        assert np.allclose(g,exact(p)/np.std(exact(p*0)),atol=2e-6) and (b==1).all()
        assert np.allclose(exact(p)@y,(loss(p+y*1e-5)-loss(p-y*1e-5))/2e-5)
        print(device,'passed')
    os.chdir(cwd)

