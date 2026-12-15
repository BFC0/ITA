from portfolio import *
from losses import objective, cp
import lightgbm as lg
from scipy.special import logsumexp
rng=np.random.default_rng(42)
n=40
dates=np.repeat([0,1],n//2)
y=rng.normal(size=n);p=rng.normal(size=n)
def value(k,p):
    if k=='L03':return np.sum(np.where(abs(p-y)<1,.5*(p-y)**2,abs(p-y)-.5))
    if k=='L05':return np.logaddexp(0,-np.sign(y)*p).sum()
    if k=='L06':return (abs(y)*np.logaddexp(0,-np.sign(y)*p)).sum()
    total=0
    for i in [0,1]:
        a=p[dates==i];b=y[dates==i]
        if k=='L11':total+=logsumexp(a)-np.dot(a,np.exp(b-logsumexp(b)))
        else:total-=np.mean((a-a.mean())*(b-b.mean()))/np.sqrt((a.var()+1e-4)*(b.var()+1e-8))
    return total
for loss in ['L03','L05','L06','L07','L08','L11']:
    fn=objective(loss,1,y,dates,np.ones(n))
    g=fn(p,None)[0]
    delta=np.eye(n)*1e-5
    diff=np.array([value(loss,p+t)-value(loss,p-t) for t in delta])
    error=np.max(abs(g/np.linalg.norm(g)-diff/np.linalg.norm(diff)))
    print(loss,error);assert error<1e-4
for k in ['L09','L10','L12','E01','E03','E04','E05']:
    g=objective(k,1,y,dates,np.ones(n))(p,None)[0]
    assert all(abs(g[dates==i].sum())<1e-4 for i in [0,1])
    print(k,'weekly gradient sum ok')
from scipy.optimize import minimize
prior=rng.dirichlet(np.ones(n));ref=rng.dirichlet(np.ones(n));v=rng.uniform(.001,.01,n);alpha=rng.normal(0,.01,n)
for q in [0,.025]:
    w=e.solve(alpha,ref,prior,v,np.full(n,.1),np.zeros(n,dtype='i'),np.ones(1),.004,.05,q,np.zeros(n))
    def cost(x):return -alpha@x+.05*v@((x-ref)**2)+.004*abs(x-prior).sum()+q*np.sum((x-prior)**2)
    alt=minimize(cost,np.ones(n)/n,method='SLSQP',bounds=[(0,.1)]*n,constraints=dict(type='eq',fun=lambda x:x.sum()-1),options=dict(ftol=1e-11,maxiter=500))
    assert alt.success and cost(w)<=cost(alt.x)+1e-7 and abs(w.sum()-1)<1e-7
    print('solver',q,cost(w),cost(alt.x))
assert pick(2025,'B')==pick(2025,'formula')
X=rng.normal(size=(20000,10));Y=X[:,1]+X[:,3]**2
def train(device):
    m=lg.train(dict(device_type=device,objective='regression',max_bin=63,num_leaves=25,num_threads=5,verbosity=1),lg.Dataset(X,label=Y),10)
    return m.predict(X)
x=train('cpu');z=train('gpu')
print('prediction correlation',np.corrcoef(x,z)[0,1]);assert np.corrcoef(x,z)[0,1]>.995
print('OK')

