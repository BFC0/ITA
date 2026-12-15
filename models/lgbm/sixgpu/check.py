from losses import *
rng=np.random.default_rng(123)
y,p,v=rng.normal(size=48),rng.normal(size=48),rng.uniform(.5,2,48)
d=np.repeat(np.arange(3),16)
def norm(x):return np.sqrt(np.mean(x*x))
def ref(pred):
    groups=[]
    rand=np.random.default_rng(42)
    for j in range(3):
        s=d==j
        a,b=rand.integers(0,16,(2,120),dtype='i')
        a,b=a[a!=b],b[a!=b]
        diff=y[s][a]-y[s][b]
        pair=np.logaddexp(0,-np.sign(diff)*(pred[s][a]-pred[s][b]))
        x=pred[s]-pred[s].mean()
        z=y[s]-y[s].mean()
        ic=-(x*z).sum()/np.sqrt((x.var()+1e-4)*(z.var()+1e-8))
        groups.append([ic,pair.sum(),(pair*abs(diff)/np.hypot(v[s][a],v[s][b])).sum()])
    return np.sum(groups,axis=0)
ic,pair,va=np.array([(ref(p+x)-ref(p-x))/2e-5 for x in np.eye(len(y))*1e-5]).T
hub=(p-y).clip(-1,1)
h=.3
for k,expected in dict(E04=va/norm(va),C04=(hub/norm(hub)+h*pair/norm(pair))/(1+h),C05=(ic/norm(ic)+h*pair/norm(pair))/(1+h),L07=ic/norm(ic),mix03=(np.sign(p-y)+.6*(p-y))/1.6).items():
    g=objective(k,h,y,d,v)(p,None)[0]
    print(k,abs(expected-g).max())
    assert np.allclose(expected,g,atol=2e-5)
