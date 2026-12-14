import sys,numpy as np
sys.path.append('.deps')
def core(alpha,ref,prior,var,cap,group,budget,tc,gamma,q,lower):
 n=len(budget);m=len(alpha)
 dest=np.minimum(budget,np.bincount(group,cap,minlength=n))
 coef=2*gamma*var
 center=alpha+coef*(ref-prior)
 inv=1/(coef+2*q)
 lo=np.full(n,-1.);hi=-lo;w=np.empty(m)
 for it in range(62):
  mid=(lo+hi)*.5
  mass=np.zeros(n)
  for j in range(m):
   g=group[j];z=center[j]-mid[g]
   r=prior[j]+(max(z-tc,0.)+min(z+tc,0.))*inv[j]
   w[j]=min(cap[j],max(lower[j],r))
   mass[g]+=w[j]
  for k in range(n):
   if mass[k]>dest[k]:lo[k]=mid[k]
   else:hi[k]=mid[k]
 return w
try:
 import numba
 solve=numba.njit(cache=True,nogil=True)(core)
except ImportError:
 def solve(alpha,ref,prior,var,cap,group,budget,tc,gamma,q,lower):
  n=len(budget);dest=np.minimum(budget,np.bincount(group,cap,minlength=n))
  c=2*gamma*var;u=alpha+c*(ref-prior);inv=1/(c+2*q)
  lo=np.full(n,-1.);hi=-lo
  for it in range(62):
   mid=(lo+hi)*.5;z=u-mid[group]
   w=np.clip(prior+(np.maximum(z-tc,0.)+np.minimum(z+tc,0.))*inv,lower,cap)
   b=np.bincount(group,w,minlength=n)>dest
   lo[b]=mid[b];hi[~b]=mid[~b]
  return w



