import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS']:os.environ[name]='1'
from cache import *
from functools import lru_cache
from typing import NamedTuple
class C(NamedTuple):
 tc:int=10
 mode:str='raw'
 gamma:float=.05
 cap:float=.015
 buf:float=0
 bonus:int=0
 hard:bool=False
 annual:float=156
 limit:float=3
 q:float=0
def key(c):return hashlib.sha256(json.dumps([float(x) if not isinstance(x,str) else x for x in c]).encode()).hexdigest()[:15]
@lru_cache(None)
def load(name):return joblib.load(name+'.joblib',mmap_mode='r')
def simulate(c,s,y,stage='val',detail=False,state=None,sl=1,size=10,impact=0):
 p=load(str(R/'outputs/eightgpu/panel'))
 ctx,ranks,scale=load(f'{stage}{s}-{y}')
 e.GAMMA=c.gamma;e.Q=c.q;e.BUF=c.buf;e.BON=c.bonus/1e4;e.HARD=c.hard;e.LIMIT=c.limit;e.ANNUAL=c.annual;e.BUDGET=size*1e6
 def periods():
  for k,(d,nd,i,j,sec,budget,ref,v) in enumerate(ctx):
   r,z=ranks[c.mode];r=r[k];z=z[k]
   alpha=np.where(r>0,(z-.5)*scale,0.)
   cap=np.where(r>.1,np.clip(np.nan_to_num(p.adv[i])*.05/e.BUDGET,0,c.cap),0.)
   head=r>=.9
   def bc(x):return np.bincount(sec,x.astype(float),minlength=len(budget))
   hm=np.minimum(np.minimum(budget*2*bc(head)/np.maximum(1,bc(r>0)),bc(cap*head)),budget)
   yield d,nd,(i,j,sec,budget,ref,alpha,v,cap,head,hm,r)
 f,exp,state,orders=e.simulate(p,periods(),c.tc/10000,detail,state,sl/10000,impact)
 assert np.allclose(f.fee,(f.buy+f.sell)*.001) and np.allclose(f.start.values[1:],(f.start*(1+f.net)).values[:-1])
 f['gross']=f.net+(f.fee+f.slippage+f.impact)/f.start;f['fund']=f.net-.009/52
 return f,exp,state,orders
def metric(f):
 x=f.fund.to_numpy();b=f['index'].to_numpy();a=x-b
 def tot(x):return np.prod(1+x)-1
 def ann(x):return (1+tot(x))**(52/len(x))-1
 def sd(x):return np.std(x,ddof=1)*np.sqrt(52)
 def ratio(x):return x.mean()*52/max(1e-12,sd(x))
 nav=np.cumprod(1+x)
 return dict(n=len(x),gross=tot(f.gross),net=tot(f.net),fund=tot(x),benchmark=tot(b),excess=tot(x)-tot(b),annual=ann(x),annual_excess=ann(x)-ann(b),vol=sd(x),sharpe=ratio(x),IR=ratio(a),TE=sd(a),MDD=min(nav/np.maximum.accumulate(np.r_[1,nav])[1:]-1),turn=f.two_way_turnover.mean()*52,held=f.actual_n.mean(),invested=f.invested.mean(),gap=f.actual_gap.max(),unfilled=f.unfilled.sum()/f.requested.sum(),up=f.up_n.sum(),down=f.down_n.sum(),up_amt=f.up_amt.sum(),down_amt=f.down_amt.sum(),fee=f.fee.sum(),slip=f.slippage.sum(),impact=f.impact.sum(),part=f.max_part.max())
def result(c,s,y):
 f=simulate(c,s,y)[0]
 r=metric(f)
 r.update(target=f.target_gap.max(),gap95=f.actual_gap.quantile(.95),breaches=int((f.actual_gap>.03).sum()),ok=bool(f.invested.mean()>=.95 and max(f.target_gap.max(),f.actual_gap.max())<=.03000001))
 return dict(id=key(c),year=y,shift=s,**r),f.fund.to_numpy()
def fixed():
 a=C();yield 'base',a
 for t in [5,7.5,10,11,12.5,15,17.5,20,22.5,25,27.5,30,35,40,45,50,60,80]:yield 'tc',C(t)
 for m in modes:yield 'smooth',C(mode=m)
 for b in [.125,.15,.175,.2,.25,.3,.35,.4]:
  yield 'soft',C(buf=b,bonus=22);yield 'hard',C(buf=b,hard=True)
 for x in [5,10,15,20,22,25,30,40]:yield 'bonus',C(buf=.2,bonus=x)
 for x in [.005,.0075,.01,.011,.012,.013,.014,.015,.016,.0175,.02,.025,.03]:yield 'cap',C(cap=x)
 for x in [.001,.0025,.005,.01,.025,.05,.075,.1,.15,.2,.3,.5,1.]:yield 'gamma',C(gamma=x)
 for x in [5,7.5,10,12.5,15,17.5,20,25,30,40,156]:yield 'annual',C(annual=x)
 for x in [.1,.15,.2,.25,.3,.4,.5,.6,3]:yield 'limit',C(limit=x)
 for t in [10,15,20,25,30,35,40]:
  for m in ['raw','m2','m3','m4','m5','m6','m8','e30','e50','e70']:yield 'tc_smooth',C(t,m)
 for t in [10,15,20,25,30,40]:
  yield 'tc_buffer',C(t)
  for b in [.125,.15,.175,.2,.25,.3]:
   for x in [10,20,30]:yield 'tc_buffer',C(t,buf=b,bonus=x)
 for g in [.005,.01,.025,.05,.075,.1,.2]:
  for cap in [.0075,.01,.0125,.015,.0175,.02,.025]:yield 'gamma_cap',C(gamma=g,cap=cap)
 for m in ['raw','m2','m3','m5','m8','e30','e50']:
  for x in [5,7.5,10,12.5,15,20,25,30,156]:yield 'smooth_budget',C(mode=m,annual=x)
if __name__=='__main__':
 print(result(C(),0,2023)[0])


