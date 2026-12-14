from portfolio import *
import os
from batch import *
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
def stats(z):
 a=z.groupby(['id','year']).mean(numeric_only=True).reset_index().groupby('id')
 b=z.groupby('id')
 t=pd.DataFrame(dict(median=a.annual_excess.median(),worst=a.annual_excess.min(),ir=a.IR.median(),dd=b.MDD.min(),disp=a.annual_excess.std(ddof=0),turn=a.turn.mean(),unfilled=a.unfilled.mean(),ok=b.ok.all(),passed=b.ok.sum(),gap=b.gap.max(),invested=b.invested.min()))
 t['raw']=sum(t[k].rank(pct=True,ascending=w>0)*abs(w) for k,w in dict(median=.2,worst=.2,ir=.15,dd=.1,disp=-.1,turn=-.1,unfilled=-.05).items())
 t['objective']=np.where(t.ok,t.raw,-1+t.passed/b.size()-.5*np.maximum(t.gap-.03,0)-np.maximum(.95-t.invested,0)+.01*t.raw)
 return t
def sample(t):
 cat=t.suggest_categorical
 m=cat('mode',['raw']+['m'+str(i) for i in range(2,11)]+['e'+str(i) for i in [15,20,25,30,40,50,60,70,80,90]])
 b=cat('buf',[0,.1,.125,.15,.175,.2,.25,.3,.35])
 return C(t.suggest_int('tc',10,50),m,round(t.suggest_float('gamma',.005,.3,log=True),6),t.suggest_int('cap',15,50)/2000,b,t.suggest_int('bonus',1,40) if b else 0,False,cat('annual',[5,7.5,10,12.5,15,17.5,20,25,30,35,156]),3,cat('q',[0,.0005,.001,.0025,.005,.01,.025]))
def neigh(c):
 for k in ('tc','gamma'):
  for mult in [.7,.8,.9,1.1,1.2,1.3]:yield c._replace(**{k:round(getattr(c,k)*mult,8)})
 for x in [-3,-2,-1,1,2,3]:yield c._replace(cap=round(c.cap+x/1000,6))
 for x in [-2,-1,1,2]:
  if c.mode[0]=='m':m='m'+str(int(c.mode[1:])+x)
  elif c.mode[0]=='e':
   a=[n for n in modes if n.startswith('e')];j=a.index(c.mode)+x;m=a[j] if 0<=j<len(a) else ''
  else:m='m'+str(x+2) if x>0 else ('e80' if x==-1 else 'e60')
  if m in modes:yield c._replace(mode=m)
  if c.buf:yield c._replace(buf=max(.1,c.buf+x*.025))
def search(pool,h,raw=False):
 def project(c):
  return c._replace(mode="raw",buf=0,bonus=0,q=0,hard=False) if raw else c
 cs={key(project(c)):project(c) for _,c in fixed()}
 ref=evaluate(pool,cs.values(),h)
 study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=1200+h,n_startup_trials=40))
 runs=[]
 for j in range(15):
  trials=[study.ask() for _ in range(20)]
  configs=[project(sample(t)) for t in trials]
  cs.update({key(c):c for c in configs})
  data=evaluate(pool,configs,h)
  r=stats(pd.concat([ref,data]).drop_duplicates(['year','shift','id']))
  for t,c in zip(trials,configs):
   score=float(r.loc[key(c),'objective']);study.tell(t,score);runs.append(dict(trial=t.number,id=key(c),objective=score))
  if j%3==2:print(h,len(runs),'trials')
 pd.DataFrame(runs).to_csv(f'trials{h}.csv',index=False)
 table=evaluate(pool,cs.values(),h);s=stats(table)
 top=s[s.ok].nlargest(5,'raw').index
 if len(top)==0:
  table.to_csv(f'validation{h}.csv',index=False)
  Path(f'choice{h}.json').write_text(json.dumps(dict(year=h,params=None,valid=0)))
  return
 nearby={i:list(dict.fromkeys(project(c) for c in neigh(cs[i]) if project(c)!=cs[i])) for i in top}
 extra={key(c):c for items in nearby.values() for c in items}
 allc={**cs,**extra}
 z=evaluate(pool,allc.values(),h);a=stats(z)
 z.to_csv(f'validation{h}.csv',index=False)
 rows=[]
 for k,configs in nearby.items():
  rr=a.loc[[key(c) for c in configs]]
  for v,row in rr.iterrows():rows.append(dict(parent=k,id=v,**row.to_dict()))
  s.loc[k,'stable']=(rr.raw*rr.ok/.9).mean()
  s.loc[k,'near_pass']=rr.ok.mean()
 s['final']=s.raw+.10*s.stable
 choice=s.final.idxmax()
 pd.DataFrame(rows).to_csv(f'neighbors{h}.csv',index=False)
 pd.DataFrame([dict(id=k,**c._asdict()) for k,c in allc.items()]).join(s,on='id').to_csv(f'scores{h}.csv',index=False)
 Path(f'choice{h}.json').write_text(json.dumps(dict(year=h,id=choice,params=cs[choice]._asdict(),valid=int(s.ok.sum()),nearby=len(extra),validation_hash=hashfile(Path(f'validation{h}.csv'))),indent=2))
 print(h,len(allc),len(extra),cs[choice],s.loc[choice].to_dict())


def run(loss,method):
 folder=EXEC_OUT/'search'/loss/method
 folder.mkdir(parents=True,exist_ok=True)
 os.chdir(folder)
 Path('eval').mkdir(exist_ok=True)
 if all(Path(f'choice{y}.json').exists() for y in years):return

 for s in [0,4]:
  for y in years:
   name=f'val{s}-{y}.joblib'
   if not Path(name).exists():
    joblib.dump(prepare_data(loss,s,y,'val',True),name+'.tmp')
    os.replace(name+'.tmp',name)
 with Parallel(n_jobs=7,backend='loky',batch_size=3) as pool:
  for h in years:
   if not Path(f'choice{h}.json').exists():search(pool,h,method=='raw')
if __name__=='__main__':run(*sys.argv[1:])



