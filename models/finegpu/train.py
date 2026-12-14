from pathlib import Path
import sys,os,time,json,subprocess
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/finegpu'
ART=ROOT/'artifacts/models/finegpu/20261214-gpu'
os.chdir(OUT)
sys.path.append(str(OUT.parent/'leaf611'))
from screen import *
import lightgbm as lg
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
import joblib
ban={'sftp__'+k for k in 'TargetReturn EP_FY0 EP_FY1 EP_Fwd12M EPS_FY0_CV EPS_FY0_R1M EPS_FY0_R3M ROE_FY0_R1M ROE_FY0_R3M'.split()}
params=dict(device_type=os.getenv('LOSS611_DEVICE','gpu'),max_bin=63,learning_rate=.035,num_leaves=25,max_depth=6,min_data_in_leaf=2000,path_smooth=12,num_threads=8,seed=42,verbosity=1,metric='None',feature_pre_filter=False)
def rIC(d,y):
    edges=np.r_[0,np.flatnonzero(np.diff(d))+1,len(d)]
    def rank(x):
        z=np.empty(len(x))
        for i,j in zip(edges,edges[1:]):
            r=rankdata(x[i:j])-(j-i+1)/2
            z[i:j]=r/max(np.linalg.norm(r),1e-12)
        return z
    q=rank(y)
    return lambda p,ds:('weekly_rank_ic',float(np.sum(q*rank(p))/(len(edges)-1)),True)
def fit(year,shift,names,tr,va,te):
    import torch
    print(torch.__version__,torch.cuda.get_device_name(),torch.ones(1,device='cuda'))
    tag=f'{year}-{shift}'
    print(tag,len(names),len(tr),len(va),len(te))
    assert not ban.intersection(names)
    vv=va[valid[va]]
    assert ex[tr].max()<d[va].min() and ex[va].max()<d[te].min()
    cols=[namesAll.index(n) for n in names]
    def take(ix):return np.ascontiguousarray(X.T[np.ix_(cols,ix)].T)
    A,B,C=map(take,[tr,va,te])
    pd.DataFrame({'name':names,**{k:np.isfinite(x).mean(0) for k,x in zip(['train','val','test'],[A,B,C])}}).to_csv(tag+'-coverage.csv',index=False)
    g=f.iloc[np.r_[va,te]].copy()
    g['split']=np.where(g.trade_date.astype(int)<year*10000,'val','test')
    g.loc[g.ex.astype(int)>=(year+1)*10000,'label']=np.nan
    assert g.reset_index(drop=True).equals(pd.read_parquet(tag+'-keys.parquet'))
    y=f.label.to_numpy()[tr]
    scale=y.std()
    z=y/scale
    ds=lg.Dataset(A,label=target[tr],feature_name=names,free_raw_data=False,params=params)
    vs=lg.Dataset(B[valid[va]],label=target[vv],reference=ds,free_raw_data=False)
    metric=rIC(d[vv],f.label.to_numpy()[vv])
    def save(key,p,meta):
        assert np.isfinite(p).all()
        val=p[:len(va)][valid[va]]
        slope,intercept=np.polyfit(val,f.label.to_numpy()[vv],1) if val.std()>0 else (0.,0.)
        r=(pd.Series(val).groupby(d[vv]).rank(pct=True)-.5).values
        alpha=max(0.,np.polyfit(r,f.label.to_numpy()[vv],1)[0])
        np.save(key+'.npy',p)
        rec=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,year=year,shift=shift,features=names,scale=scale,slope=slope,intercept=intercept,alpha=alpha,
            boundaries={k:[int(d[ix].min()),int(d[ix].max()),int(ex[ix].max()),len(np.unique(d[ix])),len(ix),int(valid[ix].sum())] for k,ix in [('train',tr),('val',va),('test',te)]},**meta)
        (ART/(key+'.json')).write_text(json.dumps(rec,indent=2))
    for loss in tasks:
        key=tag+'-'+loss
        if (ART/(key+'.json')).exists():continue
        print(time.ctime(),key)
        if loss.startswith('ridge'):
            mu=np.nanmean(A,0,dtype=float);sd=np.array([np.nanstd(x.astype(float)) for x in A.T]).clip(1e-7);assert np.isfinite(sd).all()
            def norm(x):return np.nan_to_num((x-mu)/sd).clip(-5,5)
            model=Ridge(alpha=.01*len(A)).fit(norm(A),y)
            joblib.dump((mu,sd,model),ART/(key+'.joblib'))
            save(key,np.r_[model.predict(norm(B)),model.predict(norm(C))],dict(device='CPU Ridge'))
            continue
        from grid import grid
        trials=[];best=-np.inf
        for h in [grid[loss]]:
            tick=time.time()
            ds.set_label(target[tr])
            if loss=='P1':
                obj='regression_l1'
                ev=None
            else:
                Y=torch.as_tensor(target[tr],device='cuda',dtype=torch.float32)
                def obj(p,data):
                    r=torch.as_tensor(p,device='cuda',dtype=torch.float32)-Y
                    g=((r.sign()+2*h*r)/(1+2*h)).cpu().numpy()
                    return g,np.ones_like(g)
                def ev(p,data):
                    r=p-data.get_label()
                    return 'pct_L1_L2',np.mean(abs(r)+h*r*r),False
            hist={}
            model=lg.train(dict(params,objective=obj,metric='l1' if loss=='P1' else 'None'),ds,300,valid_sets=[vs],
                feval=ev,callbacks=[lg.early_stopping(25,verbose=False),lg.record_evaluation(hist)])
            score=metric(model.predict(B[valid[va]],num_threads=8),None)[1]
            trials.append(dict(h=h,ic=score,trees=model.best_iteration,seconds=time.time()-tick,history=hist))
            print(key,h,score,model.best_iteration,time.time()-tick)
            if score>best:
                best=score;winner=model;chosen=h
            del obj,model
        winner.save_model(str(ART/(key+'.txt')))
        p=np.r_[winner.predict(B,num_threads=8),winner.predict(C,num_threads=8)]
        assert np.allclose(lg.Booster(model_file=str(ART/(key+'.txt'))).predict(C[:512]),p[len(B):len(B)+512])
        save(key,p,dict(params=params,device=params['device_type'],version=lg.__version__,chosen=chosen,ic=best,trials=trials,importance=winner.feature_importance('gain').tolist()))
if __name__=='__main__':
    from grid import grid
    tasks=sys.argv[1:] or list(grid)
    assert read(OUT/'inputs.json')['version']=='ITA 2026-12-05'
    m=read(D/'manifest.json')
    verify(w/'labels.parquet',m['labels'])
    for i in range(4):verify(D/f'ic{i}.csv',m['files'][f'ic{i}.csv'])
    ic=pd.concat([pd.read_csv(D/f'ic{i}.csv',index_col=[0,1]) for i in range(4)],axis=1).drop(columns=list(ban))
    f=a.to_pandas();d=f.trade_date.astype(int).values;ex=f.ex.astype(int).values
    valid=~f.flagged.values&np.isfinite(f.label.values)
    target=f.label.where(valid).groupby(d).rank(pct=True).to_numpy()
    jobs=[];namesAll=set()
    for shift in (0,4):
        keep=set(ic.columns)-set(pd.read_csv(lib/'aliases.csv').alias)
        for year in range(2023,2026):
            start=(year-7)*10000;end=year*10000
            cut=np.unique(d[d>(year-1)*10000])[0] if not shift else np.unique(d[d<(year-1)*10000])[-4]
            u=ic[(ic.index.get_level_values(0)>start)&(ic.index.get_level_values(1)<(year-1)*10000 if not shift else ic.index.get_level_values(1)<cut)]
            t=u.mean()*np.sqrt(u.count())/u.std()
            keep&=set(t.index[t.abs()>2])
            if not shift:assert len(keep)==[339,329,306][year-2023]
            t.to_csv(f'{year}-{shift}-t.csv')
            namesAll.update(keep)
            jobs.append((year,shift,sorted(keep),np.flatnonzero(valid&(d>start)&(ex<((year-1)*10000 if not shift else cut))),np.flatnonzero(~f.flagged.values&(d>=cut)&(ex<end)),np.flatnonzero(~f.flagged.values&(d>end)&(d<end+10000)&(f.nd.values<'20260101'))))
    namesAll=sorted(namesAll);X=np.full((len(a),len(namesAll)),np.nan,dtype='f',order='F')
    for b in blocks():
        for n in set(namesAll)&set(b.columns):X[:,namesAll.index(n)]=b[n].to_numpy()
        if 'local__RealizedVolatility_20D' in b.columns:vol=b['local__RealizedVolatility_20D'].to_numpy()
    del b
    for job in jobs:
        if any(not (ART/f'{job[0]}-{job[1]}-{k}.json').exists() for k in tasks):fit(*job)






