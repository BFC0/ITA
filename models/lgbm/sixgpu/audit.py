from report import *
from scipy.stats import norm
def paired():
    w=pd.read_parquet(OUT/'weekly.parquet').query('shift==0 and sl==1 and size==10 and impact_coeff==0')
    x=w.pivot(index='signal',columns=['method','loss'],values='fund')
    assert x.shape==(153,12) and x.notna().all().all()
    rows=[]
    def test(label,z):
        z=z.to_numpy()
        n=len(z);c=z-z.mean()
        se=np.sqrt(c@c+2*sum((1-j/5)*(c[j:]@c[:-j]) for j in range(1,5)))/n
        mean=z.mean()
        p=2*norm.sf(abs(mean/se)) if se>0 else np.nan
        rows.append(dict(comparison=label,weeks=n,annual_arithmetic=mean*52,lower=(mean-1.96*se)*52,upper=(mean+1.96*se)*52,p=p,adjusted=min(1,p*16)))
    for k in losses:
        test(k+' raw - B',x['raw',k]-x['B',k])
        if k!='B0':
            for m in ['B','raw']:test(m+' '+k+' - B0',x[m,k]-x[m,'B0'])
    pd.DataFrame(rows).to_csv(OUT/'paired.csv',index=False)
def coverage():
    x=pd.read_parquet(OUT.parent/'lgbm-weekly-opt-20261213/labels.parquet')
    x['eligible']=~x.flagged
    x['usable']=x.eligible&np.isfinite(x.label)
    x.groupby('trade_date').agg(rows=('stock_code','size'),eligible=('eligible','sum'),usable=('usable','sum'),excluded=('flagged','sum')).to_csv(OUT/'universe.csv')
    x.loc[x.flagged,['stock_code','trade_date','flagged']].to_parquet(OUT/'excluded.parquet',index=False)
    aliases=set(pd.read_csv(OUT.parent/'factor-library-20261212/aliases.csv').alias)
    out=[]
    for s in [0,4]:
        for y in years:
            tag=f'{y}-{s}'
            t=pd.read_csv(OUT/(tag+'-t.csv'),index_col=0).iloc[:,0]
            included=set(pd.read_csv(OUT/(tag+'-coverage.csv')).name)
            for k,v in t.items():
                reason='selected' if k in included else 'alias' if k in aliases else 't' if not abs(v)>2 else 'previous_window'
                out.append([y,s,k,v,reason])
    pd.DataFrame(out,columns=['year','shift','factor','t','status']).to_csv(OUT/'selection.csv',index=False)
if __name__=='__main__':
    coverage()
    paired()
