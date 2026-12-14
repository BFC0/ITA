from evaluate import *
from scipy.stats import spearmanr
def summarize(names):
 rows=[];summ=[];linear=pd.read_csv('linear.csv')
 for name in names:
    z=pd.read_parquet(name+'.parquet')
    assert not z.validation.any() and np.isfinite(z.score).all()
    assert not z.duplicated(['trade_date','stock_code']).any()
    for d,g in z.groupby('trade_date'):
        g=g.sort_values(['score','stock_code']).copy()
        g['bucket']=np.minimum(10,np.floor((np.arange(len(g))+.5)*10/len(g)).astype(int)+1)
        g.loc[(np.arange(len(g))+.5)/len(g)<=.1,'bucket']=1
        q=g.groupby('bucket').ret.agg(['mean','count'])
        assert len(q)==10 and q['count'].min()>0
        rows.append(dict(model=name,signal=d,year=int(d[:4]),N=len(g),labels=g.ret.count(),IC=g.score.corr(g.ret),RankIC=g.score.corr(g.ret,method='spearman'),**{f'G{i}':r['mean'] for i,r in q.iterrows()},**{f'N{i}':int(r['count']) for i,r in q.iterrows()}))
    a=pd.DataFrame(rows).query('model==@name')
    assert list(a.signal)==list(orig.signal)
    for period,h in [('all',a),*a.groupby('year')]:
        b=h[[f'G{i}' for i in range(1,11)]]
        m=b.mean()
        dif=np.diff(m)
        spread=b.G10-b.G1
        summ.append(dict(model=name,period=period,weeks=len(h),N=h.N.sum(),labels=h.labels.sum(),IC=h.IC.mean(),ICIR=h.IC.mean()/h.IC.std(),annual_ICIR=h.IC.mean()/h.IC.std()*np.sqrt(52),RankIC=h.RankIC.mean(),linear=linear[linear.signal.isin(h.signal.astype(int))].ic.mean(),up=(dif>0).sum(),rho=spearmanr(range(10),m).statistic,spread=spread.mean(),win=(spread>0).mean(),reversals='、'.join(f'{i+1}→{i+2}' for i in np.where(dif<0)[0]) or '无',**m.to_dict()))
 return pd.DataFrame(rows),pd.DataFrame(summ)
if __name__=='__main__':
 a,b=summarize(['L7','L15','L31','chosen','shift'])
 a.to_csv('signal-weekly.csv',index=False)
 b.to_csv('signals.csv',index=False)
 print(b[b.period=='all'].T)
