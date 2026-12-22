from settings import *
p=joblib.load(out/'panel.joblib',mmap_mode='r')
board=pd.Series(p.stocks)
board=np.select([board.str.startswith('688'),board.str.startswith(('300','301')),board.str.endswith('.BJ'),board.str.endswith('.SH')],[0,1,2,3],default=4)
stats=[];weekly=[];exposure=[]
for case in cases:
 for model in ['Graph']:
  for method in methods:
    tag=f'{case}-{model}-{method}'
    w=pd.read_csv(out/f'{tag}.csv',dtype={'signal':str,'end':str},float_precision='round_trip')
    o=pd.read_parquet(out/f'{tag}.parquet')
    w['plan']=tag;w['case']=case;w['model']=model;w['method']=method
    w['gross']=w.net+(w.fee+w.slippage+w.impact)/w.start
    w['fund']=w.net-.009/52
    for k in ['gross','net','fund','index']:w[k+'_nav']=(1+w[k]).cumprod()
    w['relative']=w.fund_nav/w.index_nav
    for k in ['fund_nav','relative']:w[k+'_dd']=w[k]/w[k].cummax().clip(lower=1)-1
    w['fund_cost']=w.fund_nav.shift(fill_value=1)*.009/52
    w['target_members']=np.rint(w.holdings*w.target_share)
    w['actual_members']=np.rint(w.actual_n*w.actual_share)
    assert np.array_equal(w.end.values[:-1],w.signal.values[1:])
    assert (o.loc[o.filled>0,'adv']>5e7).all()
    assert (o.loc[(o.rank_pct<=.1)|((o.ref>0)&(o.member_pct<=.1)),'target']==0).all()
    assert np.allclose(o.groupby('signal').filled.sum(),w.buy-w.sell)
    assert np.allclose(o.groupby('signal').actual.sum(),w.invested)
    weekly.append(w)
    for yr,g in [('all',w),*w.groupby('year')]:
        r=dict(plan=tag,case=case,model=model,method=method,year=yr,n=len(g))
        for k in ['gross','net','fund','index']:
            x=g[k];nav=(1+x).cumprod()
            r[k]=nav.iloc[-1]-1;r[k+'_ann']=nav.iloc[-1]**(52/len(x))-1
            r[k+'_mdd']=(nav/nav.cummax().clip(lower=1)-1).min()
            r[k+'_vol']=x.std()*52**.5
        a=g.fund-g['index']
        r.update(excess=r['fund_ann']-r['index_ann'],TE=a.std()*52**.5,IR=a.mean()*52**.5/a.std(),sharpe=g.fund.mean()*52**.5/g.fund.std(),turn=g.two_way_turnover.mean()*52,held=g.actual_n.mean(),invested=g.invested.mean(),minshare=g.actual_share.min(),bad=(g.actual_share<.6).sum(),unfilled=g.unfilled.sum()/g.requested.sum(),part=g.max_part.max(),unknown=g.unknown_adv.sum(),fee=g.fee.sum(),slip=g.slippage.sum(),impact=g.impact.sum(),active_total=r['fund']-r['index'])
        stats.append(r)
    for d,h in o.groupby('signal'):
        i=p.dates.searchsorted(d);snap=p.snaps[p.snaps.searchsorted(d)-1];ref=p.b[snap]
        ix=p.stocks.searchsorted(h.code.values)
        t=h.target.values;u=h.actual.values
        for kind,b,l in [('size',p.bucket[i],['<50','50-100','100-200','200-300','300-500','500-1000','1000+','unknown']),('industry',p.sector[i],p.sectors),('board',board,['STAR','ChiNext','BJ','SH','SZ'])]:
            def bc(v):return np.bincount(b[ix],v,minlength=len(l))
            f=t/t.sum() if kind=='size' else t
            a=u/u.sum() if kind=='size' else u
            exposure.extend((tag,d,p.dates[i+1],snap,kind,*z) for z in zip(l,np.bincount(b,ref,minlength=len(l)),bc(f),bc(a),np.bincount(b,ref>0,minlength=len(l)),bc(f>0),bc(a>0)))
 print(case,flush=True)
w=pd.concat(weekly,ignore_index=True)
w.to_csv(out/'weekly.csv',index=False)
w[w.actual_share<.60].to_csv(out/'membership.csv',index=False)
s=pd.DataFrame(stats)
s.to_csv(out/'metrics.csv',index=False)
te=s[s.TE>.08].copy();te['over_pp']=(te.TE-.08)*100
te['reason']='主动选股和权重偏离带来波动，个别来源待核验'
te.to_csv(out/'TE.csv',index=False)
x=pd.DataFrame(exposure,columns='plan signal execution snapshot kind group benchmark target actual benchmark_n target_n actual_n'.split())
for k in ['target','actual']:
 x[k+'_diff']=x[k]-x.benchmark
 x[k+'_over']=(x[k+'_diff'].abs()-np.where(x.kind=='size',.05,.03)).clip(lower=0)
x.to_parquet(out/'exposure.parquet',index=False)
rows=[]
for kind in ['size','industry']:
 g=x[x.kind==kind]
 z=g[(g.target_over>0)|(g.actual_over>0)].copy()
 z['reason']=np.select([(z.target_over>0)&(z.actual_over>0),z.target_over>0],['目标配置已超限，成交后仍超限','目标配置超限，成交后回到范围内'],default='成交后新增偏离，检查成交与现金约束')
 z['execution_change']=z.actual-z.target
 z.to_csv(out/f'{kind}.csv',index=False)
 for tag,t in g.groupby('plan'):
    row=dict(plan=tag,kind=kind)
    for k in ['target','actual']:
        a=t.loc[t[k+'_diff'].abs().idxmax()]
        row[k+'_weeks']=t.loc[t[k+'_over']>0,'signal'].nunique()
        row[k+'_max']=abs(a[k+'_diff']);row[k+'_date']=a.signal;row[k+'_group']=a.group
    rows.append(row)
pd.DataFrame(rows).to_csv(out/'risk.csv',index=False)
print('TE',len(te),'membership',(w.actual_share<.6).sum(),'unknown',x[x.group=='unknown'][['target','actual','benchmark']].max())

