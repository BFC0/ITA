from mix_eval import *
p=port.panel()
assert p.simple_limits
folder=port.EXEC_OUT/'books'
rows=[]
for path in folder.glob('*-1-10-0-*-*.parquet'):
    o=pd.read_parquet(path,columns=['execution','code','requested','filled','commission','target','rank_pct'])
    i=p.dates.searchsorted(o.execution);j=p.stocks.searchsorted(o.code)
    up=p.up[i,j];down=p.down[i,j]
    blocked=(up&(o.requested>0))|(down&(o.requested<0))
    assert (o.loc[blocked,'filled'].abs()<1e-8).all()
    assert (o.loc[blocked,'commission'].abs()<1e-11).all()
    assert np.allclose(o.commission,o.filled.abs()*.001)
    assert (o.loc[o.rank_pct<=.1,'target']<1e-8).all()
    x=pd.read_csv(path.with_suffix('.csv'))
    rows.append(dict(book=path.stem,n=len(o),residual=o.loc[blocked,"filled"].abs().max(),blocked=blocked.sum(),up_sell=(up&(o.filled<0)).sum(),down_buy=(down&(o.filled>0)).sum(),max_target=(x.target-x.benchmark).abs().max(),max_actual=(x.actual-x.benchmark).abs().max()))
r=pd.DataFrame(rows)
print(len(r),r[['blocked','up_sell','down_buy']].sum())
assert len(r)==9*2*2*3*3
r.to_csv('rule-audit.csv',index=False)
assert len(list(folder.glob('*-*-continuous-1-10-0.csv')))==18
for y in years:
    for s in (0,4):
        assert np.array_equal(np.load(dest/f'{y}-{s}-mix01.npy'),np.load(dest/f'{y}-{s}-chosen.npy'))
print('PASS')



