from verify import *
w=D.parent/'lgbm-weekly-opt-20261213'
a=pl.read_parquet(w/'labels.parquet')
keys=['stock_code','trade_date']
def blocks():
 for p in sorted((lib/'values').glob('*.parquet')):
  if p.stem=='vrb':continue
  b=pl.read_parquet(p)
  assert b.select(keys).equals(a.select(keys))
  yield b.drop(keys).select(pl.when(pl.all().is_finite()).then(pl.all()).otherwise(None).name.keep())
if __name__=='__main__':
 for k,b in enumerate(blocks()):
  names=b.columns
  g=a.select('trade_date','ex','label','flagged').hstack(b).filter(~pl.col('flagged')&pl.col('label').is_finite()&(pl.col('ex')<'20240101'))
  rows=[]
  for x in g.partition_by('trade_date'):
   v=x.select(names).fill_nan(None)
   y=x['label'].to_numpy()
   A=v.to_pandas().rank().to_numpy()
   B=pd.DataFrame(np.where(np.isnan(A),np.nan,y[:,None])).rank().to_numpy()
   A-=np.nanmean(A,0);B-=np.nanmean(B,0)
   rows.append([x['trade_date'][0],x['ex'][0],*list(np.nansum(A*B,0)/np.sqrt(np.nansum(A*A,0)*np.nansum(B*B,0)))])
  pd.DataFrame(rows,columns=['date','ex']+names).to_csv(f'ic{k}.csv',index=False)
  print(k,len(rows))

