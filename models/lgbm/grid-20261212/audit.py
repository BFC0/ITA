from evaluate import *
M=read(Path('inputs.json'))
f=pl.read_parquet(D/'keys.parquet').to_pandas()
s=pl.read_parquet(D/'status.parquet')
f['eligible']=~s['flagged'].to_numpy()
f.groupby('trade_date').agg(raw=('stock_code','size'),eligible=('eligible','sum')).to_csv('coverage.csv')
X=np.load(D/'features.npy',mmap_mode='r')
names=pd.read_csv(D/'features-2023.csv').feature.tolist()
assert X.shape==(len(f),434)
a=pl.read_parquet(D/'a191.parquet')
for col in a.columns[2:]:assert np.allclose(X[:,names.index(col)],a[col].to_numpy(),equal_nan=True)
del a
a=pl.from_pandas(f[['trade_date','stock_code']]).join(pl.read_parquet(D/'a101.parquet'),on=['trade_date','stock_code'],how='left',maintain_order='left')
for col in a.columns[2:]:
 z=a[col].to_numpy()
 assert np.allclose(X[:,names.index(col)],np.where(np.isfinite(z),z,np.nan),equal_nan=True)
del a
for p in (D/'sftp').glob('*.parquet'):
 z=pl.read_parquet(p).to_series().to_numpy()
 assert np.allclose(X[:,names.index('sftp__'+p.stem)],np.where(np.isfinite(z),z,np.nan),equal_nan=True)
print('matrix matches panels')
folds=[];stats=[];linear=[]
for r in M['folds']:
 y=str(r['year']);v=r['validation']
 tr=f.eligible&(f.trade_date>=r['first'])&(f.trade_date<v)&(f.ex<v)&f.ret.notna()
 va=f.eligible&(f.trade_date>=v)&(f.trade_date<y)&(f.ex<y)&f.ret.notna()
 te=f.eligible&f.trade_date.str.startswith(y)
 for split,m in [('train',tr),('validation',va),('test',te)]:
    h=f[m]
    folds.append([y,split,h.trade_date.min(),h.trade_date.max(),h.ex.max(),h.trade_date.nunique(),len(h),h.stock_code.nunique(),h.ret.count()])
 seen={};incl=pd.read_csv(D/f'features-{y}.csv').included
 # Single-feature linear baseline, fitted on identical training rows, median fill.
 j=names.index('sftp__BP_LR')
 x=X[:,j].astype(float)
 x[~np.isfinite(x)]=np.nanmedian(x[tr])
 b=np.polyfit(x[tr],f.ret[tr],1)
 q=f[te].copy()
 q['score']=np.polyval(b,x[te])
 for d,h in q.groupby('trade_date'):linear.append([d,b[0],b[1],h.score.corr(h.ret,method='spearman')])
 for j,n in enumerate(names):
    z=X[:,j][tr];key=hashlib.sha256(z.tobytes()).digest()
    why='coverage' if np.isfinite(z).sum()<=100 else 'constant' if np.nanmax(z)==np.nanmin(z) else seen.get(key,'included')
    assert (why=='included')==incl[j]
    stats.append([y,n,why,*[np.isfinite(X[:,j][m]).mean() for m in [tr,va,te]]])
    seen[key]='duplicate '+n
for rows,cols,path in [(folds,'year split first last max_exit weeks rows stocks labels','windows'),(stats,'year feature status train validation test','features'),(linear,'signal slope intercept ic','linear')]:
 pd.DataFrame(rows,columns=cols.split()).to_csv(path+'.csv',index=False)
print('feature audit complete')
p=Panel()
f['cap']=X[:,names.index('sftp__MarketCap')]
f['bp']=X[:,names.index('sftp__BP_LR')]
f=f[f.eligible&(f.trade_date>='2023')]
rows=[];style=[]
for d,g in f.groupby('trade_date'):
 i=p.dates.searchsorted(d);nd=orig.loc[orig.signal==d,'end'].item()
 j=p.dates.searchsorted(nd);idx=p.stocks.searchsorted(g.stock_code)
 g=g.copy()
 g['ret']=p.cl[j,idx]/p.cl[i,idx]-1
 g['size']=np.log(g.cap.where(g.cap>0))
 for n in ['size','bp']:
    x=g[n].clip(*g[n].quantile([.01,.99]))
    g[n]=(x-x.mean())/x.std()
 style.append(g[['trade_date','stock_code','size','bp']])
 h=g.dropna(subset=['size','bp','ret'])
 h=h[h.cap>0]
 def vw(z):return np.average(z.ret,weights=z.cap)
 sm=h['size']<=h['size'].median()
 a,b=h.bp.quantile([.3,.7])
 port=np.array([[vw(h[m&t]) for t in [h.bp<=a,(h.bp>a)&(h.bp<=b),h.bp>b]] for m in [sm,~sm]])
 rows.append([d,nd,len(h),vw(h),port[0].mean()-port[1].mean(),port[:,2].mean()-port[:,0].mean()])
pd.DataFrame(rows,columns='signal end n MKT SMB HML'.split()).to_csv('proxy.csv',index=False)
pd.concat(style).to_parquet('style.parquet',index=False)
