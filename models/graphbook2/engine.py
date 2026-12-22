import sys, os

from base import *
D=D.parent/'lgbm-5d-20261212'
MODE='plain';LIMIT=3;ANNUAL=156
GAMMA=.05
CAP=.015
import numpy as np,pandas as pd
from scipy.stats import rankdata
BUDGET=10_000_000
GRID=np.arange(10,21)/10000
Q=BUF=BON=0
HARD=False
class Panel:
    def __init__(self):
        a=pl.read_parquet(D/'risk-input.parquet')
        self.dates=np.sort(a['trade_date'].unique().to_numpy())
        self.stocks=np.sort(a['stock_code'].unique().to_numpy());self.n=len(self.stocks)
        self.sectors=sorted(a['sw_l1_name'].drop_nulls().unique().to_list())+['未分类']
        i=np.searchsorted(self.dates,a['trade_date'].to_numpy());j=np.searchsorted(self.stocks,a['stock_code'].to_numpy())
        def mat(v,fill=np.nan,dtype='float64'):
            z=np.full((len(self.dates),self.n),fill,dtype=dtype);z[i,j]=v;return z
        self.sector=mat(pd.Categorical(a['sw_l1_name'].fill_null('未分类').to_numpy(),categories=self.sectors).codes,len(self.sectors)-1,'int16')
        self.cl=mat(a['cl']);self.op=mat(a['op']);self.v=np.maximum(1e-10,mat(a['v5']));self.adv=mat(a['adv'])
        deaths=pd.read_csv(D/'delist.csv',dtype=str).groupby('stock_code').delist_date.min()
        self.death=deaths.reindex(self.stocks).fillna('99999999').to_numpy(dtype=str)
        self.index=pd.read_csv(R/'data/benchmarks/csi500/H00905.csv',dtype={'tradeDate':str}).set_index('tradeDate').close
        b=pd.read_parquet(R/'data/benchmarks/csi500/csi500_month_end_weights_201512_202609.parquet')
        b.snapshot_date=b.snapshot_date.astype(str).str.replace('-','')
        b.stock_code=b.stock_code.replace({"300114.SZ":"302132.SZ"})
        self.b={d:g.set_index('stock_code').weight_pct.reindex(self.stocks).fillna(0).to_numpy()/g.weight_pct.sum() for d,g in b.groupby('snapshot_date')}
        data=R/'outputs/combined-data-20261205'
        info=read(data/'simple_limits.json')
        manifest=read(data/'manifest.json')
        verify(data/'combined.zip',manifest['zip_sha256'])
        verify(db/'eod_prices.parquet',manifest['members']['eod_prices.parquet']['sha256'])
        verify(data/'simple_limits.parquet',info['sha256'])
        raw=duckdb.sql(f"select trade_date,stock_code,open_price,trade_status,volume,turnover from '{(db/'eod_prices.parquet').as_posix()}' where trade_date between '20220101' and '20260116' order by trade_date,stock_code").pl()
        assert raw.select('stock_code','trade_date').equals(a.select('stock_code','trade_date'))
        daily=mat(raw.select(pl.when(pl.col("trade_status")=="停牌").then(0.).otherwise(pl.col("turnover").cast(pl.Float64)*1000)).to_series())
        daily[daily<0]=np.nan
        prev=duckdb.sql(f"select trade_date,stock_code,case when trade_status='停牌' then 0.0 else turnover::double*1000 end amt from '{(db/'eod_prices.parquet').as_posix()}' where trade_date between '20211101' and '20211231'").df()
        hist=prev.pivot(index='trade_date',columns='stock_code',values='amt').sort_index().reindex(columns=self.stocks).tail(19)
        self.adv=pd.DataFrame(np.vstack([hist.values,daily])).rolling(20,min_periods=20).mean().values[19:]
        self.raw=mat(raw['open_price'])
        self.op[(self.raw<=0)|~np.isfinite(self.raw)]=np.nan
        flags=(pl.scan_parquet(data/'simple_limits.parquet')
               .filter(pl.col('trade_date').is_between(pl.lit('20220101'),pl.lit('20260116')))
               .sort('trade_date','stock_code').collect())
        if not flags.select('stock_code','trade_date').equals(a.select('stock_code','trade_date')):
            raise ValueError('Simple limit coverage mismatch')
        self.simple_limits=True
        self.up=mat(flags['simple_limit_up'],False,bool)
        self.down=mat(flags['simple_limit_down'],False,bool)
        self.snaps=np.array(sorted(self.b))
    def period(self,d,g,nd):
        i=np.searchsorted(self.dates,d);end=np.searchsorted(self.dates,nd)
        j=np.searchsorted(self.stocks,g.stock_code)
        sec=self.sector[i];ng=len(self.sectors)
        ref=self.b[self.snaps[self.snaps.searchsorted(d)-1]]
        budget=np.bincount(sec,ref,minlength=ng)
        assert np.all(self.stocks[j]==g.stock_code.to_numpy()) and self.dates[i+1]==g.ent.iloc[0] and self.dates[end]==nd
        alpha=np.zeros(self.n)
        alpha[j]=self.scale*((rankdata(g.score)-.5)/len(j)-.5)
        ranks=np.zeros(self.n);ranks[j]=(rankdata(g.score,method='ordinal')-.5)/len(j)
        inside=(ref>0)&(ranks>0)
        assert (ref>0).sum()==500
        ir=np.zeros(self.n)
        ir[inside]=(rankdata(ranks[inside])-.5)/inside.sum()
        head=(ir>=.90)
        ok=(ranks>.10)&((ref==0)|(ir>.10))&(self.adv[i]>5e7)
        return i,end,sec,budget,ref,alpha,np.nan_to_num(self.v[i],nan=.005),ok,head,ir,ranks

from solver import solve
def construct(sec,budget,ref,a,v,ok,head,ir,ranks,prior,tc,adv,start,bucket):
    cap=np.where(ok,np.minimum(np.maximum(CAP,head*ref*1.1),.03*np.nan_to_num(adv)/start),0.)
    floor=np.minimum(cap,ref*1.1)*head
    alpha=a+BON*((prior>0)&(ranks>=1-BUF))
    n=len(budget)
    base=np.bincount(sec,floor,minlength=n)
    dest=np.maximum(budget,base)
    dest=base+(dest-base)*(1-base.sum())/(dest-base).sum()
    ix=np.flatnonzero(ok&((ref>0)|(ranks>=.9)|(prior>0)))
    w=np.zeros_like(a)
    for it in range(12):
        w.fill(0)
        w[ix]=solve(alpha[ix],ref[ix],prior[ix],v[ix],cap[ix],sec[ix],dest,tc,GAMMA,Q,floor[ix])
        w[(w<.0002)&~head]=0
        outside=np.flatnonzero((w>0)&(ref==0))
        limit=int(((w>0)&(ref>0)).sum()*.62)
        if len(outside)<=limit:break
        keep=outside[np.argsort(-w[outside],kind='stable')[:limit]]
        ix=np.r_[ix[ref[ix]>0],keep]
    assert ((w>0)&(ref>0)).sum()>=.6*(w>0).sum()>0
    # Joint projection using signal-date information only.
    from scipy.optimize import linprog
    from scipy.sparse import csc_matrix,vstack
    # Preserve the original member count, allow extra eligible members to absorb transfers.
    lower=np.maximum(floor,np.where((w>0)&(ref>0),np.minimum(cap,.0002),0.))
    ix=np.flatnonzero(ok&((ref>0)|(w>0)))
    group=np.vstack([sec[ix],n+bucket[ix]]).astype(int)
    bench=np.r_[budget,np.bincount(bucket,ref,minlength=8)]
    band=np.r_[np.full(n,.014),np.full(8,.02)]
    # Piecewise-linear costs for distance to preferred weights and to prior holdings.
    knots=np.sort(np.clip(np.vstack([lower[ix],w[ix],prior[ix],cap[ix]]),lower[ix],cap[ix]),axis=0)
    widths=np.diff(knots,axis=0)
    row,j=np.where(widths>1e-10)
    mid=(knots[row,j]+knots[row+1,j])/2
    cost=np.sign(mid-w[ix[j]])+.30*np.sign(mid-prior[ix[j]])-.10*ranks[ix[j]]
    A=csc_matrix((np.ones(2*len(j)),(group[:,j].ravel(),np.tile(np.arange(len(j)),2))),shape=(len(bench),len(j)))
    center=bench-np.r_[np.bincount(sec,lower,minlength=n),np.bincount(bucket,lower,minlength=8)]
    for industry,size in [(.014,.02),(.024,.032),(.028,.044),(.03,.05)]:
        band[:n]=industry
        band[n:]=size
        res=linprog(cost,A_ub=vstack([A,-A]),b_ub=np.r_[center+band,band-center],
                    A_eq=np.ones((1,len(j))),b_eq=[1-lower.sum()],bounds=np.c_[np.zeros(len(j)),widths[row,j]],method='highs')
        if res.status!=2:break
    if industry>.014:print('relax',start,industry,size,flush=True)
    if not res.success:raise ValueError(res.message)
    w=lower.copy()
    np.add.at(w,ix[j],res.x)
    w[w<1e-10]=0
    assert abs(w.sum()-1)<1e-7 and (w<=cap+1e-8).all()
    assert (ref[w>0]>0).mean()>=.60
    assert w.sum()<=1.000001 and not w[~ok].any() and (w>=floor-1e-9).all()
    return w,cap,floor

def simulate(p,periods,tc,detail=False,state=None,sl=.0001,impact=0):
    qty,cash,last=(np.zeros(p.n),float(BUDGET),np.zeros(p.n)) if state is None else state
    rows=[];exposure=[];orders=[];blocked_stats=[]
    for d,nd,ctx in periods:
        i,end,sec,budget,ref,a,v,ok,head,ir,ranks=ctx
        mark=np.where(np.isfinite(p.cl[i]),p.cl[i],last)
        start=cash+qty@mark;prior=qty*mark/start
        w,cap,floor=construct(sec,budget,ref,a,v,ok,head,ir,ranks,prior,tc,p.adv[i],start,p.bucket[i])
        n=len(budget)
        op=p.op[i+1];trad=np.isfinite(op)&(op>0)
        px=np.where(trad,op,mark);nav=cash+qty@px
        delta=w*nav-qty*px
        up,down=p.up[i+1],p.down[i+1]
        simple=getattr(p,'simple_limits',False)
        if not simple and os.environ.get('ITA_LEGACY_GAP')!='1':
            raise ValueError('Rebuild panel with simple limits')
        sell=np.where(trad&~down,np.minimum(-np.minimum(delta,0),qty*px),0)
        buy=np.where(trad&~up,np.maximum(delta,0),0)
        prebuy=buy.copy() if detail else None
        presell=sell.copy() if detail else None
        repair=0.
        # Mandatory exits take precedence over discretionary turnover.
        if qty.any():
            forced=np.where(cap<=0,sell,0)
            discretionary=sell-forced
            space=max(0,min(LIMIT,ANNUAL/52)*nav-forced.sum())
            # Split remaining budget to avoid selling more than can be reinvested.
            sb=min(discretionary.sum(),max(0,(space-forced.sum()-cash)/2))
            ix=np.flatnonzero(discretionary>0)
            ix=ix[np.argsort((w[ix]>0)+ranks[ix])]
            vol=discretionary[ix]
            sell=forced.copy()
            sell[ix]+=np.clip(sb-(vol.cumsum()-vol),0,vol)
            # Account for sector capacity before assigning scarce buy budget.
            remaining=np.maximum(0,np.maximum(budget,np.bincount(sec,w,minlength=n))*nav-np.bincount(sec,qty*px-sell,minlength=n))
            buy*=np.minimum(1,remaining/np.maximum(1e-12,np.bincount(sec,buy,minlength=n)))[sec]
            candidate=buy.copy()
            room=max(0,space-sb)
            ix=np.flatnonzero(buy>0)
            priority=4*head[ix]+2*(ref[ix]>0)+ranks[ix]
            ix=ix[np.argsort(-priority)]
            vol=buy[ix]
            buy[:]=0
            buy[ix]=np.clip(room-(vol.cumsum()-vol),0,vol)
            # Count actual surviving lines. Cancel excess new outside orders first.
            held=(qty*px-sell)>1e-7
            members=((ref>0)&(held|(buy>0))).sum()
            new=np.flatnonzero((ref==0)&~held&(buy>0))
            allowed=max(0,2*members//3-((ref==0)&held).sum())
            buy[new[np.argsort(-ranks[new])[allowed:]]]=0
            outside=((ref==0)&(held|(buy>0))).sum()
            need=max(0,(3*outside+1)//2-members)
            if need:
                candidates=np.flatnonzero((ref>0)&~held&(buy==0)&(candidate>=nav*.0002))
                restore=candidates[np.argsort(-ranks[candidates])[:need]]
                buy[restore]=candidate[restore]
                repair=buy[restore].sum()
            # Complete pending outside exits when all available member buys are insufficient.
            remain=(qty*px-sell>1e-7)|(buy>0)
            excess=((ref==0)&remain).sum()-2*((ref>0)&remain).sum()//3
            if excess>0:
                cut=np.flatnonzero(remain&(ref==0)&(w==0)&trad&~down)
                cut=cut[np.argsort(ranks[cut])[:excess]]
                repair+=(qty[cut]*px[cut]-sell[cut]).sum()
                sell[cut]=qty[cut]*px[cut]
        if detail:limdelta=buy-sell
        # Reserve frozen holdings in their industry before funding new buys.
        residual=np.maximum(0,np.maximum(budget,np.bincount(sec,w,minlength=n))*nav-np.bincount(sec,qty*px-sell,minlength=n))
        demand=np.bincount(sec,buy,minlength=n)
        buy*=np.minimum(1,np.divide(residual,demand,out=np.ones(n),where=demand>0))[sec]
        # Check surviving buys after sector and liquidity limits.
        held=qty*px-sell>1e-7
        members=((ref>0)&(held|(buy>0))).sum()
        new=np.flatnonzero((ref==0)&~held&(buy>0))
        allowed=max(0,2*members//3-((ref==0)&held).sum())
        buy[new[np.argsort(-ranks[new])[allowed:]]]=0
        adv=np.nan_to_num(p.adv[i])
        def part(x):return np.divide(x,adv,out=np.zeros_like(x),where=adv>0)
        def cost(x):return impact*(x*np.sqrt(np.maximum(0,part(x)))).sum()
        proceeds=cash+sell.sum()*(.999-sl)-cost(sell)
        buy*=min(1,max(0,proceeds)/(buy.sum()*(1.001+sl)+cost(buy))) if buy.sum() else 1
        fee=(buy.sum()+sell.sum())*.001;slip=(buy.sum()+sell.sum())*sl;imp=cost(sell)+cost(buy);cash+=sell.sum()-buy.sum()-fee-slip-imp
        if qty.any(): assert (buy.sum()+sell.sum())<=max(forced.sum(),ANNUAL/52*nav)+repair+.001
        before=qty.copy()
        assert (p.adv[i,buy>0]>5e7).all() and not buy[up].any() and not sell[down].any()
        qty+=np.divide(buy-sell,px,out=np.zeros_like(qty),where=px>0)
        qty[(sell>0)&(w==0)&(sell>=before*px-1e-7)]=0
        assert cash>-.01 and qty.min()>-1e-5 and abs(nav-fee-slip-imp-cash-qty@px)<.001,(d,cash,qty.min(),nav-fee-slip-imp-cash-qty@px)
        actual=qty*px/(cash+qty@px)
        targetsec=np.bincount(sec,w,minlength=n);actsec=np.bincount(sec,actual,minlength=n)
        fill=buy+sell
        tail=(ranks>0)&((ranks<=.1)|((ref>0)&(ir<=.1)))
        audit=dict(repair_orders=repair,target_share=(ref[w>0]>0).mean(),actual_share=(ref[actual>0]>0).mean(),tail=sell[tail].sum(),forced=sell[cap<=0].sum(),other_exit=sell[(cap<=0)&~tail].sum(),budget_limit=ANNUAL,q=Q)
        ub=(delta>0)&trad&up
        db=(delta<0)&trad&down
        if simple:
            stats=audit
            for direction,mask in [('up',ub),('down',db)]:
                for side,sign in [('buy',delta>0),('sell',delta<0)]:
                    selected=mask&sign
                    stats[f'{direction}_{side}_n']=selected.sum()
                    stats[f'{direction}_{side}_amt']=abs(delta[selected]).sum()
            blocked_stats.append(stats)
        if detail:
            ix=np.flatnonzero((before>0)|(w>0)|(qty>0))
            reasons=np.select([~trad,ub,db,abs(delta)>fill+1e-6],['no_quote','up','down','budget_or_turnover'],default='ok')
            orders.append(pd.DataFrame(dict(signal=d,execution=p.dates[i+1],code=p.stocks[ix],bucket=p.bucket[i,ix],adv_start=p.dates[i-19],target=w[ix],actual=actual[ix],active=(actual-ref)[ix],qty=qty[ix],price=px[ix],raw_open=p.raw[i+1,ix],rank_pct=ranks[ix],requested=delta[ix],filled=(buy-sell)[ix],commission=fill[ix]*.001,slippage=fill[ix]*sl,reason=reasons[ix],eligible_fill=(prebuy-presell)[ix],limited_fill=limdelta[ix],capital=nav,adv=adv[ix],pre_qty=before[ix],ref=ref[ix],minimum=floor[ix],member_pct=ir[ix],variance=v[ix],cap=cap[ix],head=head[ix],sector=sec[ix],participation=part(fill)[ix])))
        last=px
        for z in p.cl[i+1:end+1]:last=np.where(np.isfinite(z)&(z>0),z,last)
        writeoff=float((qty*last)[p.death<=nd].sum());qty[p.death<=nd]=0
        ret=(cash+qty@last)/start-1
        bench=p.index.loc[nd]/p.index.loc[d]-1
        rows.append((d,nd,start,nav,buy.sum(),sell.sum(),imp,abs(delta).sum(),(abs(delta)-fill).sum(),ub.sum(),abs(delta[ub]).sum(),db.sum(),abs(delta[db]).sum(),part(fill).max(),fill[adv<=0].sum(),(actual>1e-8).sum(),actual.sum(),tc,ret,bench,ret-bench,fee,slip,writeoff,(buy.sum()+sell.sum())/nav,int((w>1e-8).sum()),np.max(abs(targetsec-budget)),np.max(abs(actsec-budget)),cash))
        if True:
            exposure.extend((d,s,b,t,h) for s,b,t,h in zip(p.sectors,budget,targetsec,actsec))
    df=pd.DataFrame(rows,columns=['signal','end','start','open_nav','buy','sell','impact','requested','unfilled','up_n','up_amt','down_n','down_amt','max_part','unknown_adv','actual_n','invested','tc','net','index','active','fee','slippage','delist_writeoff','two_way_turnover','holdings','target_gap','actual_gap','cash'])
    if blocked_stats:df=pd.concat([df,pd.DataFrame(blocked_stats)],axis=1)
    return df,exposure,(qty,cash,last),orders







