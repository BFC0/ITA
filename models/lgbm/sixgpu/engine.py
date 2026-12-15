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
def allocate(alpha,ref,prior,var,cap,group,budget,tc):
    lower=np.minimum(prior,cap) if HARD else np.zeros_like(cap)
    if HARD:
        lower=np.where(LOCK,lower,0.)
        avail=np.maximum(0,budget)
        lower*=np.minimum(1,avail/np.maximum(1.e-12,np.bincount(group,lower,minlength=len(budget))))[group]
    args=(alpha,ref,prior,var,cap,group,budget,tc,GAMMA,Q,lower)
    w=solve(*args)
    dest=np.minimum(budget,np.bincount(group,cap,minlength=len(budget)))
    if np.max(abs(np.bincount(group,w,minlength=len(budget))-dest))>5e-7:
        from precise import solve as refine
        w=refine(*args)
    return w
from solver import solve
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
        raw=duckdb.sql(f"select trade_date,stock_code,open_price,trade_status,volume from '{(db/'eod_prices.parquet').as_posix()}' where trade_date between '20220101' and '20260116' order by trade_date,stock_code").pl()
        assert raw.select('stock_code','trade_date').equals(a.select('stock_code','trade_date'))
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
        cap=np.where(ranks>.1,np.minimum(CAP,np.nan_to_num(self.adv[i])*.05/BUDGET),0)
        cap=np.maximum(0,cap)
        head=(ranks>=.9);eligible=ranks>0
        count=np.maximum(1,np.bincount(sec,eligible.astype(float),minlength=ng))
        headmin=np.minimum(budget,np.minimum(budget*2*np.bincount(sec,head.astype(float),minlength=ng)/count,np.bincount(sec,cap*head,minlength=ng)))
        return i,end,sec,budget,ref,alpha,np.nan_to_num(self.v[i],nan=.005),cap,head,headmin,ranks
def simulate(p,periods,tc,detail=False,state=None,sl=.0001,impact=0):
    qty,cash,last=(np.zeros(p.n),float(BUDGET),np.zeros(p.n)) if state is None else state
    rows=[];exposure=[];orders=[];blocked_stats=[]
    for d,nd,ctx in periods:
        i,end,sec,budget,ref,a,v,cap,head,headmin,ranks=ctx
        mark=np.where(np.isfinite(p.cl[i]),p.cl[i],last)
        start=cash+qty@mark;prior=qty*mark/start
        global LOCK
        LOCK=(prior>0)&(ranks>=1-BUF)
        if BUF and not HARD:a=a+LOCK*BON
        if MODE=='buffer':
            a=a+((prior>0)&(ranks>=.8))*.0022
        if MODE=='gate':
            tc=max(tc,.00135)
        w=allocate(a,ref,prior,v,cap,sec,budget,tc)
        n=len(budget);headsum=np.bincount(sec,w*head,minlength=n)
        fix=headsum+1e-9<headmin
        if fix.any():
            groups=sec+n*head.astype(int)
            bw=np.r_[budget-headmin,headmin]
            alt=allocate(a,ref,prior,v,cap,groups,bw,tc)
            w=np.where(fix[sec],alt,w)
        assert not (w[ranks<=.1]>1e-8).any()
        assert np.all(np.bincount(sec,w*head,minlength=n)>=headmin-1e-6)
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
        # Mandatory exits take precedence over discretionary turnover.
        if qty.any():
            forced=np.where(cap<=0,sell,0)
            discretionary=sell-forced
            space=max(0,min(LIMIT,ANNUAL/52)*nav-forced.sum())
            scale=min(1,space/max(1e-9,buy.sum()+discretionary.sum()))
            if MODE=='batch':scale=min(scale,.2)
            # Reserve essential buys after mandatory exits if proportional fills
            # would leave an industry below its permitted weight.
            held=np.bincount(sec,qty*px-forced,minlength=n)
            demand=np.bincount(sec,buy,minlength=n)
            sells=np.bincount(sec,discretionary,minlength=n)
            floor=nav*np.maximum(0,budget-.05)
            reserve=np.zeros_like(buy)
            if np.any(held+scale*(demand-sells)<floor-1e-6):
                required=np.maximum(0,floor-held)
                reserve=buy*np.clip(required/np.maximum(1e-9,demand),0,1)[sec]
                if reserve.sum()>space+1e-5:
                    reserve*=space/reserve.sum()
                scale=np.clip((space-reserve.sum())/max(1e-9,(buy-reserve).sum()+discretionary.sum()),0,1)
            buy=reserve+(buy-reserve)*scale
            sell=forced+discretionary*scale
        if detail:limdelta=buy-sell
        # Reserve frozen holdings in their industry before funding new buys.
        residual=np.maximum(0,budget*nav-np.bincount(sec,qty*px-sell,minlength=n))
        demand=np.bincount(sec,buy,minlength=n)
        buy*=np.minimum(1,np.divide(residual,demand,out=np.ones(n),where=demand>0))[sec]
        adv=np.nan_to_num(p.adv[i])
        def part(x):return np.divide(x,adv,out=np.zeros_like(x),where=adv>0)
        def cost(x):return impact*(x*np.sqrt(np.maximum(0,part(x)))).sum()
        proceeds=cash+sell.sum()*(.999-sl)-cost(sell)
        buy*=min(1,max(0,proceeds)/(buy.sum()*(1.001+sl)+cost(buy))) if buy.sum() else 1
        fee=(buy.sum()+sell.sum())*.001;slip=(buy.sum()+sell.sum())*sl;imp=cost(sell)+cost(buy);cash+=sell.sum()-buy.sum()-fee-slip-imp
        before=qty.copy()
        qty+=np.divide(buy-sell,px,out=np.zeros_like(qty),where=px>0)
        assert cash>-.01 and qty.min()>-1e-5 and abs(nav-fee-slip-imp-cash-qty@px)<.001,(d,cash,qty.min(),nav-fee-slip-imp-cash-qty@px)
        actual=qty*px/(cash+qty@px)
        targetsec=np.bincount(sec,w,minlength=n);actsec=np.bincount(sec,actual,minlength=n)
        fill=buy+sell
        ub=(delta>0)&trad&up
        db=(delta<0)&trad&down
        if simple:
            stats={}
            for direction,mask in [('up',ub),('down',db)]:
                for side,sign in [('buy',delta>0),('sell',delta<0)]:
                    selected=mask&sign
                    stats[f'{direction}_{side}_n']=selected.sum()
                    stats[f'{direction}_{side}_amt']=abs(delta[selected]).sum()
            blocked_stats.append(stats)
        if detail:
            ix=np.flatnonzero((before>0)|(w>0)|(qty>0))
            reasons=np.select([~trad,ub,db,abs(delta)>fill+1e-6],['no_quote','up','down','budget_or_turnover'],default='ok')
            orders.append(pd.DataFrame(dict(signal=d,execution=p.dates[i+1],code=p.stocks[ix],target=w[ix],actual=actual[ix],active=(actual-ref)[ix],qty=qty[ix],price=px[ix],raw_open=p.raw[i+1,ix],rank_pct=ranks[ix],requested=delta[ix],filled=(buy-sell)[ix],commission=fill[ix]*.001,slippage=fill[ix]*sl,reason=reasons[ix],eligible_fill=(prebuy-presell)[ix],limited_fill=limdelta[ix],capital=nav,adv=adv[ix],pre_qty=before[ix],ref=ref[ix],head_min=headmin[sec[ix]],head_actual=headsum[sec[ix]],cap=cap[ix],head=head[ix],sector=sec[ix],participation=part(fill)[ix])))
        last=px
        for z in p.cl[i+1:end+1]:last=np.where(np.isfinite(z)&(z>0),z,last)
        writeoff=float((qty*last)[p.death<=nd].sum());qty[p.death<=nd]=0
        ret=(cash+qty@last)/start-1
        bench=p.index.loc[nd]/p.index.loc[d]-1
        rows.append((d,nd,start,nav,buy.sum(),sell.sum(),imp,abs(delta).sum(),(abs(delta)-fill).sum(),ub.sum(),abs(delta[ub]).sum(),db.sum(),abs(delta[db]).sum(),part(fill).max(),fill[adv<=0].sum(),(actual>1e-8).sum(),actual.sum(),tc,ret,bench,ret-bench,fee,slip,writeoff,(buy.sum()+sell.sum())/nav,int((w>1e-8).sum()),np.max(abs(targetsec-budget)),np.max(abs(actsec-budget)),cash))
        if detail:
            exposure.extend((d,s,b,t,h) for s,b,t,h in zip(p.sectors,budget,targetsec,actsec))
    df=pd.DataFrame(rows,columns=['signal','end','start','open_nav','buy','sell','impact','requested','unfilled','up_n','up_amt','down_n','down_amt','max_part','unknown_adv','actual_n','invested','tc','net','index','active','fee','slippage','delist_writeoff','two_way_turnover','holdings','target_gap','actual_gap','cash'])
    if blocked_stats:df=pd.concat([df,pd.DataFrame(blocked_stats)],axis=1)
    return df,exposure,(qty,cash,last),orders




