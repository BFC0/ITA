from disclosure import disclose,labels as labels_method
from run import *
from importlib.metadata import version
from grid import weights
names={k:f'1 ∶ {weights[k]:g}' for k in losses}
names.update(P1='纯 L1',B0='纯 L2',VAL='验证选权',ridge64='Ridge')
books=EXEC_OUT/'books'
def summarize():
    ic=[];fits=[];weekly=[];metrics=[]
    for s in [0,4]:
        for y in years:
            g=pd.read_parquet(OUT/f'{y}-{s}-keys.parquet')
            for k in names:
                tag=f'{y}-{s}-{k}'
                m=read(ART/(tag+'.json'))
                assert m['boundaries']['train'][2]<m['boundaries']['val'][0] and m['boundaries']['val'][2]<m['boundaries']['test'][0]
                g['score']=np.load(OUT/(tag+'.npy'))
                if k!='ridge64':
                    t=max(m['trials'],key=lambda r:r['ic'])
                    assert t['h']==m['chosen']
                    fits.append(dict(loss=k,shift=s,year=y,trees=t['trees'],h=t['h'],features=len(m['features']),ic=t['ic'],device=m['gpu'],torch=m['torch'],alpha=m['alpha']))
                for (split,date),a in g.groupby(['split','trade_date']):
                    b=a.dropna(subset=['label'])
                    ic.append(dict(loss=k,shift=s,year=y,split=split,date=date,stocks=len(a),valid=len(b),rank_ic=b.label.rank().corr(b.score.rank()) if len(b)>1 else np.nan))
    pd.DataFrame(fits).to_csv(OUT/'fits.csv',index=False)
    q=pd.DataFrame(ic)
    q.to_csv(OUT/'weekly_ic.csv',index=False)
    test=q[q.split=='test']
    scores=pd.concat([v.groupby(['loss','shift','year']).rank_ic.agg(['mean','std','count']).reset_index() for v in (test,test.assign(year=0))])
    scores.to_csv(OUT/'prediction.csv',index=False)
    dates=None
    for file in sorted(books.glob('*-continuous-*.parquet')):
        if file.stem.endswith(tuple(map(str,years))):continue
        f=pd.read_parquet(file)
        perf=pd.read_csv(file.with_suffix('.csv'))
        info=perf.iloc[0][['loss','shift','sl','size','impact_coeff']].to_dict()
        f=f.assign(**info)
        assert np.allclose(f.fee,.001*(f.buy+f.sell)) and f.cash.min()>-.01
        assert set(f.method)=={'B','off','raw'}
        for method,a in f.groupby('method'):
            if dates is None:dates=a.signal.tolist()
            assert dates==a.signal.tolist()
            for yr,b in [(0,a),*a.groupby('year')]:
                mask=(perf.year==yr)&(perf.method==method)
                for field in ['gross','net','index']:
                    perf.loc[mask,field+'_annual']=(1+b[field]).prod()**(52/len(b))-1
                perf.loc[mask,'target_max']=b.target_gap.max()
            if info['sl']==1 and not info['impact_coeff']:
                for yr in years:
                    orders=pd.read_parquet(books/f'{file.stem}-{method}-{yr}.parquet')
                    assert orders.loc[orders.reason.isin(['up','down','no_quote']),'filled'].abs().sum()==0
                    assert np.allclose(orders.commission,.001*orders.filled.abs())
        weekly.append(f)
        metrics.append(perf)
    assert len(metrics)==84
    w=pd.concat(weekly,ignore_index=True)
    w.to_parquet(OUT/'weekly.parquet',index=False)
    r=pd.concat(metrics,ignore_index=True).merge(scores,on=['loss','shift','year'],validate='m:1')
    r.to_csv(OUT/'performance.csv',index=False)
    return r,scores,w

def report(r,scores,w):
    a=r.query('size==10 and impact_coeff==0 and sl==1')
    base=a.query('year==0 and shift==0').sort_values(['method','annual_excess'],ascending=[True,False])
    print(base[['loss','method','mean','annual','annual_excess','IR','MDD','turn','gap']].round(4).to_string(index=False))
    text="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>百分位 L1 与 L2 的权重比较</title>
<style>body{font:15px/1.65 'Microsoft YaHei',sans-serif;background:#f5f7fa;color:#162f42;max-width:1160px;margin:40px auto;padding:0 22px}section{overflow:auto}table{width:100%;border-collapse:collapse;background:white;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px 10px;border-bottom:1px solid #dae5ed}th{background:#15354b;color:white}tr:hover{background:#dcf6f2}td:first-child,th:first-child{text-align:left}h2,a,b{color:#00695c}h2{margin-top:34px}</style>
<a href="../../models/lgbm/pctmix/README.md">模型与复现</a>　/　<a href="performance.csv">完整绩效 CSV</a>　/　<a href="fits.csv">逐折参数</a>　/　<a href="weekly_ic.csv">周度 IC</a>
<h1>百分位 L1 与 L2 的权重比较</h1>"""
    text+=f"<p>ITA · 2023–2025 · {int(base.n.iloc[0])} 周 · 初始 1,000 万元 · 中证 500 全收益年化 {base.index_annual.iloc[0]:.2%}</p>"
    for method,g in base.groupby('method'):
        best=g[~g.loss.isin(['VAL','B0','P1'])].iloc[0];baseline=g[g.loss=='P12'].iloc[0]
        text+=f"<p><b>{labels_method[method]}</b>　{names[best.loss]} 在九档混合权重中测试期最高，费后年化超额 {best.annual_excess:.2%}，相对等权相差 {(best.annual_excess-baseline.annual_excess)*100:+.2f} 个百分点。</p>"
    labels=dict(loss='损失',method='组合',annual='年化',annual_excess='年化超额',mean='Rank IC',MDD='最大回撤',turn='年换手',held='持股数',gap='行业偏离峰值',unfilled='未成交',sl='滑点 bp',size='百万元',part='最高参与率',up='涨停禁买笔数',down='跌停禁卖笔数',TE='跟踪误差',shift='提前周数',year='信号年')
    def table(df):
        df=df.copy()
        if 'loss' in df:df.loss=df.loss.map(names)
        if 'method' in df:df.method=df.method.map(labels_method)
        for k in df:
            if k in 'annual annual_excess MDD gap unfilled part TE'.split() or isinstance(k,int):
                df[k]=df[k].map('{:.2%}'.format)
            if k in ('mean','IR','turn','held'):df[k]=df[k].map(('{:.4f}' if k=='mean' else '{:.2f}').format)
        return '<section>'+df.rename(columns=labels).to_html(index=False,border=0)+'</section>'
    t=a[a.year==0].pivot(index='loss',columns=['shift','method'],values='annual_excess')
    t=t.loc[losses+['VAL'],[(s,m) for s in [0,4] for m in ['B','off','raw']]]
    t.columns=['原版','原版无平滑','截图无平滑','平移原版','平移原版无平滑','平移截图无平滑']
    t.insert(0,'Rank IC',base.drop_duplicates('loss').set_index('loss').loc[t.index,'mean'])
    t.insert(0,'L1 ∶ L2',t.index.map(names))
    t.to_csv(OUT/'weights.csv',encoding='utf-8-sig')
    for k in t.columns[2:]:t[k]=t[k].map('{:.2%}'.format)
    t['Rank IC']=t['Rank IC'].map('{:.4f}'.format)
    text+='<h2>权重与费后年化超额</h2><p>固定 L1 系数为 1。混合损失为 |误差| + λ × 误差²。纯 L1 和纯 L2 沿用 LightGBM 内置目标。平移列将验证起点提前四周，测试期相同。<a href="weights.csv">权重表</a></p>'+table(t)
    picks=pd.read_csv(OUT/'chosen.csv')
    text+='<h2>逐折验证选权</h2><p>只在九档混合比例中按验证年周均 Rank IC 选取，每年冻结后供三套组合共用。测试期最优档仅用于描述。</p>'+table(picks[['year','shift','lambda_l2','validation_rank_ic']].rename(columns={'lambda_l2':'L2 系数','validation_rank_ic':'验证 Rank IC'}))
    from charts import sweep
    text+=sweep(a,names)
    text+='<p>按原始方式成交，无行业下限补仓预留。<a href="#industry">行业偏离特别披露</a>　<a href="paired.csv">同周差异检验</a></p><h2>主窗 · 扣除交易与基金费用</h2>'+table(base['loss method mean annual annual_excess IR TE MDD turn held gap'.split()])
    text+='<p>年化超额为策略和基准几何年化收益之差。IR 按周主动收益均值除以样本标准差再乘 √52。持股数取周平均，换手按买卖合计。原版沿用 B，截图版同时移除留仓奖励和二次换手惩罚，差异不能单独归因于平滑。</p>'
    text+=disclose(books,names)

    text+='<h2>各信号年与验证提前四周的年化超额</h2>'
    z=a.pivot(index=['loss','method'],columns=['shift','year'],values='annual_excess')
    z=z[[(0,y) for y in years]+[(0,0),(4,0)]]
    z.columns=[*years,'主窗','提前四周']
    for k in z.columns[-2:]:z[k]=z[k].map('{:.2%}'.format)
    text+=table(z.reset_index())
    text+='<h2>同周预测 · 测试年 Rank IC</h2>'+table(scores.query('shift==0').pivot(index='loss',columns='year',values='mean').rename(columns={0:'全期'}).apply(lambda c:c.map('{:.4f}'.format)).reset_index().rename(columns=str))
    text+='<h2>单边滑点敏感性</h2>'+table(r.query('shift==0 and year==0 and impact_coeff==0').sort_values(['loss','method','sl'])['loss method sl annual_excess IR MDD turn unfilled up down'.split()])
    text+='<h2>容量情景 · 另加平方根冲击</h2>'+table(r.query('shift==0 and year==0 and impact_coeff>0').sort_values(['loss','method','size'])['loss method size part unfilled annual_excess IR MDD'.split()])
    text+='<p>双边各收成交额的 0.1%，基准滑点单边 1 bp，管理和托管合计年化 0.9%，未另计印花税。简单涨跌停仅用于成交模拟，规则未经事实核验。月内调样、行业历史生效日和实际容量待核验。缺正式无风险利率与 FF3，夏普仅作零利率情景。测试年份已在历史研究中使用，排名只描述本次回测。</p></html>'
    (OUT/'report.html').write_text(text,encoding='utf8')
if __name__=='__main__':report(*summarize())





