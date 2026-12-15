from disclosure import disclose,labels as labels_method
from run import *
from importlib.metadata import version
from grid import weights,extra
names={k:f'1 ∶ {weights[k]:g}' for k in sorted(weights,key=weights.get)}
names.update(P1='纯 L1',B0='纯 L2',**extra,VAL='原九档验证选权',V15='十五档验证选权',ridge64='Ridge')
books=EXEC_OUT/'books'
def summarize():
    import duckdb
    glob=(books/'*-*-20??.parquet').as_posix()
    rounding=duckdb.sql(f"""select filename,signal,code,reason,filled,commission,pre_qty from read_parquet('{glob}',filename=true) where reason in ('up','down','no_quote') and (filled<>0 or commission<>0)""").df()
    assert (rounding.filled.abs()<1e-8).all() and (rounding.commission.abs()<1e-11).all()
    assert (rounding.pre_qty.abs()<1e-8).all()
    rounding.to_csv(OUT/'rounding.csv',index=False)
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
        assert set(f.method)==set(labels_method)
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
                    assert orders.loc[orders.reason.isin(['up','down','no_quote']),'filled'].abs().sum()<1e-8
                    assert np.allclose(orders.commission,.001*orders.filled.abs())
        weekly.append(f)
        metrics.append(perf)
    assert len(metrics)==175
    w=pd.concat(weekly,ignore_index=True)
    w.to_parquet(OUT/'weekly.parquet',index=False)
    r=pd.concat(metrics,ignore_index=True).merge(scores,on=['loss','shift','year'],validate='m:1')
    r.to_csv(OUT/'performance.csv',index=False)
    return r,scores,w

def report(r,scores,w):
    a=r.query('size==10 and impact_coeff==0 and sl==1')
    base=a.query('year==0 and shift==0').sort_values(['method','annual_excess'],ascending=[True,False])
    print(base[['loss','method','mean','annual','annual_excess','IR','MDD','turn','gap']].round(4).to_string(index=False))
    text="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>百分位混合权重与截图优化器平滑测试</title>
<style>body{font:15px/1.65 'Microsoft YaHei',sans-serif;background:#f5f7fa;color:#162f42;max-width:1160px;margin:40px auto;padding:0 22px}section{overflow:auto}table{width:100%;border-collapse:collapse;background:white;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px 10px;border-bottom:1px solid #dae5ed}th{background:#15354b;color:white}tr:hover{background:#dcf6f2}td:first-child,th:first-child{text-align:left}h2,a,b{color:#00695c}h2{margin-top:34px}</style>
<a href="../../models/lgbm/finegpu/README.md">模型与复现</a>　/　<a href="performance.csv">完整绩效 CSV</a>　/　<a href="fits.csv">逐折参数</a>　/　<a href="weekly_ic.csv">周度 IC</a>
<h1>百分位混合权重与截图优化器平滑测试</h1>"""
    text+=f"<p>ITA · 2023–2025 · {int(base.n.iloc[0])} 周 · 初始 1,000 万元 · 中证 500 全收益年化 {base.index_annual.iloc[0]:.2%}</p>"
    text+='<p>截图年度平滑沿用推荐设置，2023 年两周均值、2024 年指数平滑 α=0.30、2025 年原始信号。截图固定两周在三年都取两周均值。两者与截图无平滑版共用预测、成本和风险参数，保留原始撮合。</p>'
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
    cols=list(labels_method)
    t=t.loc[list(names),[(s,m) for s in [0,4] for m in cols]]
    t.columns=[prefix+labels_method[m] for prefix in ['','平移'] for m in cols]
    t.insert(0,'Rank IC',base.drop_duplicates('loss').set_index('loss').loc[t.index,'mean'])
    t.insert(0,'模型',t.index.map(names))
    t.to_csv(OUT/'weights.csv',encoding='utf-8-sig')
    changes=t[['模型','截图无平滑','截图年度平滑','截图固定两周']].copy()
    for prefix in ['','平移']:
        for mode in ['年度平滑','固定两周']:
            changes[prefix+mode+'变化']=(t[prefix+'截图'+mode]-t[prefix+'截图无平滑'])*100
    changes.to_csv(OUT/'effects.csv',encoding='utf-8-sig')
    for k in changes.columns[1:]:
        changes[k]=changes[k].map(('{:+.2f}' if '变化' in k else '{:.2%}').format)
    for k in t.columns[2:]:t[k]=t[k].map('{:.2%}'.format)
    t['Rank IC']=t['Rank IC'].map('{:.4f}'.format)
    focus=[k for k in weights if 10<=weights[k]<=100]
    focus=sorted(focus,key=weights.get)
    text+='<h2>1 ∶ 10 至 1 ∶ 100 的费后年化超额</h2><p>比例为 L1 ∶ L2，固定 L1 系数为 1。以纯 L2 作参照。<a href="weights.csv">下载全表</a></p>'+table(t.loc[focus+['B0']].iloc[:,:7])
    from charts import sweep
    text+=sweep(a,names,focus)
    text+='<h2>所有模型的截图优化器平滑对照</h2><p>变化为加入平滑后减去截图无平滑，单位为百分点。平移复测将验证起点提前四周，重新训练后在相同测试期比较。<a href="effects.csv">下载差异表</a></p>'+table(changes)
    text+='<h2>五种组合 · 主窗</h2>'+table(t.iloc[:,:7])+'<h2>五种组合 · 平移复测</h2>'+table(t.iloc[:,[0,7,8,9,10,11]])
    picks=pd.read_csv(OUT/'chosen.csv')
    text+='<h2>逐折验证选权</h2><p>十五档混合比例按验证年周均 Rank IC 选择。原九档结果作为对照，纯 L1 和纯 L2 未参与选权。测试期最优档仅用于描述。</p>'+table(picks[['year','shift','lambda_l2','validation_rank_ic']].rename(columns={'lambda_l2':'L2 系数','validation_rank_ic':'验证 Rank IC'}))
    text+='<p>按原始方式成交，无行业下限补仓预留。全情景有 10 笔受阻订单含浮点尾差，最大约 1.06 × 10⁻¹⁰ 元，按 10⁻⁸ 元容差核验，保留原账。<a href="rounding.csv">尾差明细</a>　<a href="#industry">行业偏离特别披露</a>　<a href="paired.csv">同周差异检验</a></p><h2>主窗 · 扣除交易与基金费用</h2>'+table(base['loss method mean annual annual_excess IR TE MDD turn held gap'.split()])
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





