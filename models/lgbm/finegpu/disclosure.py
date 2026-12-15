from portfolio import *
labels={'B':'原版','off':'原版无平滑','raw':'截图无平滑','formula':'截图年度平滑','m2all':'截图固定两周'}
def disclose(books,names):
    rows=[]
    sectors=panel().sectors
    for f in sorted(books.glob('*-continuous-*-20??.csv')):
        tag,method,year=f.stem.rsplit('-',2)
        k,s,_,sl,size,impact=tag.split('-')
        x=pd.read_csv(f)
        assert x[['benchmark','target','actual']].notna().all().all()
        mask=((x.actual-x.benchmark).abs()>.05)|((x.target-x.benchmark).abs()>.05)
        if not mask.any():continue
        orders=pd.read_parquet(f.with_suffix('.parquet'))
        for r in x[mask].itertuples():
            day=orders[orders.signal.astype(int)==r.signal]
            o=day[day.sector==sectors.index(r.industry)]
            assert abs(o.actual.sum()-r.actual)<1e-7
            reasons=[]
            if abs(r.target-r.benchmark)>.05:reasons.append('行业可配置容量不足')
            for a,b,name in [('requested','eligible_fill','无报价或涨跌停'),('eligible_fill','limited_fill','换手约束'),('limited_fill','filled','行业预算或现金')]:
                diff=(o[b]-o[a]).sum()
                if abs(diff)>1:
                    reasons.append(f'{name} {diff/10000:+.2f} 万元')
            rows.append(dict(损失=names[k],组合=labels[method],信号日=r.signal,成交日=day.execution.iloc[0],行业=r.industry,组合权重=r.actual,基准权重=r.benchmark,偏离=r.actual-r.benchmark,目标权重=r.target,目标偏离=r.target-r.benchmark,原因='，'.join(reasons) or '成交费用引起权重变化',窗口='主窗' if s=='0' else '提前四周',滑点bp=sl,资金百万元=size,冲击系数=impact))
    if not rows:
        (OUT/'disclosure.csv').write_text('损失,组合,信号日,成交日,行业,组合权重,基准权重,偏离,目标权重,目标偏离,原因,窗口,滑点bp,资金百万元,冲击系数\n',encoding='utf-8-sig')
        return '<h2 id="industry">行业偏离特别披露</h2><p>全部情景均未超过 ±5 个百分点。</p>'
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'disclosure.csv',index=False,encoding='utf-8-sig')
    for col in ['组合权重','基准权重','目标权重','偏离','目标偏离']:
        z[col]=z[col].map(('{:+.3%}' if '偏离' in col else '{:.3%}').format)
    return '<h2 id="industry">行业偏离特别披露</h2><p>以成交后持仓为准，目标和实际分别检查。仅披露绝对偏离超过 5 个百分点的记录。金额为该行业各撮合步骤对净买入的影响。<a href="disclosure.csv">下载明细</a></p><section>'+z.to_html(index=False,border=0)+'</section>'
