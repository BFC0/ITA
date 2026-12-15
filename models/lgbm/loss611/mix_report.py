from mix_eval import *
import plotly.express as px
from scipy.stats import norm
books=dest/'directional5/books'
names={'L02':'MAE','L01':'MSE','B0':'百分位 L2','mix01':'L1 + 0.1 L2','mix03':'L1 + 0.3 L2','mix1':'L1 + L2','mix3':'L1 + 3 L2','mix10':'L1 + 10 L2','chosen':'验证选权'}
losses=list(names)
w=pd.concat([pd.read_csv(f'ic-{k}-{s}.csv') for k in losses for s in (0,4)])
assert w.groupby(['loss','shift']).size().nunique()==1
t=rep.summarize(w,['loss','shift'])
t.to_csv('prediction.csv',index=False)
rep.summarize(w,['loss','shift','year']).to_csv('annual-ic.csv',index=False)
a=t.groupby('loss')[['rankIC','IC','direction','top','spread','mae','rmse']].mean().loc[losses]
files=[p for p in books.glob('*.csv') if p.stem.split('-')[-1] in ('0','0.001')]
frames=[]
for p in files:
    x=pd.read_csv(p);r=pd.read_parquet(p.with_suffix('.parquet'))
    assert np.allclose(r.fee,(r.buy+r.sell)*.001) and r.cash.min()>-.01
    x['target_gap']=[r.loc[(r.method==m)&((r.year==y)|(y==0)),'target_gap'].max() for m,y in zip(x.method,x.year)]
    frames.append(x)
d=pd.concat(frames)
d['risk_ok']=(d.gap<=.05)&(d.target_gap<=.05)&(d.invested>=.95)
d.to_csv('performance.csv',index=False)
u=d.query("year==0 and stage=='continuous' and sl==1 and impact_coeff==0")
assert len(u)==54 and u.n.eq(153).all()
b=u.groupby(['method','loss'])[['annual_excess','IR','MDD','turn','invested','unfilled']].mean()
b['worst_gap']=u.groupby(['method','loss']).gap.max()
b['both_pass']=u.groupby(['method','loss']).risk_ok.all()
b.to_csv('strategy.csv')
a=a.join(b.loc['B'][['annual_excess','IR','MDD','both_pass']])
a.to_csv('overview.csv')
print(a.round(5).to_string())
print(b.reset_index().query("loss in ['mix1','chosen']").round(4).to_string(index=False))
trials=[]
for s in [0,4]:
    for y in years:
        for k in grid:
            meta=read(art/f'{y}-{s}-{k}.json')
            trials.append(dict(year=y,shift=s,weight=meta['lambda_l2'],validation=meta['ic'],trees=meta['trees'],selected=meta['lambda_l2']==read(art/f'{y}-{s}-chosen.json')['lambda_l2']))
tr=pd.DataFrame(trials);tr.to_csv('trials.csv',index=False)
assert tr.selected.sum()==6
print(tr[tr.selected])
z=pd.concat([pd.read_parquet(books/f'{k}-{s}-continuous-1-10-0.parquet').assign(loss=k,shift=s) for k in losses for s in [0,4]])
z.to_parquet('weekly.parquet',index=False)
stats=[]
for ref in controls:
    for metric,df in [('Rank IC',w),('净收益',z[z.method=='B'])]:
        for s in [0,4]:
            y=df[df['shift']==s].pivot(index='signal',columns='loss',values='rankIC' if metric=='Rank IC' else 'fund')
            for name in ['mix1','chosen']:
                v=(y[name]-y[ref]).values
                n=len(v);e0=v-v.mean()
                se=np.sqrt(e0@e0+2*sum((1-j/5)*e0[:-j]@e0[j:] for j in range(1,5)))/n
                stats.append([ref,name,metric,s,n,v.mean(),v.mean()-1.96*se,v.mean()+1.96*se,norm.sf(abs(v.mean()/se))*2])
stt=pd.DataFrame(stats,columns=['ref','loss','metric','shift','n','difference','low','high','p'])
stt['adjusted']=(stt.p*len(stt)).clip(upper=1);stt.to_csv('tests.csv',index=False)
print(stt.query("loss=='mix1'").round(5).to_string(index=False))
def tab(df):return df.rename(index=names).round(5).to_html()
html="""<!doctype html><meta charset=utf-8><title>ITA · L1 + L2</title><style>body{font:16px/1.6 system-ui;color:#183446;max-width:1200px;margin:36px auto}td,th{padding:6px 11px;border:0;text-align:right}table{font-size:14px;border-collapse:collapse;border:0;width:100%}tr:nth-child(even){background:#eaf5f6}a,h2{color:#086e72}</style>
<h1>L1 + L2 · GPU 周频对照</h1>
<p>2023–2025 年全市场 A 股，6/1/1 滚动。主窗和提前四周复测等权展示，共同测试年份。两窗均从头拟合。标签为周超额收益除以当折训练标准差。混合目标为 |误差| + λ × 误差²，梯度除以 1 + 2λ，单位对角近似曲率，零误差取零次梯度。λ 按验证周均 Rank IC 选取。等权指 λ=1。单项采用上一轮核验的 LightGBM 原生损失预测。</p>
<p>组合按历史推荐 B，双边各 10 bp 佣金，滑点各 1 bp，基金年费情景 0.9%。初始 1000 万元，跨年连续持仓，H00905 为基准。全部采用 12 月 14 日简单涨跌停规则，简单涨停禁买可卖，简单跌停禁卖可买，强制退出也受限，未经事实核验。行业与月内调样有数据限制，夏普按零利率情景，缺正式 FF3。历史研究仅作比较。</p>
<p><a href="prediction.csv">预测</a> · <a href="annual-ic.csv">年度</a> · <a href="performance.csv">组合、滑点与容量</a> · <a href="tests.csv">配对 HAC 检验</a> · <a href="trials.csv">验证记录</a></p>
<h2>预测与原优化器</h2><p>收益和回撤按小数列示。top 为头部十分位周均标签收益。both_pass 要求两窗投资率各不低于 95%，目标和实际行业偏离各不超过 5 个百分点（含边界）。</p>"""+tab(a)
for s in [0,4]:
    r=z[(z.method=='B')&(z['shift']==s)&z.loss.isin(controls+['mix1','chosen'])].copy()
    r['日期']=pd.to_datetime(r.end.astype(str));r['模型']=r.loss.map(names)
    chart=px.line(r,x='日期',y='fund_nav',color='模型',title=('主窗' if not s else '提前四周复测')+' · 费后净值')
    html+=chart.to_html(full_html=False,include_plotlyjs=s==0)
for method,title in [('formula','截图目标函数，保留平滑'),('raw','截图目标函数，关闭平滑')]:html+='<h2>'+title+'</h2>'+tab(b.loc[method].loc[losses])
html+='<h2>验证期选权</h2>'+tab(tr[tr.selected])+'<h2>相对单项损失的配对差异</h2><p>周差值及 HAC 滞后 4 周的 95% 区间，adjusted 为 24 项比较的 Bonferroni 校正。shift=4 表示验证提前四周。</p>'+tab(stt.replace(names))
Path('report.html').write_text(html,encoding='utf8')
paths=[*art.glob('*.txt'),*art.glob('*-mix*.json'),*art.glob('*-chosen.json'),*dest.glob('*.npy'),*dest.glob('*.csv'),*dest.glob('*.parquet'),*Path(__file__).parent.glob('mix*.py'),dest/'inputs.json',dest/'report.html']
(art/'manifest.json').write_text(json.dumps(dict(model='loss611',version='20261214-l1l2',gpu='RTX 5060 Laptop OpenCL',baseline=hashfile(old/'manifest.json'),simple_limits=read(dest.parent/'combined-data-20261205/simple_limits.json')['sha256'],hashes={str(p.relative_to(ROOT)):hashfile(p) for p in paths}),indent=2))


