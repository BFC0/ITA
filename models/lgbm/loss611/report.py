from queue_runs import *
from scipy.stats import spearmanr,norm,kendalltau
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
import plotly.express as px
import plotly.io as pio
from plotly.offline import get_plotlyjs
def predictions(loss,s):
    name=OUT/f'ic-{loss}-{s}.csv'
    if name.exists():return pd.read_csv(name)
    rows=[]
    for y in years:
        tag=f'{y}-{s}'
        rec=read(ART/f'{tag}-{loss}.json')
        f=pd.read_parquet(OUT/f'{tag}-keys.parquet')
        f['score']=np.load(OUT/f'{tag}-{loss}.npy')
        f=f[f.label.notna()].copy()
        f['pred']=rec['slope']*f.score+rec['intercept']
        cut=f[f.split=='val'].groupby('trade_date').label.std().median()
        for d,g in f[f.split=='test'].groupby('trade_date'):
            x,r,p=[g[k].values for k in ('score','label','pred')]
            q=(rankdata(x,method='ordinal')-.5)/len(x)
            ret=np.bincount((10*q).astype(int),r)/np.bincount((10*q).astype(int))
            err=p-r
            truth=r>0
            rows.append(dict(loss=loss,shift=s,year=y,signal=d,n=len(r),rankIC=spearmanr(x,r).statistic,IC=np.corrcoef(x,r)[0,1],
                mse=np.mean(err**2),mae=np.abs(err).mean(),direction=(truth==(p>0)).mean(),
                auc=roc_auc_score(truth,x) if np.any(truth) and not np.all(truth) else np.nan,balanced=balanced_accuracy_score(truth,p>0),
                pair=(1+kendalltau(x,r).statistic)/2,top=ret[-1],spread=ret[-1]-ret[0],hit=(r[q>=.9]>0).mean(),
                monotone=spearmanr(np.arange(10),ret).statistic,high=np.std(r,ddof=1)>cut,slope=rec['slope'],**{f'q{i+1}':a for i,a in enumerate(ret)}))
    a=pd.DataFrame(rows);a.to_csv(name,index=False);return a
def summarize(f,keys):
    g=f.groupby(keys)
    a=g.mean(numeric_only=True)
    for k in ['IC','rankIC']:a[k+'IR']=a[k]/g[k].std()
    a['weeks']=g.size();a['rmse']=np.sqrt(a.mse)
    return a.reset_index()
def inference(data,metric,group):
    rows=[]
    rng=np.random.default_rng(42)
    for keys,g in data.groupby(group):
        z=g.pivot(index='signal',columns='loss' if metric=='rankIC' else 'method',values=metric)
        ref='B0' if metric=='rankIC' else 'B'
        if ref not in z:continue
        for col in z:
            if col==ref:continue
            v=(z[col]-z[ref]).dropna().values
            n=len(v);u=v-v.mean()
            if n<15:continue
            for lag,k in [(2,4),(4,8),(8,13)]:
                var=u@u+2*sum((1-j/(lag+1))*(u[:-j]@u[j:]) for j in range(1,lag+1))
                se=np.sqrt(max(var,0))/n
                ix=((rng.integers(n,size=(10000,(n+k-1)//k,1))+np.arange(k))%n).reshape(10000,-1)[:,:n]
                lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
                rows.append(dict(**dict(zip(group,keys if isinstance(keys,tuple) else [keys])),name=col,ref=ref,lag=lag,block=k,mean=v.mean(),se=se,p=2*norm.sf(abs(v.mean()/se)) if se else np.nan,lower=lo,upper=hi))
    a=pd.DataFrame(rows)
    if len(a):a['bonferroni']=(a.p*a.groupby('lag').p.transform('count')).clip(upper=1)
    return a
def report():
    files=list((EXEC_OUT/'books').glob('*-[04]-*-*.csv'))
    files=[p for p in files if p.stem.split('-')[-1] in ('0','0.001','tuned')]
    paths=[p for p in files if p.name.endswith('-1-10-0.csv')]
    if not any('-continuous-' in p.name for p in paths):
        raise FileNotFoundError(f"缺少连续账户基准结果 {EXEC_OUT/'books'}/<loss>-<shift>-continuous-1-10-0.csv")
    for p in paths:
        if not p.with_suffix('.parquet').is_file():
            raise FileNotFoundError(p.with_suffix('.parquet'))
    available={(p.name.split('-')[0],int(p.name.split('-')[1])) for p in paths if '-continuous-' in p.name}
    frames=[predictions(loss,s) for loss in tasks for s in [0,4] if (loss,s) in available and ready(loss,s)]
    w=pd.concat(frames);w.signal=w.signal.astype(str)
    w.to_csv(EXEC_OUT/'ic-weekly.csv',index=False)
    summary=summarize(w,['loss','shift'])
    summary.to_csv(EXEC_OUT/'prediction.csv',index=False)
    for k in ['year','high']:summarize(w,['loss','shift',k]).to_csv(EXEC_OUT/f'prediction-{k}.csv',index=False)
    inference(w,'rankIC',['shift']).to_csv(EXEC_OUT/'ic-tests.csv',index=False)
    results=pd.concat([pd.read_csv(p) for p in files])
    results['risk_ok']=(results.gap<=.03000001)&(results.invested>=.95)
    results.to_csv(EXEC_OUT/'performance.csv',index=False)
    books=pd.concat([pd.read_parquet(p.with_suffix('.parquet')).assign(loss=p.name.split('-')[0],shift=int(p.name.split('-')[1]),stage=p.name.split('-')[2]) for p in paths])
    books.to_parquet(EXEC_OUT/'weekly.parquet',index=False)
    inference(books,'fund',['loss','shift','stage']).to_csv(EXEC_OUT/'portfolio-tests.csv',index=False)
    main=results.query('year==0 and sl==1 and size==10 and impact_coeff==0 and stage=="continuous" and not tuned')
    charts=[]
    for s in [0,4]:
        t=summary.query('shift==@s').sort_values('rankIC',ascending=False)
        z=main.query('shift==@s').pivot(index='loss',columns='method',values='annual_excess')
        if z.empty:continue
        tab=t.set_index('loss')[['rankIC','rankICIR','IC','direction','auc','top','spread','rmse','weeks']].join(z)
        charts.append('<h2>'+('主窗' if s==0 else '验证起点提前四周')+'</h2>'+tab.round(5).to_html())
        charts.append(px.imshow(z,text_auto='.2%',color_continuous_scale='Teal',title='费后年化超额').to_html(include_plotlyjs=False,full_html=False))
        b=books.query('shift==@s and stage=="continuous"').copy()
        b['date']=pd.to_datetime(b.signal.astype(str));b['series']=b.loss+' / '+b.method
        for k,label in [('fund_nav','费后净值'),('drawdown','回撤')]:
            chart=px.line(b,x='date',y=k,color='series',title=label)
            chart.update_traces(visible='legendonly',selector=lambda tr:not tr.name.startswith('B0 /'))
            charts.append(chart.to_html(include_plotlyjs=False,full_html=False))
    for tuned in (False,True):
        q=results[(results.tuned==tuned)&(results.stage=='continuous')&(results.year==0)&(results.sl==1)&(results.impact_coeff==0)]
        if len(q):
            charts.append('<h2>'+('独立调优' if tuned else '固定推荐')+' · 连续账户风险核对</h2><p>risk_ok 检查实际行业偏离峰值不超过 3% 且平均投资率至少 95%。False 仅供研究对照。</p>')
            charts.append(q[['loss','shift','method','annual_excess','IR','MDD','turn','gap','invested','risk_ok']].sort_values(['shift','loss','method']).round(5).to_html(index=False))
    (EXEC_OUT/'plots.js').write_text(get_plotlyjs(),encoding='utf8')
    legacy=EXEC_OUT==OUT
    rule='历史复现 · 开盘跳幅 4.5% 代理' if legacy else '简单涨跌停模拟（未经事实核验）· 简单涨停禁买、简单跌停禁卖'
    docs=os.path.relpath(ROOT/'models/lgbm/loss611/README.md',EXEC_OUT).replace(os.sep,'/')
    html="""<!doctype html><meta charset=utf-8><script src="plots.js"></script><style>body{max-width:1250px;margin:40px auto;font:16px system-ui;color:#14324a}table{font:14px monospace;width:100%;border-collapse:collapse}th,td{border:0;padding:7px;text-align:right}tr:nth-child(odd){background:#eff6f6}h2{margin-top:45px}</style>
    <h1>ITA · 周频损失函数与组合优化</h1><p>2023–2025 · 全市场 A 股 · H00905 · 初始 1000 万元 · 单边佣金 10 bp · 滑点 1 bp · 年管理及托管费情景 0.9%</p>
    """+f"""<p>成交口径 · {rule}。账本来源 · {EXEC_OUT.relative_to(ROOT).as_posix()}/books</p>
    <p>历史研究对照。固定 B 采用历史推荐表。formula 仅取消二次换手和保留奖励。raw 同时关闭平滑。表中比例均为小数。点击图例切换曲线。</p>
    <p>行业生效、月内调样、无风险利率和 FF3 未完整核验。夏普采用零利率情景。禁用名单依据全期覆盖率制定。</p>
    <p><a href="performance.csv">组合及敏感性</a> · <a href="prediction-year.csv">年度预测</a> · <a href="prediction-high.csv">波动分组</a> · <a href="ic-tests.csv">预测检验</a> · <a href="portfolio-tests.csv">组合检验</a> · <a href="{docs}">方法与编号</a></p>"""
    (EXEC_OUT/'report.html').write_text(html+f'<p>更新于 {time.ctime()}，本报告纳入的连续账户模型与窗口组合 {len(summary)} / {len(tasks)*2}。</p>'+''.join(charts),encoding='utf8')
    print(summary[['loss','shift','rankIC','direction','top']].round(5))
if __name__=='__main__':
    report()


