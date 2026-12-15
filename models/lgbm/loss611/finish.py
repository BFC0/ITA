from queue_runs import *
os.chdir(OUT)
from report import report
report()
if EXEC_OUT!=OUT:
    print('简单涨跌停报告已生成，跳过历史固定摘要与冻结流程',EXEC_OUT/'report.html')
    sys.exit(0)
import audit
d=pd.read_csv('performance.csv')
choices=[]
for loss in tasks:
    for method in ['B','raw']:
        for y in years:
            path=OUT/'search'/loss/method
            r=read(path/f'choice{y}.json')
            trials=pd.read_csv(path/f'trials{y}.csv')
            assert len(trials)==300
            if r['params']:
                assert hashfile(path/f'validation{y}.csv')==r['validation_hash']
                if method=='raw':
                    c=r['params'];assert c['mode']=='raw' and not c['q'] and not c['bonus']
            choices.append(dict(loss=loss,method=method,year=y,valid=r['valid'],**(r['params'] or {})))
choices=pd.DataFrame(choices);choices.to_csv('choices.csv',index=False)
print('45000 completed TPE trials. Missing groups:')
print(choices[choices.valid==0][['loss','method','year']])
use=d.query("year==0 and stage=='continuous' and sl==1 and impact_coeff==0")
t=use[use.tuned]
assert len(t)==2*(50-choices[choices.valid==0].groupby(['loss','method']).ngroups)
g=t.groupby(['loss','method'])
b=g[['annual_excess','IR','MDD','turn','unfilled']].mean()
b['both_pass']=g.risk_ok.all()
b['worst_gap']=g.gap.max()
b.to_csv('tuned.csv')
print('Independent, passing both windows')
print(b[b.both_pass].nlargest(6,'annual_excess').round(4))
print('Risk counts',t.groupby('method').risk_ok.sum())
print('Mean fixed',use[~use.tuned].groupby('method').annual_excess.mean())
pred=pd.read_csv('prediction.csv')
assert len(pred)==50
def table(f):
    return f.round(5).to_html()
leader=audit.a[audit.a.both_pass].nlargest(6,'annual_excess')
summary="""<section style="background:#eef7f6;padding:20px;border-left:5px solid #05796c">
<h2>结论 · 先看预测，再看组合</h2>
<p>主窗与提前四周复测共用测试年份，以下等权平均只作稳健性描述。原百分位 L2 的平均周 Rank IC 为 0.11071。VA-Rank 头部十分位周均超额为 0.657%，但原优化器下平移窗行业偏离峰值超过 3%。</p>
<p>保留两窗平均投资率各不低于 95%、实际行业偏离各不超过 3% 的完整三年组合。固定 B 下 C05 的平均费后年化超额 23.10%，C04 为 22.97%，原版 B0 为 19.08%。C04 和 C05 相对 B0 的周收益差 95% 区块区间均包含零。</p>
<p>对同一预测，固定 B、仅去掉额外惩罚与奖励、再关闭平滑三组各有 32、27、20 个窗口通过上述限制，分母均为 50。未发现经多重比较校正后显著的优化器收益差异。未核验有效涨跌停价，所有组合结果仅作研究代理。</p>
<p><a href="paired.csv">固定参数两窗比较</a> · <a href="tuned.csv">独立调优两窗比较</a> · <a href="choices.csv">逐年选择</a> · <a href="return-tests.csv">损失的收益差检验</a> · <a href="capacity.csv">容量情景</a></p></section>"""
summary+='<h2>固定参数 · 双窗通过的前六组</h2>'+table(leader[['annual_excess','IR','MDD','turn','max_actual_gap']])
summary+='<h2>逐年独立调优 · 双窗通过的前六组</h2>'+table(b[b.both_pass].nlargest(6,'annual_excess'))
summary+='<p>以下年份未选出合格参数，相关组合不计三年总成绩。</p>'+table(choices[choices.valid==0][['loss','method','year']])
summary+='<h2>编号速查</h2><p>B0 原百分位 L2，rank 改用 Rank IC 早停，ridge64 岭回归。L01–L06 依次为 MSE、MAE、Huber、BCE、方向 Logistic、幅度加权方向。L07–L12 为 IC、标准化 MSE、成对 Logistic、Hinge、ListNet 和软 Rank IC。</p><p>C01/C02 为 MSE/Huber 加方向，C03/C04/C05 为 MSE/Huber/IC 加成对排序。E01–E05 为收益差加权、波动率标准化、头部加权、VA-Rank 和 SoftSort。</p>'
path=OUT/'report.html'
path.write_text(path.read_text(encoding='utf8').replace('</h1>','</h1>'+summary,1),encoding='utf8')
subprocess.run([sys.executable,'-B',str(ROOT/'models/lgbm/loss611/freeze.py')],check=True)
paths=[p for p in OUT.iterdir() if p.suffix in ('.csv','.html','.js','.parquet','.npy','.json') and p.name!='run-manifest.json']
info=dict(version='20261214-gpu',models=150,scenarios=3600,trials=45000,files={p.name:hashfile(p) for p in paths},models_manifest=hashfile(ART/'manifest.json'),benchmark=read(OUT.parent/'csi500-check-20261213/audit.json')['files'])
(OUT/'run-manifest.json').write_text(json.dumps(info,indent=2))
print('COMPLETE')

