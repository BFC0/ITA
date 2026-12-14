from evaluate import *
from plot import plot
def csv(n):return pd.read_csv(n+'.csv')
s=csv('signals');m=csv('metrics');r=csv('execution');v=csv('validation');ff=csv('ff-proxy')
base=['L7','L15','L31']
labels=dict(zip('model period series weeks N labels ICIR annual_ICIR linear up rho spread win reversals total annual excess relative_annual vol sharpe TE MDD arithmetic_excess turnover unfilled max_part target actual utilization sector_gap buy sell fee slippage impact management custody up_n up_amt down_n down_amt alpha alpha52 market size value alpha_lo alpha_hi year skip mse leaves passed'.split(),'方案 区间 口径 周数 样本 有标签 ICIR 年化ICIR 线性RankIC 递增数 组序相关 首尾差 首尾胜率 倒挂 累计 年化 年化超额 相对年化 波动 夏普 跟踪误差 最大回撤 算术超额 年双边换手 未成交 最高参与 目标股数 实持股数 仓位 行业最大偏离 买入 卖出 手续费 滑点 冲击 管理费 托管费 涨阻笔 涨阻元 跌阻笔 跌阻元 周截距 年α 市场 规模 价值 截距下界 截距上界 年份 跳过周数 验证MSE 叶数 容量通过'.split()))
pct='total annual excess relative_annual vol TE MDD arithmetic_excess unfilled max_part utilization sector_gap alpha alpha52 alpha_lo alpha_hi win'.split()
money='buy sell fee slippage impact management custody up_amt down_amt'.split()
def table(a,cols):
    x=a[cols.split()].copy()
    for k in x:
        if k in pct:x[k]=x[k].map('{:.2%}'.format)
        elif k in money:x[k]=x[k].map('{:,.0f}'.format)
        elif k=='spread' or k.startswith('G'):x[k]=x[k].map('{:.4%}'.format)
        elif k=='mse':x[k]=x[k].map('{:.10f}'.format)
        elif k=='series':x[k]=x[k].replace(dict(gross='毛',net='交易后',fund='基金费后',benchmark='基准',relative='相对净值',fund_active='主动差'))
        elif k=='period':x[k]=x[k].replace({'all':'全期'})
        elif k=='model':x[k]=x[k].replace({'chosen':'验证选择','shift':'平移复测'})
        elif x[k].dtype.kind=='f':x[k]=x[k].map(lambda t:'—' if pd.isna(t) else f'{t:.4f}')
    return '<div>'+x.rename(columns=labels).to_html(index=False,border=0)+'</div>'
def details(title,body):return '<details><summary>'+title+'</summary>'+body+'</details>'
a=m[m.period=='all']
f=a[a.series=='fund'].merge(r,on=['model','period'])
f['passed']=(f.excess>0)&(f.max_part<=.05)&(f.unfilled<=.05)&(f.unknown==0)
cap=f[f.model.str.contains('_size')]
cap.to_csv('capacity.csv',index=False)
sl=f[~f.model.str.contains('size|chosen|shift')]
fixed=a[a.model.isin(base)]
sig=s[(s.period=='all')&s.model.isin(base)]
for period in s.period.unique():plot(s,period)
best=f[f.model.isin(base)].nlargest(1,'excess').iloc[0]
top=sig.nlargest(1,'RankIC').iloc[0]
h=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>LightGBM 叶数对照</title>
<style>body{{margin:36px auto;padding:0 3%;max-width:1320px;font:16px/1.7 'Microsoft Yahei',sans-serif;color:#192f45}}h1{{font-size:32px;margin:5px 0}}h2{{border-top:1px solid #ccd8df;padding-top:20px;margin-top:32px}}strong,summary,a{{color:#00746e}}img{{width:100%}}div{{overflow:auto;margin:14px 0}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:8px;text-align:right}}tr:nth-child(even){{background:#eff5f7}}th{{background:#213f57;color:white}}summary{{cursor:pointer;padding:8px 0;font-weight:bold}}aside{{padding:14px;background:#f6f3e9}}a{{margin-right:14px}}</style>
<strong>ITA　/　2026.12.12　 ·　样本外 2023–2025　 ·　154 周</strong>
<h1>LightGBM 叶数对五日预测和周度组合的影响</h1>
<p>固定最大深度 6、1500 棵树。三档中 {top.model} 的周均 Rank IC 最高（{top.RankIC:.4f}），{best.model} 的基金费后年化超额最高（{best.excess:.2%}）。L 表示每棵树的叶数上限。比较仅描述本样本，不据此倒选参数。</p>
<aside>沿用最新五日版研究快照，缺 4 项 SFTP，开盘触限只能部分识别，RF 与 FF3 为代理。样本曾用于研究，结果不作为正式验收或独立盲测。</aside>
<img src="deciles-all.png">
{table(sig,'model up reversals rho spread win IC RankIC ICIR annual_ICIR linear')}
<p>每周按分数升序、同分按代码升序分十组。先分组再剔除缺端点的股票。下个交易日开盘至五个交易日后开盘的后复权绝对收益，组内等权、周间等权。795,008 条预测中 794,084 条有效。首尾胜率为 G10 收益大于 G1 的周占比，组序相关为十个组均值与组号的 Spearman 相关。首尾差未计成交约束。</p>
<p>IC 和 Rank IC 分别为每周预测与真实收益的 Pearson 和 Spearman 相关，再取均值。ICIR 为周 IC 均值除样本标准差，年化乘 √52。线性对照为同窗 BP_LR 中位数填补后的一元回归。四项指定指标仅在未扣费时计算。</p>"""
from paired import paired
paired()
labels.update(metric='指标',delta='均值差',se='标准误',lower='下界',upper='上界')
h+=details('相对 15 叶的差异有多大？', '<p>同周配对，分别减 15 叶。spread 为五日首尾差，fund 为周基金费后收益，均使用小数。Newey–West 4 阶标准误和近似 95% 区间，未校正多重比较。</p>'+table(csv('paired'),'model metric delta se lower upper'))
for yr in years:h+=details(str(yr)+' 年分组',f'<img src="deciles-{yr}.png">'+table(s[s.period==str(yr)],'model weeks IC RankIC ICIR annual_ICIR linear up reversals spread win'))
h+=details('全期和逐年十组收益',table(s,'model period '+' '.join('G'+str(i) for i in range(1,11))))
perf='model period series N total annual excess vol sharpe IR TE MDD relative_annual arithmetic_excess'
h+='<h2>组合表现　/　中证 500 全收益 H00905</h2>'+table(fixed[fixed.series.isin(['gross','net','fund'])|((fixed.model=='L15')&(fixed.series=='benchmark'))],perf)
h+='<p>按信号年归属，跨年连续，最后一期估值至 2026-01-09。周末净值含期初高水位，分年重置。毛收益按同一实际成交加回交易成本。交易后再按期初资产扣年管理 0.8%、托管 0.1% 各除 52，份额扣减，业绩费与税为零。年化按周复利指数 52/N，年化超额为两条年化之差，相对年化按净值比。波动和跟踪误差分别取周收益及主动差的样本标准差乘 √52。夏普以 RF=0 估算，IR 用毛主动收益，均为周均值除样本标准差乘 √52。主动差和相对净值行的超额及 TE 沿用基金费后主动收益。</p>'
for name in base:h+=details(name+' 逐年',table(m[(m.model==name)&(m.period!='all')],perf))
h+='<h2>交易、费用与容量</h2>'+table(sl,'model annual excess MDD turnover unfilled max_part actual utilization sector_gap up_n up_amt down_n down_amt')
h+='<p>买卖各按已成交金额收 10 bp。基准滑点买卖各 1 bp，low 与 high 分别取半倍和两倍，重跑撮合。年换手为双边成交额除开盘资产的周均值乘 52。未成交按金额统计。下表金额单位为元。</p>'+table(sl,'model buy sell fee slippage impact management custody target actual')
h+=table(cap,'model excess MDD max_part unfilled impact passed')
h+='<p>size10、50、100 依次为 1000 万、5000 万、1 亿元。仅容量情景另加 10 bp × √(成交额/60日均额) 冲击。最高参与和未成交各不超过 5%，无未知成交参与额且基金费后年化超额为正才通过。</p>'
for l in base:
    x=sl[sl.model.str.split('_').str[0]==l]
    z=cap[cap.model.str.startswith(l+'_')&cap.passed]
    h+=f'<p>{l}　滑点情景年化超额 {x.excess.min():.2%} 至 {x.excess.max():.2%}。'+('通过的最大受测规模为 '+str(max(int(i.split("size")[1]) for i in z.model)*100)+' 万元。' if len(z) else '无受测规模通过。')+'</p>'
trees=[]
for year in years:
 for l in leaves:
    counts=np.array([int(t.split('=')[1]) for t in Path(f'{year}-{l}.txt').read_text(encoding='utf8').splitlines() if t.startswith('num_leaves=')])
    assert len(counts)==1500 and counts.max()<=l
    trees.append([year,l,counts.mean(),counts.min(),counts.max(),(counts==l).mean()])
tree=pd.DataFrame(trees,columns='year leaves meanLeaves minLeaves maxLeaves atCap'.split())
tree.to_csv('tree-structure.csv',index=False)
labels.update(meanLeaves='平均实际叶数',minLeaves='最少叶数',maxLeaves='最多叶数',atCap='触及上限比例')
pct.append('atCap')
h+=details('每棵树实际使用的叶数',table(tree,'year leaves meanLeaves minLeaves maxLeaves atCap'))
h+='<h2>验证选择与平移复测</h2>'+table(v.sort_values(['year','skip','mse']).drop_duplicates(['year','skip']),'year skip leaves weeks mse')+table(a[a.model.isin(['chosen','shift'])],'model series annual excess MDD IR TE')
h+='<p>每折连续七年，前约 90% 周训练，剔除跨分区标签。按验证 MSE 最小选择，平局优先少叶。平移复测保持训练不变，验证起点后移四周。学习率 0.035，叶最少 1500 行，63 箱，种子 42。15 叶沿用已核验的 2000 树模型前 1500 棵，其余重训。沿用原验证窗选定的年度换手惩罚。五日绝对收益标签与公共要求的下次调仓开盘相对收益有差异。</p>'
h+='<h2>三因子代理归因</h2>'+table(ff[(ff.period=='all')&ff.model.isin(base)],'model series N alpha alpha52 market size value alpha_lo alpha_hi R2')
h+='<p>市值加权市场，规模中位数和 BP 三七分位构造 2×3 组合，小减大、高减低。RF=0。OLS 使用 Newey–West 4 阶标准误，周截距 95% 正态区间，年 α 为周截距乘 52。正式夏普和归因待核验同区间 RF、FF3。</p>'
h+='<h2>数据与执行限制</h2>'
h+=f"""
<p>使用 ITA 2026-12-05 后复权行情。按信号日有效成交 A 股、剔除风险警示构建，未核实完整历史上市覆盖。82 Alpha101、186 Alpha191、166 项 SFTP，430 列入模。缺 {', '.join(read(Path('inputs.json'))['missing'])}。禁用 Alpha158、高频及 VRB。月频严格取此前月末，其他 SFTP 沿用前交易日。LightGBM 原生缺失处理。</p>
<p>无择时。按分数升序，同分代码升序，(序号−0.5)/N，≤10% 清零、≥90% 为头部，行业内头部合计至少候选等权参照两倍，受容量约束。行业预算参考信号日前最近月末权重，申万回溯分类、月内调整和发布时间待核。目标最大化去均值预测减 0.05 倍五日主动方差与双边换手惩罚，60 日对角方差，个股上限 1.5% 与 60 日均额 5% 按初始规模折算取小。容量不足留现金，受阻持仓占用行业预算。</p>
<p>初始 1000 万，次日开盘用实报开盘乘当日后复权收盘与原收盘比值，停牌或缺报价不成交，仅一字板配合方向标记阻断，滑点等价扣费，无法核验非一字触限和滑点越限。未成交取消，下周重算。缺价沿用末次估值，退市按零回收。风格用候选规模对数和 BP 缩尾标准分，缺值按零暴露并列缺失权重。</p>
"""
h+='<h2>全部情景明细</h2>'
for name,g in m.groupby('model'):
 h+=details(name,table(g,perf)+table(r[r.model==name],'period turnover unfilled max_part utilization sector_gap target actual up_n up_amt down_n down_amt buy sell fee slippage management custody impact')+table(ff[ff.model==name],'period series N alpha alpha52 market size value alpha_lo alpha_hi R2')+''.join(f'<a href="{path}">{title}</a>' for path,title in [(f'weekly/{name}.csv','净值和现金'),(f'ledger/{name}.parquet','订单持仓'),(f'ledger/{name}.csv','行业'),(f'ledger/{name}-style.csv','风格')]))
for n in 'signals signal-weekly paired tree-structure metrics execution validation windows features coverage importance ff-proxy rolling all-weeks'.split():h+=f'<a href="{n}.csv">{n}</a>'
h+='<a href="manifest.json">清单</a><a href="../../models/lgbm/leaves-20261212/README.md">模型说明</a></html>'
Path('report.html').write_text(h,encoding='utf8')
