from evaluate import *
from html import escape
m=pd.read_csv('metrics.csv')
r=pd.read_csv('execution.csv')
v=pd.read_csv('validation.csv')
w=pd.read_csv('all-weeks.csv')
f=pd.read_csv('ff-proxy.csv')
z=m[m.series=='fund'].merge(r,on=['model','period'])
a=z[z.period=='all'].set_index('model')
pick=a.loc['chosen'];base=a.loc['base']
labels=dict(zip('model period series N total annual excess relative_annual vol sharpe IR TE MDD arithmetic_excess year depth trees mse skip weeks IC linear_IC turnover unfilled max_part actual target utilization sector_gap up_n up_amt down_n down_amt fee slippage impact management custody buy sell alpha alpha52 market size value R2 alpha_lo alpha_hi'.split(),'模型 区间 口径 周数 累计 年化 年化超额 相对年化 波动 夏普¹ IR TE 最大回撤 算术超额 年度 深度 树数 验证MSE 跳过周数 周数 RankIC 线性IC 年换手 未成交 最高参与 实持 目标 仓位 行业偏离 涨阻笔 买阻元 跌阻笔 卖阻元 佣金 滑点 冲击 管理 托管 买入 卖出 周截距 年α 市场 规模 价值 R² 截距下界 截距上界'.split()))
names={'base':'原版','chosen':'验证选参','shift':'验证缩窗','low':'0.5 bp','high':'2 bp','size10':'千万','size50':'五千万','size100':'一亿','fund':'基金费后','net':'交易后','gross':'毛收益','benchmark':'H00905','fund_active':'主动差','relative':'相对净值','all':'全期'}
def table(df,cols):
 df=df[cols.split()].copy()
 for c in df:
    if c in 'total annual excess relative_annual vol TE MDD arithmetic_excess unfilled max_part utilization sector_gap alpha alpha52 alpha_lo alpha_hi'.split():df[c]=df[c].map('{:.2%}'.format)
    elif c in 'up_amt down_amt buy sell fee slippage impact management custody'.split():df[c]=df[c].map('{:,.0f}'.format)
    elif c=='mse':df[c]=df[c].map('{:.9f}'.format)
    elif c in ['model','series','period']:df[c]=df[c].replace(names)
 return '<div>'+df.rename(columns=labels).to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}',na_rep='—')+'</div>'
def chart():
 g=w[w.model=='chosen']
 lines=''
 for k,color in zip(['gross_nav','net_nav','fund_nav','benchmark_nav','fund_relative_nav'],['#168373','#de8226','#174ca3','#787878','#ac4088']):
    pts=' '.join(f'{20+i*6},{285-(x-.4)*105}' for i,x in enumerate([1,*g[k]]))
    lines+=f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>'
 return '<svg viewBox="0 0 990 320">'+''.join(f'<path d="M20 {y}h924" stroke="#ddd"/><text x="950" y="{y}">{x}</text>' for x,y in [(1,222),(2,117),(.5,274.5),(1.5,169.5)])+lines+'<text x="20" y="310">2023</text><text x="320" y="310">2024</text><text x="626" y="310">2025</text></svg>'
main='period series N total annual excess relative_annual vol sharpe IR TE MDD arithmetic_excess'
short='model annual excess IR TE MDD IC turnover unfilled'
grid=a.filter(regex='^d[5-9]t',axis=0).reset_index().sort_values('excess',ascending=False)
s=a.loc[['low','chosen','high']].reset_index()
h=f"""<!doctype html><meta charset=utf-8><title>ITA · LGBM 周频调优</title>
<style>body{{max-width:1240px;margin:auto;padding:3%;font:16px/1.75 'Microsoft YaHei',sans-serif;color:#17324a;background:#f6f8fa}}h2{{margin-top:38px;border-top:2px solid #168373;padding-top:10px}}div{{overflow:auto}}table{{white-space:nowrap;background:white;border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:6px 10px;text-align:right;border-bottom:1px solid #ddd}}th{{background:#153951;color:white}}tr:hover{{background:#e0f2f0}}svg{{width:100%;background:white}}a{{color:#146a86}}summary{{cursor:pointer;font-weight:bold;padding:12px}}</style>
ITA　/　20261212-grid　·　研究情景　/　2023-01-06 至 2026-01-09
<h1>验证选参后，基金费后年化超额 {pick.excess:+.2%}</h1>
<p>154 周费后累计 {pick.total:.2%}，年化 {pick.annual:.2%}，较原版年化变化 {(pick.annual-base.annual)*100:+.2f} 个百分点。信息比率 {pick.IR:.3f}，最大回撤 {pick.MDD:.2%}。{'未达到原版费后年化，建议保留原版作研究基线。' if pick.annual<=base.annual else '费后年化优于原版，仍需正式成交与成本数据复核。'}</p>
<p>仅限本地研究。缺 4 项 SFTP、开盘有效限价、核验后的无风险利率与 FF3。基金费率为情景假设。历史样本已参与此前研究，无法视为全新盲测。</p>
<a href="weekly/chosen.csv">逐周账本和净值</a>　<a href="metrics.csv">全部指标</a>　<a href="all-weeks.csv">全部周序列</a>　<a href="validation.csv">验证明细</a>　<a href="execution.csv">交易与风险</a>
<h2>01　共同期间表现</h2>
{table(a.loc[['base','chosen','shift']].reset_index(),short)}
<p>绿色为毛净值，橙色为扣交易成本，蓝色为基金费后，灰色为中证 500 全收益，紫色为费后相对净值。均从 1 起算。</p>{chart()}
{table(m[m.model=='chosen'],main)}
<p>按信号年划分，最后一周持有至次年，跨年连续交易，年度统计重置高水位。累计按周复利，年化指数 52/N。年化超额为两条年化收益之差，相对年化按净值比计算，算术超额为平均周差 × 52。主动差一行将费后周差复利，相对净值一行按周净值比复利，二者超额、IR 和 TE 均对应原费后策略。周样本标准差乘 √52。¹ RF 假设为零，夏普和 IR 分别以周超无风险和周主动收益的均值除样本标准差乘 √52。基准主动波动为零，IR 无定义。回撤按周末净值相对含期初的历史高点计算。共同期间无缺周，个股缺标签不计 IC。</p>
<h2>02　参数选择和稳定性</h2>
{table(v.sort_values(['skip','year','mse','depth','trees']).drop_duplicates(['skip','year']),'year skip depth trees weeks N mse')}
<p>7 年滚动，前 90% 周训练，剔除跨界标签。按验证均方误差最小选树，平局取较浅、较少树。复测仅把验证起点后移 4 周，终点及训练不变。固定 15 叶、学习率 0.035、叶最少 1500 行、63 箱、种子 42。每深度训练 2000 树，取四个实际前缀。原版早停为 21 / 139 / 81 树。各方案固定原版验证期所选换手惩罚。沿用五交易日开盘到开盘绝对收益标签，与公共要求的下次调仓开盘相对收益有差异。</p>
{table(z[z.model.isin(['base','chosen','shift'])],'model period IC linear_IC target actual utilization sector_gap turnover')}
<p>线性对照使用同窗 BP_LR 一元最小二乘，训练中位数填缺。Rank IC 对有标签股票按周计算再等权平均。年换手为双边成交额除开盘资产的周均值 × 52。行业偏离取成交后最大绝对值。</p>
<h3>固定参数样本外对照 · 仅作诊断</h3>
{table(grid,short)}
<h2>03　交易、费用与容量</h2>
{table(z[z.model=='chosen'],'period buy sell fee slippage impact management custody')}
{table(s,short+' up_n up_amt down_n down_amt')}
<p>三档费后超额{'同号' if s.excess.min()*s.excess.max()>0 else '方向随滑点改变'}。基准每边 1 bp，低高档为一半与两倍，按成交额另扣，重新撮合。手续费买卖各 10 bp。管理、托管分别假设年 0.8%、0.1%，按每周期初资产除 52 计提，以扣份额方式反映于净值，金额按交易账本规模等值列示。业绩费、税费、基础冲击假设为零。毛收益对实际成交路径加回当期交易成本。</p>
{table(a.loc[['size10','size50','size100']].reset_index(),short+' max_part impact')}
<p>压力冲击为 10 bp × √(成交额/60 日均额)，最高参与率按单股计算。按参与率≤5%、未成交金额占比≤5%、费后超额为正筛选，通过规模为 {', '.join(names[k] for k,t in a.iterrows() if k.startswith('size') and t.max_part<=.05 and t.unfilled<=.05 and t.excess>0 and t.unknown<.01) or '无'}。未验证真实市场容量。</p>
<h2>04　三因子代理归因</h2>
{table(f[f.model=='chosen'],'period series N alpha alpha52 alpha_lo alpha_hi market size value R2')}
<p>仅为研究代理。用当周合格且有规模、账面市值比及两端收盘价的股票，按市值加权构造市场，规模中位和 BP 三七分位构建 2×3 组合，小减大、高减低。RF=0。OLS，Newey–West 4 阶，周截距 95% 正态区间，年 α 为周截距 × 52。正式夏普及归因需补齐同区间经核验 RF 和 FF3。<a href="ff-proxy.csv">全回归及标准误</a> · <a href="rolling.csv">52 周滚动</a></p>
<h2>05　边界和复核</h2>
<p>使用 ITA 2026-12-05 后复权行情。按信号日有效成交 A 股、剔除风险警示构建，未核实完整历史上市覆盖。82 Alpha101、186 Alpha191、166 项 SFTP，430 列入模。缺 {', '.join(read(Path('inputs.json'))['missing'])}。禁用 Alpha158、高频及 VRB。月频严格取此前月末，其他 SFTP 沿用前交易日。LightGBM 原生缺失处理。</p>
<p>无择时。按分数升序，同分代码升序，(序号−0.5)/N，≤10% 清零、≥90% 为头部，行业内头部合计至少候选等权参照两倍，受容量约束。行业预算参考信号日前最近月末权重，申万回溯分类、月内调整和发布时间待核。目标最大化去均值预测减 0.05 倍五日主动方差与双边换手惩罚，60 日对角方差，个股上限 1.5% 与 60 日均额 5% 按初始规模折算取小。容量不足留现金，受阻持仓占用行业预算。</p>
<p>初始 1000 万，次日开盘用实报开盘乘当日后复权收盘与原收盘比值，停牌或缺报价不成交，仅一字板配合方向标记阻断，滑点等价扣费，无法核验非一字触限和滑点越限。未成交取消，下周重算。缺价沿用末次估值，退市按零回收。风格用候选规模对数和 BP 缩尾标准分，缺值按零暴露并列缺失权重。</p>
<a href="windows.csv">窗口</a> · <a href="features.csv">特征覆盖</a> · <a href="coverage.csv">资格筛选</a> · <a href="exposures.csv">主动暴露</a> · <a href="ledger/chosen.csv">行业</a> · <a href="ledger/chosen.parquet">订单与持仓</a> · <a href="../../models/lgbm/grid-20261212/README.md">模型说明</a>
<h2>附表　所有方案逐年及全期</h2>"""
for k,g in m.groupby('model'):
 h+='<details><summary>'+names.get(k,k)+'</summary>'+table(g,main)+'</details>'
Path('report.html').write_text(h,encoding='utf8')
