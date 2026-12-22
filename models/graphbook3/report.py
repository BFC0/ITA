from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]
o=R/'outputs/graphv3'
s=pd.read_csv(o/'metrics.csv')
w=pd.read_csv(o/'weekly.csv')
x=pd.read_parquet(o/'exposure.parquet')
a=s[s.year=='all']
c=a[a.case.str.startswith('cap')].copy()
c['pass_all']=(c.part<=.05)&(c.unfilled<=.05)&(c.excess>0)&(c.unknown==0)
c.to_csv(o/'capacity.csv',index=False)
assert c[c.method=='V'].pass_all.all() and len(c)==6
assert not s.bad.any() and s.TE.max()<=.08
assert len(w)==14*153 and not x[x.kind.isin(['size','industry'])][['target_over','actual_over']].any().any()
z=w.groupby('plan')[['up_n','up_amt','down_n','down_amt']].sum()
a.join(z,on='plan').to_csv(o/'sensitivity.csv',index=False)
h=['# Graph-VA-Rank 第三轮实验｜2023–2025','',
'验证选参方案 V 的主窗费后年化超额为 3.28 个百分点，平移窗为 3.73 个百分点。主窗 2023、2024、2025 分别为 +8.54、+0.06、−0.27 个百分点。收益集中于首年。测试年份已在前轮研究中使用，本次属于迭代复测，仍缺独立新样本。','',
'## 损失与选树','',
'保留原图和标准化标签。每个比较的损失为 |cy| × softplus(−sign(cy) × cs / τ) / (cΣcᵀ + 10⁻¹²)^(β/2)。V2 沿用 β=τ=1，叶数上限从 25 改为 15，完整训练 300 轮，取连续 25 轮验证 IC 均值最高区间的末轮。V3 仅将 β 和 τ 同时降至 0.5，无法拆分两者贡献。CPU、CUDA 梯度和有限差分检查通过。','',
'每周全市场 Spearman 等权平均。保留无标签预测，153 周中 149 周有效。平移窗将验证起点提前四周并重新筛选。','',
'|窗口|版本|2023|2024|2025|全期 IC|2024 树数|','|---|---|---:|---:|---:|---:|---:|']
tests=[]
for shift,label in [(0,'主窗'),(4,'平移')]:
    series=[]
    for v,folder,trees in [('V1','graph1221',[8,5]),('V2','graphv2',[300,290]),('V3','graphv3',[163,141])]:
        f=pd.read_csv(o.parent/folder/f'ic{shift}.csv').set_index('date')
        series.append(f.Graph)
        h.append(f'|{label}|{v}|'+''.join(f'{i:.5f}|' for i in f.groupby('year').Graph.mean())+f'{f.Graph.mean():.5f}|{trees[shift//4]}|')
    pair=pd.concat(series,axis=1,keys=['V1','V2','V3']).dropna()
    assert len(pair)==149
    pair.to_csv(o/f'paired{shift}.csv')
    d=(pair.V3-pair.V2).values
    u=d-d.mean()
    se=np.sqrt(u@u+2*sum((1-j/5)*(u[j:]@u[:-j]) for j in range(1,5)))/len(u)
    tests.append(f"{label}增量 {d.mean():+.5f}，t={d.mean()/se:.2f}")
h+=['','V3 与 V2 逐周配对，采用 Newey–West 标准误（滞后 4 周）。'+'，'.join(tests)+'。两窗均未达到 |t| > 2，损失参数单独带来的提升证据有限。','','2024 年原始验证峰值在第 169 / 133 轮，平滑选树为 163 / 141。2023 两窗及 2025 主窗仍触及 300 轮上限。V3 主窗低于 L2 的 0.11117。','',
'[主窗逐周](ic0.csv) · [平移逐周](ic4.csv) · [原方法](../../models/graphva/README.md) · [数据版本与哈希](inputs.json) · [网络缺口](network.csv)','',
'## 组合与执行','',
'复用已核验的 ITA 2026-12-05 数据、原 B 年度配置与成交规则。先按行业优化，再联合约束市值和行业。行业、市值初始带宽各 1.4、2 个百分点，无解时按预设顺序扩到 2.4/3.2、2.8/4.4、3/5。本次仅用到第一档放宽。单股目标金额最多为 20 日均额的 3%，年度双边换手预算下限从 52 倍提高到 104 倍。保留全部申请金额作分母。','',
'B 为改造约束后沿用原年度参数的对照。V 每折在主窗验证年以 1 亿元模拟，比较原配置和 8 组候选。通过流动性和成分股只数检查后，最大化周主动收益均值 × 52 减半个年化 TE。平移窗复用同一组合参数。2023、2024 采用 0.3 指数平滑，成本惩罚 14 bp，个股基础上限 1.2%、2%。2025 沿用原配置，验证评分为负。','',
'每边实际成交佣金 10 bp，基础滑点 1 bp，低高分别为 0.5、3 bp。容量另加成交额 × 0.001 × √参与率的冲击。固定年费 0.9% 按周扣除。无择时，未另计税费。基准 H00905，指数权重取严格早于信号日的最近月末快照，月内变动和历史行业发布时间仍待核实。','',
'[候选得分](validation.csv) · [选定参数](schedule.json) · [设计](design.json) · [逐周成交与费用](weekly.csv) · [涨跌停阻单及情景](sensitivity.csv)','',
'|方案|年化收益|年化超额|TE|IR|最大回撤|双边换手倍数|未成交|最大参与率|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in a.itertuples():
    h.append(f'|{r.plan}|{r.fund_ann:.2%}|{r.excess:.2%}|{r.TE:.2%}|{r.IR:.3f}|{r.fund_mdd:.2%}|{r.turn:.2f}|{r.unfilled:.2%}|{r.part:.2%}|')
h+=['','## 容量','',
'按全期年化超额为正、未成交和最大参与率均不超过 5%、无未知均额成交判定，V 三档通过。最高测试规模 1 亿元。2025 年三档分别落后 2.42、2.66、4.60 个百分点。若要求每年超额均正，则均不通过。滑点与冲击会改变滚动持仓，情景收益不保证单调。','',
'[容量判定](capacity.csv) · [年度明细](metrics.csv)','',
'## 市值偏离特别披露','',
'14 组目标和实际均无超限。V 主窗 50 亿元以下实际最大超配 3.197 个百分点（2025-09-05 信号），所有档最大绝对偏离 3.813 个百分点（2024-09-13，200–300 亿元低配）。基准未知市值最高约 0.03%，组合未知为零。[逐项检查](size.csv) · [峰值](risk.csv) · [全部暴露](exposure.parquet)','',
'## 行业偏离特别披露','','目标及实际均无超过 3 个百分点的记录。[逐项检查](industry.csv)','',
'## 跟踪误差特别披露','','全期及各年度均未超 8%。[逐项检查](TE.csv) · [成分股只数违规检查](membership.csv)']
(o/'report.md').write_text('\n'.join(h),encoding='utf8')
files=[*o.glob('*'),*R.glob('models/graphbook[23]/*.py'),*R.glob('models/graphva3/*.py'),*R.glob('artifacts/models/graphva3/*/manifest.json')]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
(o/'manifest.json').write_text(json.dumps({str(p.relative_to(R)):sha(p) for p in files if p!=o/'manifest.json' and p.is_file()},indent=2))

