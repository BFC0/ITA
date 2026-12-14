# LightGBM 深度 1 / 2 叶 / 1,500 棵

[模型公共规则与归档说明](../../../common/README.md)

**历史口径说明：下文的成分池、指数权重倾斜、固定样本数及绩效是原运行或旧计划的事实，仅用于复现与对照。现行全市场策略见公共要求；现有代码与结果尚未因此完成全市场改造或重跑，旧计划的 4% 等数值不自动成为新策略约束。**

[共同有效期绩效与 IC 更新](performance-delivery.md) · [逐周净值与费用](performance_weekly.csv) · [全期及逐年绩效](performance_summary.csv) · [IC 与 ICIR](ic_summary.csv) · [汇总生成脚本](performance.py)

[参数敏感性与交付核验报告](../../reports/lgbm-depth1-leaf2-1500-20261206.md)

- [实验协议](protocol.json)、[逐折训练与特征记录](folds.json)、[验证集结果](validation.csv)。
- [样本外指标](metrics.csv)、[逐周 Rank IC](weekly_rank_ic.csv)、[周度因子分组](weekly_groups.csv)、[配对区间](paired_comparisons.csv)。
- [组合汇总指标](portfolio_metrics.csv)、[逐周组合净值和成交统计](portfolio_weekly.parquet)、[代理组合设置](portfolio_manifest.json)。
- [训练及敏感性试验](run.py)、[代理组合复测](portfolio.py)、[归档验收](verify.py)、[原运行清单](manifest.json)、[冻结权重清单](../../artifacts/20261206-depth1-leaf2-parameter-review/manifest.json)。
- [扩树参考](../lgbm-phase2-20261206-5000-trees/README.md)、[组合复测参考](../lgbm-stage3-20261206/README.md)。

复现脚本依赖项目内已核验的合成数据、特征与前序运行。原运行清单保留这些本地输入的路径与哈希。公开周度组合表以模型、滑点情景和信号周为粒度。个股行情、逐证券标签和预测、委托和持仓账本按项目约定在本地归档。

公开周度因子分组将少于 5 只证券的分组收益留空。
