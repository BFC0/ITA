# LightGBM 深度 1 / 2 叶 / 1,500 棵

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，VRB v1 必选。历史模型和报告保留原运行事实，不能视为新口径结果。**

[共同有效期绩效与 IC 更新](performance-delivery.md) · [逐周净值与费用](performance_weekly.csv) · [全期及逐年绩效](performance_summary.csv) · [IC 与 ICIR](ic_summary.csv) · [汇总生成脚本](performance.py)

[参数敏感性与交付核验报告](../../reports/lgbm-depth1-leaf2-1500-20261206.md)

- [实验协议](protocol.json)、[逐折训练与特征记录](folds.json)、[验证集结果](validation.csv)。
- [样本外指标](metrics.csv)、[逐周 Rank IC](weekly_rank_ic.csv)、[周度因子分组](weekly_groups.csv)、[配对区间](paired_comparisons.csv)。
- [组合汇总指标](portfolio_metrics.csv)、[逐周组合净值和成交统计](portfolio_weekly.parquet)、[代理组合设置](portfolio_manifest.json)。
- [训练及敏感性试验](run.py)、[代理组合复测](portfolio.py)、[归档验收](verify.py)、[原运行清单](manifest.json)、[冻结权重清单](../../artifacts/20261206-depth1-leaf2-parameter-review/manifest.json)。
- [扩树参考](../lgbm-phase2-20261206-5000-trees/README.md)、[组合复测参考](../lgbm-stage3-20261206/README.md)。

复现脚本依赖项目内已核验的合成数据、特征与前序运行。原运行清单保留这些本地输入的路径与哈希。公开周度组合表以模型、滑点情景和信号周为粒度。个股行情、逐证券标签和预测、委托和持仓账本按项目约定在本地归档。

公开周度因子分组将少于 5 只证券的分组收益留空。
