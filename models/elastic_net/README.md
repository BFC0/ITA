# ITA 中证 500 周频 Elastic Net

[模型公共规则与归档说明](../common/README.md)

**历史口径说明：下文的成分池、指数权重倾斜、固定样本数及绩效是原运行或旧计划的事实，仅用于复现与对照。现行全市场策略见公共要求；现有代码与结果尚未因此完成全市场改造或重跑，旧计划的 4% 等数值不自动成为新策略约束。**

[组合代理回测与费用报告](../../docs/reports/linear-portfolio-20261207/README.md)

[公开核验报告与数据下载说明](../../docs/reports/linear-weekly-20261207/README.md)

模型 ID 为 `elastic_net`，使用 scikit-learn ElasticNet，以 L1 与 L2 惩罚共同约束系数。截距独立拟合。网格同时搜索 L1 权重比例 `l1_ratio` 和相对于零系数阈值的 `alpha` 比例。阈值为 `max(abs(X.T @ (y - mean(y)))) / (n * l1_ratio)`，用相应拟合窗口的标准化特征和中心化收益标签计算。重训时沿用选中的两项比例，在重训窗口重新计算最终 `alpha`。

[超参数网格](config.json) · [共用训练协议、复算命令和产物](../ridge/README.md)

推理时向共用的 `models/ridge/predict.py` 提供 `artifacts/models/elastic_net/<版本>` 和目标年度。
