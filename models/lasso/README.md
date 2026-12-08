# ITA 中证 500 周频 Lasso

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，VRB v1 必选。历史模型和报告保留原运行事实，不能视为新口径结果。**

[组合代理回测与费用报告](../../docs/reports/linear-portfolio-20261207/README.md)

[公开核验报告与数据下载说明](../../docs/reports/linear-weekly-20261207/README.md)

模型 ID 为 `lasso`，使用 scikit-learn Lasso，以 L1 惩罚约束系数。截距独立拟合。网格中的强度是 `alpha` 相对零系数解阈值的比例。阈值使用相应拟合窗口的标准化特征和中心化收益标签计算，即 `max(abs(X.T @ (y - mean(y)))) / n`。重训时用已选比例和重训窗口的阈值计算最终 `alpha`。

[超参数网格](config.json) · [共用训练协议、复算命令和产物](../ridge/README.md)

推理时向共用的 `models/ridge/predict.py` 提供 `artifacts/models/lasso/<版本>` 和目标年度。
