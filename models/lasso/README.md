# ITA 中证 500 周频 Lasso

[组合代理回测与费用报告](../../docs/reports/linear-portfolio-20261207/README.md)

[公开核验报告与数据下载说明](../../docs/reports/linear-weekly-20261207/README.md)

模型 ID 为 `lasso`，使用 scikit-learn Lasso，以 L1 惩罚约束系数。截距独立拟合。网格中的强度是 `alpha` 相对零系数解阈值的比例。阈值使用相应拟合窗口的标准化特征和中心化收益标签计算，即 `max(abs(X.T @ (y - mean(y)))) / n`。重训时用已选比例和重训窗口的阈值计算最终 `alpha`。

[超参数网格](config.json) · [共用训练协议、复算命令和产物](../ridge/README.md)

推理时向共用的 `models/ridge/predict.py` 提供 `artifacts/models/lasso/<版本>` 和目标年度。
