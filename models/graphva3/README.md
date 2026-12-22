# Graph-VA-Rank V3

[第三轮实验报告](../../outputs/graphv3/report.md) · [主窗冻结模型](../../artifacts/models/graphva3/20261222-main/) · [平移四周冻结模型](../../artifacts/models/graphva3/20261222-shift4/)

2023–2025 年为迭代复测。组合与成交规则以本次报告和 [实验设计](../../outputs/graphv3/design.json) 为准。

训练与冻结代码在本目录，组合模拟及报告生成见 [graphbook3](../graphbook3/)，复用 [graphbook2](../graphbook2/) 的执行逻辑。在项目根目录运行 `python -B models/graphva3/test_graph.py` 可用合成样本检查梯度。

[运行清单](../../outputs/graphv3/manifest.json) 与两窗冻结清单保留本地运行记录。完整复现需要授权数据、历史中间结果和本地配置。逐股记录、缓存及运行日志未公开。

## 分项报告

[三模型实验](reports/pitch3/README.md) · [独立选参](reports/recCompare/README.md) · [无平滑与原推荐组合](reports/raw/README.md)
