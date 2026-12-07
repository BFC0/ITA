# 量化模型

每个模型使用一个稳定的名称，例如 `lasso`。同一模型的不同版本使用 `YYYYMMDD-<简述>` 标识。模型代码和配置可放在 `models/<模型名>/`，用版本说明关联冻结产物与原始运行。

| 路径 | 存放内容 |
| --- | --- |
| `models/<模型名>/` | 模型实现、可复用配置、模型说明 |
| `outputs/<运行名>/` | 单次训练或回测的运行清单、日志、预测、指标和检查点 |
| `artifacts/models/<模型名>/<版本>/` | 冻结权重、推理所需的预处理对象和版本清单 |

冻结时，在该版本目录写入 `manifest.json`。记录模型名称和版本、来源运行名、代码版本、训练配置和因子清单、训练与验证区间、样本外预测区间，以及产物的相对路径和 SHA-256。通过来源运行清单追溯数据集版本、所用表的 SHA-256、样本覆盖率及缺口。跨年度滚动训练时，在清单中标明各权重对应的预测年度。

冻结目录和运行目录由 Git 忽略。训练数据及可还原原始记录的派生材料须遵守[项目保密约定](../README.md#唯一数据源)。训练口径见[模型训练要求](../shared/model_training_requirements.md)。

[LightGBM 代码、公开冻结权重、实验及报告](lgbm/README.md)

## 周频线性回归

[Ridge（L2）](ridge/README.md) · [Lasso（L1）](lasso/README.md) · [Elastic Net（L1 + L2）](elastic_net/README.md)

[线性模型公开核验报告与样本汇总](../docs/reports/linear-weekly-20261207/README.md)
