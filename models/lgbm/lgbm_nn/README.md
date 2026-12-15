# ITA 单隐藏层神经网络与 LightGBM

[模型公共规则与归档说明](../../common/README.md)

**历史口径说明：下文的成分池、指数权重倾斜、固定样本数及绩效是原运行或旧计划的事实，仅用于复现与对照。现行全市场策略见公共要求；现有代码与结果尚未因此完成全市场改造或重跑，旧计划的 4% 等数值不自动成为新策略约束。**

模型 ID `lgbm_nn`，冻结版本 `20261206-tanh-stump`。使用 2026-12-05 版 ITA 合成数据集和历史月末成分代理，分别训练 2023、2024、2025 年的预测权重。[结果报告](../../../outputs/lgbm-nn-20261206-tanh-stump/verification-report.md) · [冻结清单](../../../artifacts/models/lgbm_nn/20261206-tanh-stump/manifest.json)

每折拟合一个全连接 `tanh` 隐藏层，临时线性输出用标准化的周度超额收益做 MSE 监督。训练完成后使用隐藏层激活值，将它们与预处理后的原始因子一起送入 LightGBM。树模型仍使用原始标签，固定为深度 1、最多 2 叶、1,500 棵，和第二阶段代表配置一致。该历史版本的 VRB v1 同时进入神经网络和 LightGBM；现行研究可不启用 VRB，是否启用及接口适配状态须在新运行清单登记。

预先登记的隐藏层候选为 8、16、32 个神经元。每折用历史验证窗的等权周度 Rank IC 选宽度，依次以较低 MSE 和较小宽度处理并列。验证窗前移 13 周的复测独立选宽度。主版本与前移复测均使用当折完整历史重训，去 VRB 消融使用主版本宽度重新拟合两级模型。[参数配置](config.json) · [输入与窗口约定](../../../shared/model_training_requirements.md)

## 本地训练与验证

在项目根目录使用现有 LightGBM 环境，另需 CPU PyTorch。该版本实测依赖见冻结清单。重复实验可复制配置、修改 `version`，再以 `--config` 指向新文件。训练结束后，组合和核验命令通过 `--run` 指向新的 `outputs/lgbm-nn-<版本>`。本协议使用固定的 2023–2025 年和 0／13 周验证窗口。训练期间保持源码与配置不变，供运行清单记录文件哈希。

```powershell
python -B models/lgbm/lgbm_nn/run.py
python -B models/lgbm/lgbm_nn/portfolio.py
python -B models/lgbm/lgbm_nn/verify.py
```

从冻结版本为某一年度推理。输入是周频因子 Parquet，包含 `trade_date`、`stock_code`、`eligible` 及该年度预处理清单所列因子。命令将合资格行的预测写入新 Parquet。

```powershell
python -B models/lgbm/lgbm_nn/predict.py artifacts/models/lgbm_nn/20261206-tanh-stump 2025 features_2025.parquet scores_2025.parquet
```

冻结 `.json` 保存因子顺序及预处理，`.npz` 保存隐藏层权重和偏置，`.txt` 保存 LightGBM。三者由预测年度与用途关联。代理组合沿用第二阶段的成分、撮合和成本假设。历史生效成分、实报有效限价、全收益基准及正式归因仍待核验。
