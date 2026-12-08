# ITA 中证 500 周频 Ridge

**选股与组合现行口径（2026-12-08）：在历史时点符合资格的全市场 A 股中训练和预测，不以中证 500 成分身份限定候选池，不固定选前 500 只或固定持有 500 只。中证 500 全收益指数用于业绩比较，历史行业／板块分布及权重用于计算主动风险暴露，不作为逐股复制的底仓。按当周合格候选池的模型预测得分排序，超配排名头部 10% 的股票，将排名尾部 10% 的股票目标权重设为零；10% 指排名分位，不指加仓幅度。持仓数量由事前冻结的收益、风险、成本和流动性规则自动确定。超配参照及幅度、分位边界和并列分数处理须仅用训练与验证期确定并登记。**

**历史口径说明：下文的成分池、指数权重倾斜、固定样本数及绩效是原运行或旧计划的事实，仅用于复现与对照。现行全市场策略见公共要求；现有代码与结果尚未因此完成全市场改造或重跑，旧计划的 4% 等数值不自动成为新策略约束。**

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，VRB v1 必选。历史模型和报告保留原运行事实，不能视为新口径结果。**

[组合代理回测与费用报告](../../docs/reports/linear-portfolio-20261207/README.md)

[公开核验报告与数据下载说明](../../docs/reports/linear-weekly-20261207/README.md)

模型 ID 为 `ridge`，使用 scikit-learn Ridge。截距独立拟合，系数施加 L2 正则。训练使用 [Ridge 网格](config.json) 和[三模型共用协议](protocol.json)。同一入口还训练 [Lasso](../lasso/README.md) 和 [Elastic Net](../elastic_net/README.md)。

## 样本和模型选择

| 训练窗口（含验证） | 样本外年份 |
| --- | --- |
| 2016–2022 | 2023 |
| 2017–2023 | 2024 |
| 2018–2024 | 2025 |

使用 2026-12-05 版 ITA 合成数据。每周最后一个市场交易日收盘取信号，在下一交易日开盘开始计量，至下次周度调仓开盘结束。个股总收益减当期具有有效收益的历史成分平均收益作为标签。样本键、节假日、收益端点、公司行动和成分代码沿用仓库 [LightGBM 周频管线](../lgbm/README.md#周度成分超额标签与树规模对照)。股票池采用严格早于信号日的最近月末成分快照。正式月内成分、实际发布时刻和权重生效日仍待核验。

沿用 52 个信号周做时序验证，另建运行把验证窗前移 13 个信号周。训练和验证剔除标签终点落在下一分区内的观测。测试年度开始前，以当时已实现的标签重训。候选池含启用的 158 项日频 Alpha158、82 项日频 Alpha101、106 项 SFTP 低频因子及必选 VRB v1。共用筛选沿用组内配置，去除覆盖率低于 60%、常数及重复的可选因子，按每周 Rank IC 的均值绝对值最多保留 80 项。方向选择、中位数填补及标准化参数均在对应的拟合数据内估计。VRB 参与核心拟合，系数由估计器决定。消融模型在相同窗口移除 VRB 并重新选参。

三个模型均以验证 MSE 最低的网格点为准，完全相同的 MSE 取网格中的首项。Ridge 以每行惩罚强度乘拟合样本数得到 scikit-learn 的 `alpha`，重训时按重训样本数换算。Lasso、Elastic Net 在相应拟合样本上换算各自的 `alpha`；换算规则见各自模型说明。无正则最小二乘回归使用核心模型相同的重训样本和因子，作为对照。

## 本地复算

使用 Python 3.11 或以上。从仓库根目录安装依赖。因子重算需要项目的 `requirements-factors.txt`；复用已核验面板时，`requirements.txt` 加 NumPy、Pandas、PyArrow、SciPy、scikit-learn 和 threadpoolctl 即可。

```sh
python -m pip install -r requirements-factors.txt scikit-learn
```

`$ITA_ARCHIVE` 指向授权的 `combined.zip`。`$ITA_CHECKSUMS` 指向授权的校验 JSON，使用上游 `prepare_inputs.py` 的格式，包含 `zip_sha256` 和按包内相对文件名索引的 `members.<文件>.sha256`。公开的数据结构清单列出文件名，实际哈希来自授权环境。

已有组内周频面板时，直接使用该面板目录、周频 `samples.parquet` 和对应的周频 `manifest.json` 作为下方前三个位置参数。需要从合成包重算时，使用仓库登记的构建脚本生成本地面板和派生文件校验清单。

```sh
panel=outputs/linear-panel-20261207
python -B models/ridge/prepare.py "$panel" "$ITA_ARCHIVE" "$ITA_CHECKSUMS"

python -B models/ridge/train.py "$panel" "$panel/weekly_samples.parquet" \
  "$panel/weekly_manifest.json" linear-base-20261207 20261207-weekly-base base \
  --archive "$ITA_ARCHIVE" --checksum-manifest "$ITA_CHECKSUMS"
python -B models/ridge/train.py "$panel" "$panel/weekly_samples.parquet" \
  "$panel/weekly_manifest.json" linear-shift-20261207 20261207-weekly-shift shift \
  --baseline-run outputs/linear-base-20261207 \
  --archive "$ITA_ARCHIVE" --checksum-manifest "$ITA_CHECKSUMS"
python -B models/ridge/compare.py outputs/linear-base-20261207 outputs/linear-shift-20261207 \
  outputs/linear-shift-20261207-comparison.csv
python -B models/ridge/predict.py artifacts/models/ridge/20261207-weekly-base 2025 \
  "$panel" outputs/ridge-inference-2025.parquet
```

运行目录保存预测、实际标签、周度 Rank IC、分组收益、年度指标、VRB 覆盖与预测贡献、逐折选参与系数、数据和代码校验清单。冻结目录按模型 ID、版本和预测年度写入系数及预处理对象并登记 SHA-256。评分前按版本清单核验两个文件。每次复算使用新的运行名和版本号。正式评估还需要通过核验的月内成分和权重历史、交易执行数据、全收益基准、无风险利率及 FF3。分组收益按持有期标签计算。

[组内训练与交付要求](../../shared/model_training_requirements.md)
