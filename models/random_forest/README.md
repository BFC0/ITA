# 随机森林中证 500 周频收益预测

**三轮年度滚动（2026-12-13）**　新实验采用 6/1/1。训练、验证、测试依次为 2016–2021 / 2022 / 2023、2017–2022 / 2023 / 2024、2018–2023 / 2024 / 2025。仅六年训练数据参与筛选和拟合，验证年用于选参和早停，测试年仅评估。下文旧版因子数量、模型配置及命令仅供历史复现。

**选股与组合现行口径（2026-12-14）：在历史时点符合资格的全市场 A 股中训练和预测，不以中证 500 成分身份限定候选池，不固定选前 500 只或固定持有 500 只。中证 500 全收益指数用于业绩比较，历史行业／板块分布及权重用于计算主动风险暴露，不作为逐股复制的底仓。行业偏离采用 ±5 个百分点的弱约束。各行业组合权重相对中证 500 同期行业权重的偏离允许超出该范围，但偏离绝对值超过 5 个百分点时，必须在报告中单独披露。按当周合格候选池的模型预测得分排序，超配排名头部 10% 的股票，将排名尾部 10% 的股票目标权重设为零；10% 指排名分位，不指加仓幅度。持仓数量由事前冻结的收益、风险、成本和流动性规则自动确定。超配参照及幅度、分位边界和并列分数处理须仅用训练与验证期确定并登记。**

**历史口径说明：下文的成分池、指数权重倾斜、固定样本数及绩效是原运行或旧计划的事实，仅用于复现与对照。现行全市场策略见公共要求；现有代码与结果尚未因此完成全市场改造或重跑，旧计划的 4% 等数值不自动成为新策略约束。**

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、Alpha191、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，Alpha191 已核验 186 项周信号值，六年窗去重后逐折入模 165、163、160 项，另有 5 项禁用，VRB v1 自 2026-12-12 起为可选自建因子，不再强制入模。历史模型和报告保留原运行事实，不能视为新口径结果。**


模型 ID 为 `random_forest`，首版为 `20261206-weekly-excess`。历史版本按连续七年训练、一年预测滚动，样本外年度为 2023、2024 和 2025。每个年度冻结一套随机森林及推理预处理，另存去 VRB 消融模型和同特征 Ridge 对照。

## 数据与模型

复用 2026-12-05 版合成数据集生成的周频样本、日频因子和 SFTP 本地重算因子。训练前核验合成包、七张入用表、月末成分权重及衍生面板的 SHA-256。周末信号对应下一市场交易日开盘，标签为本次到下次调仓开盘的个股总收益减同批有可用标签的成分股等权平均收益，单位为小数。日线和公司行动处理见[指定数据集修改说明](../../outputs/combined-data-20261205/docs/designated-dataset-changes.md)与[周度标签验收](../../outputs/lgbm-weekly-excess-20261206/README.md)。

各折从 82 项日频 Alpha101、186 项日频 Alpha191 候选、170 项 SFTP 已计算低频因子值筛选可选特征，同窗覆盖率低于 60%、常数和重复项剔除，按平均绝对 Rank IC 保留至多 80 项。方向、填补与标准化在拟合子窗和全训练窗分别估计。历史主模型强制加入 [VRB v1](../../FACTORS.md)，去 VRB 对照沿用相同可选因子；这是原实现设定，现行研究可不启用 VRB，是否启用及接口适配状态须在新运行清单登记。VRB 衡量量能放大时收盘价偏离布林均线的反向幅度。

固定 64 棵树、每棵有放回抽取 40% 的训练行、节点随机抽取 25% 的特征、叶节点至少 100 个样本。用训练窗最后 52 周时序验证的 MSE 在深度 5 和 8 中选参，验证窗前移 13 周后复测。预测年度开始前已兑现的标签用于重训，跨分区标签端点剔除。随机种子、线程及筛选参数见[配置](config.json)。

## 复现

从项目根目录执行。共用输入的生成步骤见 [LightGBM 模型说明](../lgbm/README.md)。依赖 scikit-learn 1.7.2、joblib、NumPy、SciPy、Polars、pandas、PyArrow。共用面板模块还依赖 LightGBM。实际依赖版本见运行清单。

```powershell
$base = "outputs/lgbm-month-end-20261206"
$samples = "outputs/lgbm-weekly-excess-20261206/samples.parquet"
$run = "outputs/random-forest-20261206"
$shift = "outputs/random-forest-20261206-shift"
python -B models/random_forest/model.py train $base $samples $run
python -B models/random_forest/model.py train $base $samples $shift --mode shift
python -B models/random_forest/report.py $run $shift
```

复算时为基准和前移使用新的输出目录，并给两条训练命令传入同一新 `--version YYYYMMDD-description`。推理输入是包含 `stock_code`、`trade_date` 及版本清单中该年度入模字段的信号合格特征 Parquet，保留训练时的原始数值和缺失。冻结预处理保存特征顺序和变换参数。仅加载项目本地可信的冻结文件。

```powershell
python -B models/random_forest/model.py predict artifacts/models/random_forest/20261206-weekly-excess 2025 path/to/features.parquet path/to/predictions.parquet
```

## 交付

月末成分用于近似历史股票池。正式持仓、撮合、绩效、容量和归因依赖历史生效成分及权重、有效限价、全收益基准、无风险利率和 FF3 输入核验。产物按项目保密约定在本地保存。

[结果报告](../../outputs/random-forest-20261206/README.md) · [基准运行清单](../../outputs/random-forest-20261206/manifest.json) · [冻结版本](../../artifacts/models/random_forest/20261206-weekly-excess/manifest.json) · [验证窗前移版本](../../artifacts/models/random_forest/20261206-weekly-excess-shift/manifest.json)
