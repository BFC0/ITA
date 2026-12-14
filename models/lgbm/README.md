# LightGBM 中证 500 周频预测

**三轮年度滚动（2026-12-13）**　新实验采用 6/1/1。训练、验证、测试依次为 2016–2021 / 2022 / 2023、2017–2022 / 2023 / 2024、2018–2023 / 2024 / 2025。仅六年训练数据参与筛选和拟合，验证年用于选参和早停，测试年仅评估。下文旧版因子数量、模型配置及命令仅供历史复现。

[6/1/1 周频最小叶样本实验](../../outputs/leaf611/README.md)沿用周频 25 叶、深度 6 配置，逐折重筛因子，比较 2000、500、400、250、100、50。

**选股与组合现行口径（2026-12-14）：在历史时点符合资格的全市场 A 股中训练和预测，不以中证 500 成分身份限定候选池，不固定选前 500 只或固定持有 500 只。中证 500 全收益指数用于业绩比较，历史行业／板块分布及权重用于计算主动风险暴露，不作为逐股复制的底仓。行业偏离采用 ±5 个百分点的弱约束。各行业组合权重相对中证 500 同期行业权重的偏离允许超出该范围，但偏离绝对值超过 5 个百分点时，必须在报告中单独披露。按当周合格候选池的模型预测得分排序，超配排名头部 10% 的股票，将排名尾部 10% 的股票目标权重设为零；10% 指排名分位，不指加仓幅度。持仓数量由事前冻结的收益、风险、成本和流动性规则自动确定。超配参照及幅度、分位边界和并列分数处理须仅用训练与验证期确定并登记。**

**历史口径说明：下文的成分池、指数权重倾斜、固定样本数及绩效是原运行或旧计划的事实，仅用于复现与对照。现行全市场策略见公共要求；现有代码与结果尚未因此完成全市场改造或重跑，旧计划的 4% 等数值不自动成为新策略约束。**

**默认因子筛选（2026-12-12）**　仅使用全期各训练窗周度 Rank IC 均值检验均满足 `|t| > 2` 的因子。滚动回测逐折仅使用当时已完成的训练窗，含当折。[因子选用要求](../../FACTORS.md#选用要求)

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、Alpha191、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，Alpha191 已核验 186 项周信号值，六年窗去重后逐折入模 165、163、160 项，另有 5 项禁用，VRB v1 自 2026-12-12 起为可选自建因子，不再强制入模。历史模型和报告保留原运行事实，不能视为新口径结果。**

- [公开冻结权重](artifacts/) 存放已发布的模型、预处理对象和版本清单。
- [实验归档](experiments/) 存放公开的实验脚本、配置和结果。
- [公开报告](reports/) 汇总核验结论。

授权输入、新运行产物和本地冻结权重沿用项目根目录的原路径。归档清单保留生成时的路径和哈希。按原清单逐项核验时，请在 [迁移前的提交](https://github.com/BFC0/ITA/tree/f1f004782415238639121d67b57a008611f8ab9a)对应的本地项目中配齐授权输入及原运行产物。

## 深度 1 / 最多 2 叶 / 1,500 棵

[公开核验报告](reports/lgbm-depth1-leaf2-1500-20261206.md) · [实验目录](experiments/lgbm-parameter-sensitivity-20261206/README.md) · [代表配置权重](artifacts/20261206-depth1-leaf2-1500/manifest.json)

推理入口为 [predict.py](predict.py)，可将 models/lgbm/artifacts/20261206-depth1-leaf2-1500 作为权重目录参数。复核本报告的周频样本外结果使用[归档验收脚本](experiments/lgbm-parameter-sensitivity-20261206/verify.py)及经授权的本地运行产物。

## 现行 Alpha191 接入要求

新口径基础候选池共 438 项：Alpha101 82 项、Alpha191 186 项、SFTP 低频 170 项；VRB v1 为可选自建因子，启用时共 439 项，未启用时不要求 VRB 文件或消融对照。Alpha191 的 5 项禁用及周信号值验收记录见 [指定因子库](../../FACTORS.md)。新训练要求在运行输入目录提供验收后的 `a191.parquet`（`trade_date`、`stock_code` 唯一键与 `a191_` 前缀的 186 项列），并在输入清单登记输出哈希、数据版本和覆盖率。缺文件、缺列或重复键时阻止训练。该公共面板接口亦供随机森林及神经网络组合模型使用。

以下各节是历史运行事实；其原始快照不含本次新增的 Alpha191，不能作为现行候选池口径结果。历史复现应使用原运行清单及原代码版本。

## 周度成分超额标签与树规模对照

版本 `20261206-depth9-leaf63-weekly-excess` 用相邻两次周度调仓开盘间的个股总收益，减去同期有效成分股等权平均收益作为标签。周度端点随市场交易日历变化。小树对照使用深度 7、31 叶，扩大版使用深度 9、63 叶。两版每叶至少 100 个样本，按时序验证 MSE 从 100 和 250 轮选择。扩大版另存前移 13 周的验证窗复测。

使用现有基准运行的已核验数据和因子面板。月末成分快照用于研究，正式组合执行所需的历史生效权重、执行限价、基准和归因输入见交付报告。本节训练、推理及报告依赖 `requirements-factors.txt` 中的包，以及 LightGBM 4.7.0 和 scikit-learn，版本明细见运行清单。

```powershell
$base = "outputs/lgbm-month-end-20261206"
$run = "outputs/lgbm-weekly-excess-20261206"
$samples = "$run/samples.parquet"
$version = "20261206-depth9-leaf63-weekly-excess"
python -B models/lgbm/build_weekly.py $base samples --weekly-output $samples
python -B models/lgbm/train.py $base "$run-small" base --version 20261206-depth7-leaf31-weekly-excess --weekly-samples $samples
python -B models/lgbm/train.py $base $run base --version $version --tree-size 9 63 --weekly-samples $samples
python -B models/lgbm/train.py $base "$run-shift" shift --version $version --tree-size 9 63 --weekly-samples $samples
python -B models/lgbm/weekly_report.py $base outputs/lgbm-depth9-leaf63-20261206 $run "$run-small" "$run-shift"
python -B models/lgbm/predict.py "artifacts/models/lgbm/$version" 2025 $base "$run/rescored-2025.parquet"
```

复算使用新的运行目录和模型版本。推理可直接复用基准运行的同键特征面板。

[周频交付报告](experiments/lgbm-weekly-excess-20261206/README.md) · 扩大版冻结权重（本地归档）

## 固定 5 日标签参考运行

模型 ID 为 `lgbm`，基准版本为 `20261206-depth7-leaf31-5d`。历史版本按 7+1 年度滚动固定 2023、2024 和 2025 年三个样本外年度。每折在训练窗筛选因子、选择方向并拟合中位数填补和标准化，在独立时序验证窗按 MSE 选参，使用预测窗开始前已实现的标签重新训练。

标签为信号后 d+1 开盘至 d+6 开盘的 5 个交易日个股总收益。固定最大深度 7、31 叶、MSE 损失。基准最少叶样本数为 100，调整版在 50、100、200 中按验证 MSE 选择。另将验证窗前移 13 周复测基准。

该历史运行使用 82 项日频 Alpha101、170 项 SFTP 已计算低频因子值及 VRB v1（当时必选）。与同样本 Ridge 和剔除 VRB 的 LightGBM 比较。[主配置](config.json)

特征来自指定合成包。候选股票池采用信号日前最近一期已登记月末快照。中航成飞使用统一行情键连接，输出保留历史时点代码。月内调样、实际发布时刻与组合执行仍待核验。月末成分与权重（本地归档）

从项目根安装现有因子依赖及 `lightgbm`。使用本地目录运行，已有训练产物可直接用于推理。
复算时使用新的运行目录，并为各训练命令指定同一个新的 `--version YYYYMMDD-说明`。

```powershell
$run = "outputs/lgbm-month-end-20261206"
$shift = "outputs/lgbm-month-end-20261206-shift"
$adjusted = "outputs/lgbm-month-end-20261206-adjusted"
python -B models/lgbm/prepare_inputs.py $run
python -B models/lgbm/build_weekly.py $run samples
python -B models/lgbm/build_weekly.py $run vrb
python -B models/lgbm/build_weekly.py $run a101
# 将已校验并按周信号对齐的 SFTP 因子值放入 $run/factors/sftp.parquet，见 SFTP 低频说明。
# 将已校验并按周信号对齐的 SFTP 因子值放入 $run/factors/sftp.parquet，见 SFTP 低频说明。
python -B models/lgbm/train.py $run $run base
python -B models/lgbm/train.py $run $shift shift
python -B models/lgbm/train.py $run $adjusted adjusted
python -B models/lgbm/report.py $run $shift $adjusted
python -B models/lgbm/predict.py artifacts/models/lgbm/20261206-depth7-leaf31-5d 2025 $run "$run/rescored-2025.parquet"
```

结果报告（本地归档） · 冻结版本（本地归档）

## 扩大单棵树

复用已准备的 5 日标签和因子面板，指定新的深度、叶数和冻结版本。

```powershell
python -B models/lgbm/train.py outputs/lgbm-month-end-20261206 outputs/lgbm-depth9-leaf63-20261206 base --version 20261206-depth9-leaf63-5d --tree-size 9 63
```

共同样本比较（本地归档）
