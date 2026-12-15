# pctmix · 20261214-gpu

[模型公共规则与归档说明](../../common/README.md)

[交互报告](../../../outputs/pctmix/report.html) · [权重矩阵](../../../outputs/pctmix/weights.csv) · [验证选择](../../../outputs/pctmix/chosen.csv) · [冻结清单](../../../artifacts/models/pctmix/20261214-gpu/manifest.json)

## 研究设计

在 [eightgpu](../eightgpu/README.md) 基础上固定训练及组合参数，比较周截面百分位标签下的 L1 和 L2。ITA 2026-12-05 合成包与已计算因子值仅限本地。prepare.py 核验合成包、使用表、因子库、历史键表、旧预测、模型及代码 SHA-256。复用 P1、P12、B0 及预测对照 Ridge。预测行按对应键表顺序。原始数据、模型及明细均不得外传。

1. 每周末以当时符合条件的 A 股建池，过滤历史 ST、无有效交易和成交额缺失样本。universe.csv 统计从既有周键表起的覆盖，未穷举键表之外缺失的证券。下次开盘至再下一次开盘的复权收益减同期历史成分均值，按信号日对有效标签取升序平均秩除以有效数。停牌和缺失端点不参加训练。月末成分为历史代理。低频取信号日之前最近月末成品，RV20 为前一交易日值。排除九项、Alpha158、VRB 和重复别名，按已完成训练窗 |t|>2 的交集选因子，非有限数按缺失值处理。
2. 主窗 2016–2021 / 2022 / 2023，逐年滚动至测试 2025。平移窗验证起点提前四周，重新筛选与训练，测试区间相同。完整标签用于逐周 Rank IC，跨年组合连续持仓。每折分区边界、重要性、早停曲线与校准见冻结 JSON。
3. 令 r 为预测减百分位。损失 |r| + λr²，λ 依次为 0.1、0.3、0.5、1、2、3、10、30、100。延用等权版本，初始分数 0，梯度为 (sign(r)+2λr)/(1+2λ)，单位近似曲率。LightGBM OpenCL，PyTorch CUDA，25 叶，深度 6，学习率 0.035，最小叶样本 2000，path_smooth 12，63 桶，种子 42，最多 300 轮，按对应验证损失早停 25 轮。纯 L1、纯 L2 用内置目标，初始化和叶值算法可能不同。系数比不等于实际梯度贡献比。
4. 固定权重测试结果只作描述。VAL 每折按九个混合模型的验证周均 Rank IC 最大值选权，同分取较小 λ。各组合共用相同预测，组合收益斜率在验证期校准。paired.csv 对八个新增比例及 VAL 分别与 1∶1 按共同周基金收益作差，按组合进行共 27 项检验，Newey-West 4 阶，算术均值年化，95% 区间未校正，p 值另列 Bonferroni 校正。历史测试年已反复使用，平移复测也非独立新样本。

## 原始成交与风险

原版 B 采用推荐参数，2023、2024、2025 依次用两周均值、指数平滑 0.30、原始信号。off 仅关闭时序平滑。raw 同时关闭留仓奖励与二次换手项。按证券代码破同分，升序中点分位 ≤10% 禁配，≥90% 头部最低配置为行业预算乘两倍行业内头部占比，并受行业预算与头部容量限制。其余风险与流动性参数见清单。无独立择时。行业按最近历史月末快照匹配预算。强制退出优先，剩余换手额度按比例缩放可选订单，不预留补仓。行业偏离绝对值严格超过 5 个百分点逐项披露。未成交量取消并保留持仓，按下周新目标重算。

按下一交易日实报开盘核验，用等价复权单位记账。简单涨停禁买、简单跌停禁卖，仅用于事后撮合，规则未经事实核验。买卖佣金各按实际成交额的 0.1%，不利滑点沿用单边 0.5、1、3 bp 情景，基金管理托管合计年化 0.9% 按周扣除，不另计印花税、业绩费。容量情景另加成交额 × 0.001 × 参与率平方根。月内调样、历史行业生效日及实际限价和容量待核验。缺正式 FF3 与无风险利率，夏普为零利率情景。

## 复现

Python 3.13，依赖版本见清单。需保留上一版 eightgpu 以及 leaf611、lgbm-unified-20261213 共用数据与求解代码。复算前另建版本目录并修改路径，以免命中现有续跑标记。CPU 树训练设 LOSS611_DEVICE=cpu，自定义目标仍需 CUDA。推理输入包含 stock_code、trade_date 和已对齐的因子列。

~~~powershell
python -B models/lgbm/pctmix/prepare.py
python -B models/lgbm/pctmix/portfolio.py build
python -B models/lgbm/pctmix/train.py
python -B models/lgbm/pctmix/run.py
python -B models/lgbm/pctmix/choose.py
python -B models/lgbm/pctmix/report.py
python -B models/lgbm/pctmix/audit.py
python -B models/lgbm/pctmix/freeze.py
python -B models/lgbm/pctmix/predict.py 2023-0-VAL features.parquet scores.parquet
~~~
