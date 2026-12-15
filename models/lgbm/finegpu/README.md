# finegpu · 20261214-gpu

[模型公共规则与归档说明](../../common/README.md)

[交互报告](../../../outputs/finegpu/report.html) · [五种组合](../../../outputs/finegpu/weights.csv) · [平滑影响](../../../outputs/finegpu/effects.csv) · [冻结清单](../../../artifacts/models/finegpu/20261214-gpu/manifest.json)

## 比较设计

延续 [pctmix](../pctmix/README.md) 与 [eightgpu](../eightgpu/README.md)。研究限本地，原始及可还原数据严禁外传。prepare.py 核验 2026-12-05 合成包、使用表、因子库、旧代码与冻结模型、键表及预测哈希。复用原九档百分位混合模型及其逐年验证选权 VAL、纯百分位 L1 与 L2、Ridge、VA-Rank、IC + Pairwise、Huber + Pairwise、IC Loss、收益尺度的 L1 + 0.3 L2。另训六档，并按全部十五档逐折验证选权 V15。共 25 个模型或选择方案，各自模拟五套组合。旧版原始成交账本在 audit.py 逐周核对。

主窗从 2016–2021 训练、2022 验证、2023 测试起，每次顺延一年，共三折。平移验证起点提前四个信号周，重新筛选和拟合，测试年相同。复用 leaf611 的训练窗周度 IC、factor-library-20261212 成品值和 lgbm-weekly-opt-20261213 标签。按已完成训练窗 |t|>2 交集筛选，禁用项目九项、Alpha158、VRB 与重复别名，非有限值置缺失。低频取严格早于信号日的月末值，本地 RV20 取前一交易日。信号日全市场有效交易 A 股排除历史 ST，周键表之外的停牌及缺失行情未单独列举。预测按证券和信号日键表行序对齐。周 IC 仅用年内有效标签，组合保持跨年持仓。分区边界、因子、重要性、曲线与校准见逐折冻结 JSON。

标签为下一次开盘至再下一次开盘的复权收益减历史成分均值，周内按平均秩除以有效数。混合损失为 |r| + λr²，r 为预测减百分位，L1 系数固定为 1。新增 λ 为 15、20、25、40、50、75。梯度 (sign(r)+2λr)/(1+2λ)，单位近似曲率，初值 0。纯 L1 与 L2 沿用内置目标。LightGBM OpenCL，PyTorch CUDA，学习率 0.035，25 叶，最大深度 6，最小叶样本 2000，63 桶，path_smooth 12，种子 42，最多 300 轮。按验证混合损失早停 25 轮。V15 按验证周均 Rank IC 最大值选择，同分取较小 λ，排除纯目标。固定比例测试排名只用于描述，历史年份多次用于研究。

## 组合与成交

B 为原优化器，off 为 B 关闭时序平滑。截图优化器移除留仓奖励及二次换手项。raw 关闭时序平滑，formula 沿用 B 的年度平滑参数，m2all 三年固定两周均值。年度设置为 2023 年两周均值、2024 年指数平滑 α=0.30、2025 年不平滑。各年重新初始化信号序列，持仓和现金连续。使用可用周的排名百分位平滑，保留当周有预测的股票，再排序。按代码破同分，中点分位 ≤10% 禁配，≥90% 为头部。行业头部下限取行业预算乘行业内头部占比两倍，受预算与容量限制。行业参考为之前最近月末中证 500 权重，现金和冻结持仓参与预算。原始撮合强制退出优先，剩余换手额度按比例缩放，不设行业补仓预留。偏离绝对值超过 5 个百分点逐项披露。无独立择时。

实报开盘核验，复权等价单位记账。简单涨停禁买、简单跌停禁卖，仅事后撮合，规则未经事实核验。受阻部分当周取消，保留持仓，后续重算。佣金按买卖各自成交额 10 bp，单边不利滑点 0.5、1、3 bp，管理托管年化 0.9% 按周扣除，不另计印花税和业绩费。容量情景另加成交额 × 0.001 × 参与率平方根。历史月内调样、行业生效日、限价和容量仍待核验。缺正式 FF3 与无风险利率，夏普为零利率情景。paired.csv 对两种截图平滑分别减去同模型 raw 的共同周费后收益，共 50 次 Newey-West 4 阶检验。算术均值年化，95% 区间未校正，另列 Bonferroni 校正 p 值。

## 复现

Python 3.13，依赖见冻结清单。保留上一版代码、数据及 lgbm-unified-20261213 下 cache、solver、base 与 .deps。重跑前使用独立版本路径，防止读入旧续跑标记。LOSS611_DEVICE=cpu 可切换树训练，自定义目标仍需 CUDA。Ridge 及组合求解为 CPU。推理输入含 stock_code、trade_date 和已对齐的因子。

~~~powershell
python -B models/lgbm/finegpu/prepare.py
python -B models/lgbm/finegpu/portfolio.py build
python -B models/lgbm/finegpu/train.py
python -B models/lgbm/finegpu/run.py
python -B models/lgbm/finegpu/choose.py
python -B models/lgbm/finegpu/report.py
python -B models/lgbm/finegpu/audit.py
python -B models/lgbm/finegpu/freeze.py
python -B models/lgbm/finegpu/predict.py 2023-0-V15 features.parquet scores.parquet
~~~
