# eightgpu · 20261214-gpu

[模型公共规则与归档说明](../../common/README.md)

[研究报告](../../../outputs/eightgpu/report.html) · [冻结清单](../../../artifacts/models/eightgpu/20261214-gpu/manifest.json) · [逐折训练](../../../outputs/eightgpu/fits.csv) · [配对比较](../../../outputs/eightgpu/paired.csv)

[行业偏离特别披露](../../../outputs/eightgpu/disclosure.csv) · [关闭平滑的变化](../../../outputs/eightgpu/smooth.csv)

六个既有模型和 Ridge 复用 sixgpu 的冻结权重、预测和样本键表，prepare.py 核验 SHA-256。训练代码见 [sixgpu](../sixgpu/README.md)。只补训 P1 和 P12。三种组合均重新运行，八项配对检验比较 off 与 B。验证提前四周复测与主窗共用测试期。原始成交复核以 sixgpu 的 simple_limits/books 为参照。

## 数据与方法

本地研究，原始及可还原数据严格限项目内使用。复用 ITA 2026-12-05 合成包、factor-library-20261212 已计算值、leaf611 周 IC 和 lgbm-weekly-opt-20261213 周标签。仅在信号日有有效交易和正成交额、未触发历史 ST 标志的 A 股中预测。universe.csv 从周键表统计，excluded.parquet 记录其中的 ST 排除，未涵盖周键表之外的停牌及缺失行情。标签采用下次开盘至再下次开盘的复权收益减历史成分等权均值。历史成分采用之前月末代理，月内调样及行业生效日仍待核验。低频使用信号日前最近月末成品，本地 RV20 用前一交易日。排除项目九项禁用、Alpha158、VRB 和别名，按已结束六年训练窗逐折取 |t|>2 交集，见 selection.csv 和各折 coverage.csv。非有限值置缺失，树原生处理。

主窗 2016–2021 训练、2022 验证、2023 测试，依次顺延两次。复测验证起点提前四个信号周，重做筛选和拟合。剔除端点跨界训练及验证标签，测试预测保留当周可选证券，IC 仅统计标签完整的年内周。键表与同标识 NPY 逐行对齐。冻结 JSON 记录分区首末信号、最大标签终点、周数、行数、有效数、因子、增益、校准和验证曲线。

沿用 loss611 的 25 叶、深度 6、最小叶样本 2000、学习率 0.035、path_smooth 12、63 桶、种子 42，最多 300 轮，早停 25 轮。B0 对周超额收益百分位做 L2 并按验证 L2 早停。新增 P1 为百分位 L1，以 LightGBM 内置 L1 拟合，按验证 L1 早停。P12 为百分位 L1＋L2 等权组合，残差 r 取预测减周百分位，PyTorch CUDA 梯度为 (sign(r)+2r)/3，单位近似曲率，按验证 |r|+r² 早停。其余对训练标准差缩放的超额收益使用 PyTorch CUDA 计算梯度，单位近似曲率，按验证周均 Rank IC 早停。E04 为 VA-Rank，成对 Logistic 权重正比于收益差绝对值除以两股相对 RV20 的平方和平方根。C05、C04 分别为 IC 和 Huber 加成对 Logistic，阈值 1，配对项系数从 0.1、0.3、1、3、10 按当折验证 IC 选择。L07 为 1−Pearson IC。以上按首轮梯度均方根归一化，IC 逐轮归一化。每周至多抽 65536 对，过滤并列。mix03 梯度为 (sign(r)+0.6r)/1.6，r 为预测减标签。Ridge 仅作同窗预测参照，训练期均值填补、标准化截断 ±5，惩罚为样本数的 1%。GPU 浮点归约可能产生重跑差异。

## 组合

固定采用 lgbm-plan-20261213/recommended.json 的年度 B，各损失共享参数。原版依次采用 2 周均值、指数平滑 0.30、原始分数。原版无平滑 off 仅将时序平滑设为 raw，保留 B 的其他参数。截图版沿用 loss611 raw，全程关闭时序平滑、留仓奖励和二次换手惩罚。两者均保留线性换手成本、对角主动风险惩罚和流动性上限。2025 年参数相同，跨年持仓可能不同。组合预期收益取验证期非负校准斜率乘中心化排名。按股票代码破同分，升序中点分位 ≤10% 禁配，≥90% 为头部。行业内头部下限取行业预算乘头部数量占比的两倍，受行业预算及头部容量限制。目标尽量匹配上月末基准行业预算，不能成交时保留持仓，行业偏离严格超过 ±5 个百分点逐项披露，保留原始成交。强制退出后按剩余换手额度等比例缩放可选订单，不为行业下限预留补仓。冻结持仓仍占用行业预算。

周末收盘估值，次交易日实报开盘核验，用等价复权单位记账。简单涨停禁买、简单跌停禁卖，仅用于事后成交，规则未经事实核验。受阻部分取消，下一周重算。买卖各按成交额收 10 bp。单边不利滑点沿用研究情景 0.5、1、3 bp，等价扣费，未复核有效限价。基金层每周扣 0.9%/52，不计业绩费、印花税。容量另测 1000、5000、10000 万元，冲击为成交额乘 0.001 乘参与率平方根，无实盘容量结论。未启用择时。缺正式 FF3 和无风险利率，夏普按零利率估算。paired.csv 用对应周基金净收益差做 Newey-West 4 阶检验，算术均值年化，95% 区间未校正，p 值另列 8 次 Bonferroni 校正。历史测试期已反复用于研究。

## 本地复现

Python 3.13，依赖版本见清单，保留 outputs/lgbm-unified-20261213 下 cache、solver、base 与 .deps。运行前新建独立版本并同步修改脚本路径，避免复用已完成标识。CPU 树训练设 LOSS611_DEVICE=cpu，自定义梯度仍需 CUDA。本次 LightGBM 使用 OpenCL，PyTorch 使用 CUDA，Ridge 与组合求解使用 CPU。

~~~powershell
python -B models/lgbm/eightgpu/prepare.py
python -B models/lgbm/eightgpu/portfolio.py build
python -B models/lgbm/eightgpu/train.py P1 P12
python -B models/lgbm/eightgpu/run.py
python -B models/lgbm/eightgpu/report.py
python -B models/lgbm/eightgpu/audit.py
python -B models/lgbm/eightgpu/freeze.py
python -B models/lgbm/eightgpu/predict.py 2023-0-B0 features.parquet scores.parquet
~~~

推理输入含 stock_code、trade_date 与该折已对齐因子。输出原始分数和线性校准预测，组合另按周排序。

