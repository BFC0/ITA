# ITA · loss611 · 20261214-gpu

[模型公共规则与归档说明](../../common/README.md)

[简单涨跌停报告](../../../outputs/loss611/simple_limits/report.html) · [历史实验报告](../../../outputs/loss611/report.html) · [输入清单](../../../outputs/loss611/inputs.json) · [冻结清单](../../../artifacts/models/loss611/20261214-gpu/manifest.json)

本地研究。依赖输出目录中已核验的 leaf611 六年窗 IC、因子库、周标签、统一研究的 cache、solver、batch 与 .deps。禁止外传原始数据及可还原数据的明细。

## 新撮合与历史复现

默认运行下方 build 命令重建面板，新面板、组合账本和搜索结果位于 outputs/loss611/simple_limits/。旧报告与冻结结果保持历史口径。仅复现旧组合时设置环境变量 ITA_LEGACY_GAP=1 并跳过 build，使用已归档面板。report.py 与 portfolio.py 共用 EXEC_OUT。报告和配套表写在所选 books 的上一级目录，缺少连续账户基准结果时报错，不回退到其他目录。报告只展示已有连续账户结果且三折模型已就绪的预测组合。

## 复现

在项目根目录使用 Python 3.13、LightGBM 4.7.0、NumPy、SciPy、Polars、DuckDB、Pandas、scikit-learn、joblib 和 Plotly。运行前检查历史清单及 CUDA 12 驱动。独立安装 CuPy 到输出目录。OpenCL 需可写的用户编译缓存。各命令按完整批次执行，训练和组合支持已完成项续跑。更改配置应新建版本及输出目录。

```powershell
python -m pip install --target outputs/loss611/gpu --no-deps cupy-cuda12x==13.6.0 fastrlock nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79
Push-Location outputs/loss611
python -B ../leaf611/verify.py
Pop-Location
python -B models/lgbm/loss611/check.py
python -B models/lgbm/loss611/train.py B0 rank L01 L02 L04
python -B models/lgbm/loss611/train.py L11 L12 L07 L09 L08 L03 L05 L06 L10 E01 E02 E03 E04 E05 C01 C02 C03 C04 C05 ridge64
python -B models/lgbm/loss611/portfolio.py build
python -B models/lgbm/loss611/queue_runs.py sensitivity
python -B models/lgbm/loss611/queue_runs.py search
python -B models/lgbm/loss611/report.py
python -B models/lgbm/loss611/freeze.py
```

推理使用 `python -B models/lgbm/loss611/predict.py 2023-0-B0 features.parquet scores.parquet`。输入须含 stock_code、trade_date 和该折已按时点对齐的因子列。输出为原始分数和验证期校准收益。CPU 版本通过训练脚本的 LOSS611_DEVICE=cpu 运行内置损失，定制梯度依然需要 CUDA。模型 ID 由信号年、验证提前周数和下表编号组成。

## 损失编号

|编号|训练目标|
|---|---|
|B0 / rank|周截面超额收益百分位 L2，分别按 L2 和周均 Rank IC 早停|
|L01 / L02 / L03|用训练窗标准差缩放超额收益，分别做 MSE、MAE、Huber|
|L04 / L05 / L06|正超额收益 BCE、温度 Logistic、绝对收益幂加权 Logistic|
|L07 / L08|1−Pearson IC、横截面标准化 MSE 的等价梯度，后者为前者两倍，归一化后相同|
|L09 / L10 / L11 / L12|成对 Logistic、成对 Hinge、ListNet Top-1、抽样 sigmoid 软排名 IC|
|E01 / E02 / E03|收益差加权排序、事前 RV20 相对训练中位数调整收益后做 MSE、涉及头部十分位的股票对加倍|
|E04 / E05|VA-Rank 按差值绝对值除以两只股票 RV20 相对值平方和的平方根加权、SoftSort 用 16 个截面分位锚点近似软排序|
|C01 / C02|MSE 或 Huber 加方向 Logistic|
|C03 / C04 / C05|MSE、Huber 或 IC 加成对 Logistic|
|ridge64|双精度填补和标准化、截断 ±5、正则强度 0.01 × 训练行数。早期 ridge 试跑因单精度溢出排除|

求导在周内进行。每周有放回抽取至多 65,536 对，过滤相同股票及排序标签并列，软排名仅过滤相同股票。自定义目标以单位对角近似曲率，普通项用首轮梯度 RMS 缩放，相关与软排名项使用非退化初始方向和每轮 RMS 稳定步长。组合项基础温度和 Huber 阈值取 1。样本外方向按验证期线性校准后正负号判断，AUC 使用原始分数。成对准确率以 Kendall tau-b 换算，受并列影响。波动分组依据当周已实现收益横截面标准差是否超过验证中位数，仅作事后诊断。

## 比较规则

主窗按 6/1/1，平移窗提前四周进入验证，同步截短训练与因子筛选。主窗禁用九项后为 339、329、306 列。核验原库无穷值转缺失；未启用 VRB。周信号日到下一调仓日严格按标签端点切分。预测评估剔除跨年未完成标签，连续组合保留跨年持仓。实际交易风险面板始于 2022-01-04，首折提前窗中更早的验证周只参加模型选择与校准。

固定 B 从历史推荐读取。formula 关闭奖励、二次换手项，raw 进一步关闭信号平滑。风险参照为信号日前最近月末权重，非成分为零，保留行业预算、头部最低配置、流动性和换手限制。独立调优对 B 和 raw 分别按每年截止点运行 300 次 TPE。无合格配置记录空值，不放宽门槛。验证窗用于收益斜率校准和配置选择，因此验证成绩不代表独立测试。各策略独立跨年持仓。

手续费单边 10 bp，滑点 0.5、1、2、3、5 bp，管理与托管合计年化 0.9% 按周列支，未另计印花税。容量情景用成交额 × 0.001 × 参与率平方根。资金单位百万元。策略无显式市场择时。本次实验仅将行业偏离超 3% 或投资率低于 95% 的固定方案用于诊断。自 2026-12-14 起，新实验执行以下约束。行业偏离采用 ±5 个百分点的弱约束。各行业组合权重相对中证 500 同期行业权重的偏离允许超出该范围，但偏离绝对值超过 5 个百分点时，必须在报告中单独披露。受阻订单当期取消，后续按新目标重算。历史开盘有效限价、月内调样与行业生效日未完整核验，采用 4.5% 跳幅代理，不能据此认定实际容量。FF3、无风险利率缺正式输入，夏普为零利率情景，不提供正式归因。HAC 与循环区块抽样使用共同周，Bonferroni 按同一滞后下所有比较修正。研究使用过往已观察年份和全样本覆盖禁用名单。

详见输出目录中 prediction、performance、weekly、ic-tests、portfolio-tests 以及 books 和 search。各折键表和同名 NPY 行序一致。冻结 JSON 包含因子顺序、分区、校准、验证曲线与重要性。手工比较前请先检查报告完成度及风险约束。

默认执行 finish.py 仅刷新简单涨跌停报告，跳过历史固定摘要和冻结。仅在 ITA_LEGACY_GAP=1 且历史全部队列结束后执行 `python -B models/lgbm/loss611/finish.py` 生成带摘要的最终报告、独立调参表和运行清单。
