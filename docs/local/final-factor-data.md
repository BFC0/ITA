# ITA 分钟数据最终版

交付：[`outputs/final-factor-data-20261116/`](../../outputs/final-factor-data-20261116/)。覆盖 2016-01-04 至 2025-12-31、2,430 个市场交易日和固定 499 股。本交付是 ITA 新研究和重跑的[唯一数据集](../../README.md#唯一数据源)。TRD_Dalyr 快照 `20261111T171040402190+0800` 是配套日线的上游来源。

2026-11-17 已核对当前发布的表结构。接入时参照[最终版字段字典](final-factor-data-fields.md)核验主键、类型及空值，并按所用因子库，从[分钟 Alpha158 因子说明](minute-alpha158.md) 或[世坤分钟版可用公式清单](../../outputs/minute-alpha101-20261123/selected.json)选取公式所需的字段和位置。

| 文件 | 内容 |
| --- | --- |
| [`daily_inputs.parquet`](../../outputs/final-factor-data-20261116/daily_inputs.parquet) | 1,009,083 个证券日，冻结主表逐值保留，只新增连接键 `code,date`。信号日遵循 `research_eligible`；因子输入从 [日线字段字典](daily-fields.md)按公式选列，审计字段不作信号。 |
| [`minutes/`](../../outputs/final-factor-data-20261116/minutes/) | 年度 Parquet，60,770,152 个网格键。仅对当日有交易的证券保留固定 61 个源时间标签，主键 `code,date,clock`。有效价格是未复权实报价；`vol` 为股数、`amount` 为元、`vwap` 为两者之比。清洗复现及整日分钟审计可用 `scan_minutes()` 查上游。 |
| [`minute_eligibility.parquet`](../../outputs/final-factor-data-20261116/minute_eligibility.parquet) | 与日线同键，含窗口适用数、逐字段有效数、资格标记。无交易行保留，分钟计数为空，因子族资格为 false。 |
| [`outcomes.parquet`](../../outputs/final-factor-data-20261116/outcomes.parquet) | 单独保存 d+1、d+2 收盘证据、d+1 竞价状态与 `forward_return_d1_d2`。两个端点均有效且冻结主表的 d+2 连续日含红利收益有效时才有标签。期末超界、停牌和不合格报价留空。按信号日 `code,date` 连接，仅用于标签与执行检查。 |
| [`calendar.parquet`](../../outputs/final-factor-data-20261116/calendar.parquet)、[`coverage_by_date.csv`](../../outputs/final-factor-data-20261116/coverage_by_date.csv)、[`manifest.json`](../../outputs/final-factor-data-20261116/manifest.json) | 市场交易日历、日截面覆盖和输入输出 SHA-256。`_matched` 按该资格、`research_eligible` 和有效标签取交集；`_strict` 为七字段整窗齐全数。 |

1. **按公式取资格。** `lag=0` 为源 14:56，`lag=60` 为 13:56，`w60` 为 `lag < 60`。固定两端点的 60 分钟收益用 `ret60_endpoints_ok`，取同日 14:56 收盘价除以 13:56 收盘价减一。路径波动等要求全部依赖的价格有效：例如 60 个相邻一分钟收益需要 `w60_close_path_ok` 且 `lag60_close_ok`，不可删掉空分钟后把不相邻标签当成一分钟。OHLC、量额、逐分钟 VWAP 分别使用 `wN_ohlc_ok`、`wN_turnover_ok`、`wN_vwap_path_ok`；仅依赖单字段的公式可直接用相应 `wN_<字段>_ok == N`。窗口总 VWAP 要求完整量额和正的总量，计算 `sum(amount) / sum(vol)`。
2. **保留缺失语义。** `applicable=false` 为临停或熔断时段，最终因子输入为空。适用的正常无成交分钟保留真实零量额，不填价格；未知或冲突字段留空，原因见 `reason` 及原验收的 `gaps_YYYY.parquet`。不插值、不前向填充、不缩短固定窗，也不以日线量额替代分钟量额。聚合前检查资格，避免 `sum` 跳过空值后把部分窗口误当全窗。
3. **按同一样本检验。** 单因子使用自身资格及有效标签。比较增量时，先取各候选的共同 `code,date` 和相同标签，再比较 Rank IC 或模型效果；同时披露各自覆盖。按日、年份查看样本数与缺口集中度，样本不足或截面秩无变化时不报 IC，不能用 0 填代。信号和评分先基于当时可用输入生成，未来端点只用于事后评估，不能用来筛掉当时的可投资样本。日频研究使用本交付的标签。五周课程的周频对照使用配套日线按计划生成周频标签。

全期有 996,232 个成交证券日、980,572 个满足日线研究资格的证券日及 994,684 条非空收益标签。下表以同时满足日线研究资格且有标签的 **978,561** 个证券日为统一分母。

| 所需数据 | 可检验证券日 | 占基准 |
| --- | ---: | ---: |
| 60 标签窗七字段齐全 | 801,840 | 81.94% |
| 60 标签窗量额齐全 | 865,474 | 88.44% |
| 13:56 与 14:56 两个收盘端点 | 964,251 | 98.54% |
| 14:56 收盘单点 | 975,370 | 99.67% |

例如 2016-06-20，基准 265 个证券日中，整窗七字段齐全 96 个，两端点齐全 125 个，14:56 单点合格 264 个。2016-01-04 和 2016-01-07 的下午因熔断无资格，日线仍保留。窗口覆盖不能证明缺失随机。固定样本也不代表历史中证 500 全成分；独立收盘竞价量额覆盖为零，不能用本交付证明收盘成交或容量。

复现和核验（从项目根目录运行，输出目录名须为新名称）：

```powershell
python -B scripts/test_finalize_data.py
python -B scripts/finalize_data.py final-factor-data-rerun
```

导出逐日核对接受的分钟分片哈希、逐年回读重算窗口资格、核对主键和交易日历端点；另对最终文件回读验哈希，核对日线与冻结主表逐值一致、非空标签与 d+2 冻结收益一致。
