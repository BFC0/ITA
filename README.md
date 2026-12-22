# ITA｜全市场周频选股与中证 500 基准比较

[Graph-VA-Rank V3 第三轮报告（2023–2025）](outputs/graphv3/report.md) · [代码与冻结模型](models/graphva3/README.md)

分版本报告　[LightGBM L2](models/lgbm/l2/README.md) · [LightGBM M1](models/lgbm/m1/README.md) · [VA-Rank](models/lgbm/va-rank/README.md) · [Graph-VA-Rank V3](models/graphva3/README.md) · [Graph-VA-Rank 3∶9∶4](models/lgbm/graph394/README.md)

**三轮年度滚动（2026-12-13）**　新实验采用 6/1/1。训练、验证、测试依次为 2016–2021 / 2022 / 2023、2017–2022 / 2023 / 2024、2018–2023 / 2024 / 2025。仅六年训练数据参与筛选和拟合，验证年用于选参和早停，测试年仅评估。下文旧版因子数量、模型配置及命令仅供历史复现。

**低覆盖率因子规则（2026-12-13）**　新实验在筛选前按[固定名单](FACTORS.md#低覆盖率因子禁用名单)禁用 9 项 SFTP 因子。原 14 项中仅保留 `a191_140`、`a191_121`、`sftp__RV`、`a101_088`、`sftp__RTN_1200D` 的候选资格。

**低频来源**　默认启用本地核验版 `local__RealizedVolatility_20D`，按周信号日前一交易日取值。该项占用同名低频因子的一个名额，不与供应方版本并用。其余启用的 160 项低频只用供应方成品。

**选股与组合现行口径（2026-12-14）：在历史时点符合资格的全市场 A 股中训练和预测，不以中证 500 成分身份限定候选池，不固定选前 500 只或固定持有 500 只。中证 500 全收益指数用于业绩比较，历史行业／板块分布及权重用于计算主动风险暴露，不作为逐股复制的底仓。行业偏离采用 ±5 个百分点的弱约束。各行业组合权重相对中证 500 同期行业权重的偏离允许超出该范围，但偏离绝对值超过 5 个百分点时，必须在报告中单独披露。按当周合格候选池的模型预测得分排序，超配排名头部 10% 的股票，将排名尾部 10% 的股票目标权重设为零；10% 指排名分位，不指加仓幅度。持仓数量由事前冻结的收益、风险、成本和流动性规则自动确定。超配参照及幅度、分位边界和并列分数处理须仅用训练与验证期确定并登记。**

**默认因子筛选（2026-12-13）**　排除禁用项后，仅使用全期各训练窗周度 Rank IC 均值检验均满足 `|t| > 2` 的因子。滚动回测逐折仅使用当时已完成的训练窗，含当折。[因子选用要求](FACTORS.md#选用要求)

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、Alpha191、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-13）：禁用全部 Alpha158；按[禁用名单](FACTORS.md#低覆盖率因子禁用名单)排除 9 项，低频使用 160 项 SFTP 成品和 1 项本地 RV20，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，Alpha191 已核验 186 项周信号值，六年窗去重后逐折入模 165、163、160 项，另有 5 项禁用，VRB v1 自 2026-12-12 起为可选自建因子，不再强制入模。历史模型和报告保留原运行事实，不能视为新口径结果。**

仓库链接：[https://github.com/BFC0/ITA](https://github.com/BFC0/ITA)

## 项目结构

```text
ITA/
├── README.md                              # 项目首页
├── AGENTS.md                              # 项目执行约定
├── FACTORS.md                             # 因子目录
├── docs/                                  # 项目文档与因子说明
├── shared/
│   ├── market_data_quality.md             # 行情缺失与补数规则
│   └── model_training_requirements.md     # 模型训练与交付标准
├── scripts/                               # 数据处理、因子计算与复现脚本
├── requirements.txt                       # 项目运行依赖
├── requirements-factors.txt               # 因子计算依赖
├── models/
│   ├── README.md                          # 模型导航
│   ├── common/                            # 公共规则与版本归档
│   ├── lgbm/                              # LightGBM 基础实现与子版本
│   │   ├── artifacts/、experiments/、reports/  # 公开冻结权重、实验与报告
│   │   ├── grid-20261212/、leaves-20261212/    # 网格与最小叶样本
│   │   ├── lgbm_nn/                       # 神经网络特征 + LightGBM
│   │   ├── loss611/、pctmix/              # 损失函数与组合实验
│   │   └── sixgpu/、eightgpu/、finegpu/    # GPU 实验
│   ├── xgboost/                           # XGBoost（仅历史研究报告）
│   ├── elastic_net/                       # Elastic Net
│   ├── lasso/                             # Lasso
│   ├── random_forest/                     # 随机森林
│   └── ridge/                             # Ridge
├── outputs/
│   ├── combined-data-20261205/             # 数据集文件结构、处理规则和验收说明
│   └── <运行名>/                          # 本地训练和回测产物
├── artifacts/
│   └── models/<模型名>/<版本>/             # 本地冻结权重、预处理对象和版本清单
├── data/                                  # 本地数据
└── history/                               # 本地历史归档
```

[文档导航](docs/README.md) · [模型目录](models/README.md) · [因子目录](FACTORS.md) · [合成数据集文件结构](outputs/combined-data-20261205/README.md)

**2026-12-05 版 ITA 合成数据集是行情、标签及本地计算特征的数据源；SFTP 低频特征直接使用供应方已计算因子值。** 公式与已有结果见[因子目录](FACTORS.md)，其余材料见[文档导航](docs/README.md)。

项目研究全市场周频多因子选股，以中证 500 全收益指数为业绩基准，并参照其行业／板块分布计算风险暴露。现有成分池实验保留为历史对照。

## 唯一数据源

ITA 合成数据包含 15 张 Parquet 表，包括停牌修订后的日行情、修补后的日市值、月度收益、月末财务快照、财报三表、股本、分红和 6 张股票参考表。日行情截至 2026-09-30。两份登记原包用于构建、溯源与验收。[数据集说明](outputs/combined-data-20261205/README.md)

使用前核验合成包及所用表的 SHA-256，在运行清单登记数据集版本、表名、文件哈希、样本和覆盖率。[包内文件结构](outputs/combined-data-20261205/manifest.json)

**严禁外传。** 合成包、登记原包、随附资料、解压文件及可还原原始记录的派生材料仅限项目内使用。禁止提交 Git、上传外部平台或随交付材料外发。[保密说明](outputs/combined-data-20261205/docs/保密说明.md)

**待核验。** 正式周频回测与归因仍需核验月内调样和权重、FF3 和无风险利率。逐项核验日频字段、复权、证券状态和历史行业生效时间，记录覆盖和缺项。

### 中证 500 全收益与月末权重（2026-12-13）

新实验使用 [H00905 收盘点位](data/benchmarks/csi500/H00905.csv) 和 [月末权重合并表](data/benchmarks/csi500/csi500_month_end_weights_201512_202609.parquet)。2015-12-31 为期初参考，截至 2026-09-30，按合成行情日历核验共 2,612 个交易日、130 个月末，每期 500 只。指数收益按相邻估值日收盘点位比值减一计算。权重沿用下述镜像提交，单位为百分数。历史运行保留原文件。

[中证指数原始接口](https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=H00905&startDate=20151231&endDate=20260930) · [本地核验清单与 SHA-256](outputs/csi500-check-20261213/audit.json)

### 中证 500 月末成分与权重

2026-12-06 已归档 2016 年 1 月至 2025 年 12 月的 120 期月末快照。每期 500 只，共 60,000 条成分权重。另有 2015-12-31 快照供期初参考。数据来源为 Tushare 的月度指数成分权重表，经 DoltHub 公开镜像取得。文件存于 `data/benchmarks/csi500/`。[Tushare 字段说明](https://tushare.pro/document/2?doc_id=96) · [DoltHub 镜像](https://www.dolthub.com/repositories/chenditc/investment_data)

[月末权重主表](data/benchmarks/csi500/csi500_month_end_weights_201601_202512.parquet) · [2015 年末参考快照](data/benchmarks/csi500/csi500_month_end_weights_20151231.parquet) · [原始镜像导出](data/benchmarks/csi500/ts_index_weight_000905_raw_201512_202512.csv) · [验收清单与 SHA-256](data/benchmarks/csi500/manifest.json)

复现时，在镜像提交 `j1mjd0rt8uv4bkgrrin8hktp5fkanh36` 的 `ts_index_weight` 表筛选 `index_code = '000905.SH'`、`trade_date BETWEEN '2015-12-01' AND '2025-12-31'`。按 `trade_date, stock_code` 排序，保留原权重百分数。中航成飞的新代码 `302132.SZ` 于 2025-02-17 开市启用，移除此前 14 期与 `300114.SZ` 权重相同的新代码行。主表首末快照为 2016-01-29 和 2025-12-31，每期权重合计为 99.984% 至 100.019%。[深交所披露公告](https://disc.static.szse.cn/download/disc/disk03/finalpage/2025-02-15/cedb693a-f5ee-4463-9682-ea33d406b569.PDF)

月末快照可用于月末对照。周频研究按信号时点实际可取得的最近一期快照取值，正式归因仍需核验月内换样、生效日及日度权重。

**日市值。** 合成包内的 `market_cap.parquet` 已按挂牌披露的无限售股数和未复权收盘价补齐 35 条有成交记录的流通市值。[修补依据与验收](outputs/combined-data-20261205/docs/market-data-repairs.md)

**日线修订（2026-12-05）。** 日行情采用含现金分红的后复权研究口径。停牌日成交量留空，各价格口径沿用同一证券最近有效前收，实报成交资格仍按源交易状态判断。[指定数据集修改说明](outputs/combined-data-20261205/docs/designated-dataset-changes.md)

## 研究与复现

**简单涨跌停（2026-12-14，未经事实核验）。** 默认按证券和交易日读取合成数据集附表 `simple_limits.parquet`。非停牌日未复权开、高、低、收均为同一有效正价，且源收盘标志 `limit_up=1` 或 `limit_down=1` 时，分别标记 `simple_limit_up` 或 `simple_limit_down`。**简单涨停禁买、可卖，简单跌停禁卖、可买。** 允许方向仍须满足其他成交条件。跌停时强制退出也不得成交，未卖出部分保留持仓，未成交部分不计费。仅用于训练、验证和测试中的事后成交模拟，不得用执行日全天信息提前筛选信号、排名或生成目标权重。

**手续费现行口径（2026-12-12）：使用双边 1/1000 手续费，即买入、卖出分别按实际成交金额的 0.001（0.1%，10 bp）计提。每期手续费 =（买入成交金额 + 卖出成交金额）× 0.001；未成交部分不计费。滑点、税费和冲击成本另列，避免重复计费。现行回测与模型比较统一采用此口径，历史结果保留原运行费率，未经重跑不视为本口径结果。**

旧快照、外部因子数据及既有实验产物仅用于历史复现与口径对照。

- **现行策略。** 训练窗口、预测标签、基准、调仓和成交规则见[模型训练与交付公共要求](shared/model_training_requirements.md)。
- **固定池参考。** 固定 499 股的分钟窗口、配套日线和 d+1/d+2 标签按原清单复现。数据说明位于本地 `docs/local/final-factor-data.md`，分钟公式及验收记录见因子目录的历史复现章节。[因子目录](FACTORS.md)
- **全市场历史实验。** 按原清单复现旧版输入、披露代理设定和既有基本面试算。SFTP 直接使用供应方已计算的全部低频因子值。分钟验收、财报三表清单、披露粗对齐和基本面试算材料见本地 `outputs/`。[低频因子登记与复算](docs/factors/sftp-low-frequency.md)

## 模型与运行产物

LightGBM 的基础代码、子版本、公开冻结权重和报告见 [LightGBM 模型目录](models/lgbm/README.md)。[XGBoost 模型目录](models/xgboost/README.md)目前仅收录历史报告，未发布训练代码或权重。

在 `models/<模型名>/` 存放模型实现、可复用配置和说明。每次训练或回测把运行清单、预测和指标写入 `outputs/<运行名>/`。冻结权重和预处理对象存入本地 `artifacts/models/<模型名>/<版本>/`，通过版本清单关联来源运行和权重对应的预测年度。[模型导航](models/README.md) · [版本清单](models/common/storage.md) · [模型交付标准与存放位置](shared/model_training_requirements.md#四中证-500-指数增强项目交付标准)

## 本地运行

在已获授权并配齐归档输入的本地项目根目录运行。以下命令使用原快照抽检固定池。全量复现换用新运行名，去掉 `--smoke`，再以同名运行 `python -B scripts/verify.py 运行名`。新产物写入 `outputs/<运行名>/`。

```powershell
python -m pip install -r requirements.txt
python -B scripts/audit.py smoke-01 --smoke
```

固定池快照和验收材料从本地项目目录读取。导出与公式复核见本地 `docs/local/final-factor-data.md` 和 `docs/local/minute-alpha158-fit.md`。
