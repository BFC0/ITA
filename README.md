# ITA｜中证 500 周频指数增强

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
│   ├── README.md                          # 模型目录使用说明
│   └── <模型名>/                          # 模型实现、配置和说明
├── outputs/
│   ├── combined-data-20261205/             # 数据集文件结构、处理规则和验收说明
│   └── <运行名>/                          # 本地训练和回测产物
├── artifacts/
│   └── models/<模型名>/<版本>/             # 本地冻结权重、预处理对象和版本清单
├── data/                                  # 本地数据
└── history/                               # 本地历史归档
```

[文档导航](docs/README.md) · [模型目录](models/README.md) · [因子目录](FACTORS.md) · [合成数据集文件结构](outputs/combined-data-20261205/README.md)

**2026-12-05 版 ITA 合成数据集是现行研究与新实验的唯一数据源。** 公式与已有结果见[因子目录](FACTORS.md)，其余材料见[文档导航](docs/README.md)。

策略使用日频行情计算训练特征，在每周最后一个交易日收盘后取样并预测，下一交易日开盘调仓。因子库包含启用的日频 Alpha158、日频 Alpha101、106 项 SFTP 低频本地重算因子和必选自建因子 **VRB v1**。分钟及其他高频因子、缺少必需数据或行业分类的因子禁用。[因子禁用清单](FACTORS.md#禁用规则)

## 唯一数据源

ITA 合成数据包含 15 张 Parquet 表，包括停牌修订后的日行情、修补后的日市值、月度收益、月末财务快照、财报三表、股本、分红和 6 张股票参考表。日行情截至 2026-09-30。两份登记原包用于构建、溯源与验收。[数据集说明](outputs/combined-data-20261205/README.md)

使用前核验合成包及所用表的 SHA-256，在运行清单登记数据集版本、表名、文件哈希、样本和覆盖率。[包内文件结构](outputs/combined-data-20261205/manifest.json)

**严禁外传。** 合成包、登记原包、随附资料、解压文件及可还原原始记录的派生材料仅限项目内使用。禁止提交 Git、上传外部平台或随交付材料外发。[保密说明](outputs/combined-data-20261205/docs/保密说明.md)

**待核验。** 正式回测与归因仍需历史指数成分及权重、全收益基准、FF3 和无风险利率。逐项核验日频字段、复权、证券状态和历史行业生效时间，记录覆盖和缺项。

**日市值。** 合成包内的 `market_cap.parquet` 已按挂牌披露的无限售股数和未复权收盘价补齐 35 条有成交记录的流通市值。[修补依据与验收](outputs/combined-data-20261205/docs/market-data-repairs.md)

**日线修订（2026-12-05）。** 日行情采用含现金分红的后复权研究口径。停牌日成交量留空，各价格口径沿用同一证券最近有效前收，实报成交资格仍按源交易状态判断。[指定数据集修改说明](outputs/combined-data-20261205/docs/designated-dataset-changes.md)

## 研究与复现

旧快照、外部因子数据及既有实验产物仅用于历史复现与口径对照。

- **预测。** 用日频特征构建周度样本，标签为本次调仓开盘至下次调仓开盘的个股收益减同期成分股平均收益。采用 7+1 年度滚动训练，样本外预测年度为 2023–2025 年。
- **组合。** 以历史生效成分及权重构建中证 500 增强组合，正式绩效对照中证 500 全收益指数。
- **固定池参考。** 固定 499 股的分钟窗口、配套日线和 d+1/d+2 标签按原清单复现。数据说明位于本地 `docs/local/final-factor-data.md`，分钟公式及验收记录见因子目录的历史复现章节。[因子目录](FACTORS.md)
- **全市场历史实验。** 按原清单复现旧版输入、披露代理设定和既有基本面试算。SFTP 供应方原始序列留作历史对照，现行低频特征按因子目录本地重算。分钟验收、财报三表清单、披露粗对齐和基本面试算材料见本地 `outputs/`。[低频因子登记与复算](docs/factors/sftp-low-frequency.md)

## 模型与运行产物

在 `models/<模型名>/` 存放模型实现、可复用配置和说明。每次训练或回测把运行清单、预测和指标写入 `outputs/<运行名>/`。冻结权重和预处理对象存入本地 `artifacts/models/<模型名>/<版本>/`，通过版本清单关联来源运行和权重对应的预测年度。[模型目录与版本清单](models/README.md) · [模型交付标准与存放位置](shared/model_training_requirements.md#四中证-500-指数增强项目交付标准)

## 本地运行

在已获授权并配齐归档输入的本地项目根目录运行。以下命令使用原快照抽检固定池。全量复现换用新运行名，去掉 `--smoke`，再以同名运行 `python -B scripts/verify.py 运行名`。新产物写入 `outputs/<运行名>/`。

```powershell
python -m pip install -r requirements.txt
python -B scripts/audit.py smoke-01 --smoke
```

固定池快照和验收材料从本地项目目录读取。导出与公式复核见本地 `docs/local/final-factor-data.md` 和 `docs/local/minute-alpha158-fit.md`。
