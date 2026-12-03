# ITA

截至 2026-12-03，**固定 499 股票池及其数据作为参考，全市场分钟和财报数据作为当前实验数据。** 固定池已有的验收与因子结果用于口径对照和历史复现；新实验按下述登记版本开展。全市场历史交易状态、财报首次披露及数值版本等证据仍待补齐，实验结果须披露对应限制。

- [文档导航与文件结构](docs/README.md)
- [现行计划 · 5 周与 5 人分工](docs/project/中证500指数增强项目_5周计划.md)
- [分钟数据最终版 · 数据说明](docs/local/final-factor-data.md) · [字段字典](docs/local/final-factor-data-fields.md)
- [Alpha158 分钟版 · 因子说明与公式](docs/local/minute-alpha158.md) · [输入验收](docs/local/minute-alpha158-fit.md)

## 唯一数据源

**本节登记当前实验数据与参考数据；固定 499 股票池不再作为新实验的唯一股票池。**

| 定位 | 登记数据 | 使用范围 |
|---|---|---|
| 参考数据 | 固定 499 股票池及 [final-factor-data-20261116](outputs/final-factor-data-20261116/) | 2016–2025 年分钟窗口、配套日线、资格、日历和收益标签；用于口径对照与历史复现 |
| 实验数据 | [全市场分钟数据 full-market-20261129](outputs/full-market-20261129/验收首页.md) | 2016–2025 年沪深 A 股，5,408 只历史证券、2,430 个交易日；以查询库 `scope` 为分母，北交所不在本次实验范围 |
| 实验数据 | [全市场财报三表 csmar-financials-clean-20261127](outputs/csmar-financials-clean-20261127/) | 资产负债表、利润表、现金流量表；[披露时间粗对齐](outputs/disclosure-coarse-20261203/README.md)用于探索性实验，按键匹配并披露代理日期与版本限制 |

- 开跑前按所用版本的清单核验输入文件 SHA-256，运行清单记录版本、文件哈希、股票池和资格口径：[全市场分钟清单](outputs/full-market-20261129/manifest.json) · [财报三表清单](outputs/csmar-financials-clean-20261127/manifest.json) · [粗对齐清单](outputs/disclosure-coarse-20261203/aligned/manifest.json)。参考数据按其[清单](outputs/final-factor-data-20261116/manifest.json)的 `output_sha256` 核验；历史运行按各自原清单复现。TRD_Dalyr 快照 `20261111T171040402190+0800` 是固定池配套日线的上游，清洗复现按原清单校验上游哈希。
- 分钟价格为未复权实报，日线和收益按各自字段口径使用。全市场信号按该版本的窗口资格及各公式输入资格生成；固定池参考结果沿用 `research_eligible`。未来收盘端点只用于标签及事后核验，字段缺失保留原状态。全市场扩展股票的正式日线资格及 d+1/d+2 标签尚未验收，不直接套用固定池验收结论。 [固定池配套日线字段](docs/local/daily-fields.md) · [固定池表结构](docs/local/final-factor-data-fields.md)
- 全市场交易状态仍有待核项；财报已登记为实验输入，但首次披露时间及数值版本证据仍不完整，正式 PIT 回测及归因继续登记阻断。历史成分及权重、全收益指数、行业、FF3、无风险利率及独立收盘竞价量额等缺证仍按依赖范围阻断。各实验按实际样本和覆盖率披露。新增或更换数据源须经项目负责人授权并在此登记。

SFTP 选股因子作为外部来源登记。[因子目录](outputs/sftp-factors-20261124/catalog.json)收录低频 170 项、高频 75 项，保留供应方排序方向与描述。241 项已按同名 Parquet 文件核对远端存量路径及字节数，另 4 项路径待确认。历史值保存在远端，正式入模前须冻结所用数据、核对有效日期、可得时间及本次全市场实验股票池覆盖；固定 499 股覆盖仅作参考。[来源与校验清单](outputs/sftp-factors-20261124/manifest.json)

## 因子口径

**当前因子实验以登记的全市场分钟和财报数据为输入；固定 499 股因子值、覆盖率与验收结论作为参考。** 公式登记、输入资格验收、因子值抽检和全市场实验结果分别披露。已有固定池结论不自动扩展到全市场，每次实验须记录实际股票池、输入版本、逐项资格、信号可得时间及覆盖率。

**日频原版公式库（259 项）。** [Qlib Alpha158](docs/factors/alpha158-daily.json) 收录 0.9.8 版的 158 个名称和表达式，取自项目已核验的公式清单。[世坤 Alpha101](docs/factors/alpha101-daily.json) 收录本地因子库按[论文附录 A](https://arxiv.org/pdf/1601.00991v3)整理的第 1 至 101 号原式。两份 JSON 均按名称或编号查表达式。日频窗口按交易日计，例如 Alpha158 的 ROC5 取五个交易日前的收盘价除以当日收盘价。使用当日完整日线的信号在收盘后可用。

日频原版目前登记到公式层，全期因子值及逐项输入资格待验收。日频实验使用所登记实验版本的配套日线，单独核对复权、量额单位和历史窗口；固定池复现沿用参考版本。Alpha101 的行业中性化公式还需对应层级的历史行业分组。下述 62 项筛选仅适用于分钟版。

**分钟实验候选公式：严格版 Alpha158 分钟版 158 项、世坤 Alpha101 分钟版已登记的 62 项。** 该清单源于固定池参考口径，世坤其余 39 项因字段或窗口限制暂缓使用。Alpha158 已有的全期输入资格核验与六日公式抽检，以及世坤 2025-12-31 单日因子值抽检，均属于固定池参考验收。全市场实验须基于 `full-market-20261129` 重新核验逐公式字段、窗口及有效样本，不据此宣称全市场全期因子值已验收。[Alpha158 参考验收](docs/local/minute-alpha158-fit.md) · [世坤分钟版说明与候选清单](outputs/minute-alpha101-20261123/README.md)

**自建经济因子 VRB v1（量能异动 × 布林位置）** 作为实验候选因子，现有交付为固定池参考结果。按证券计算近 5、60 条日线成交额中位数之比的对数，取正部，再乘以布林位置的相反数。布林位置为收盘价偏离 20 日均价的幅度除以两倍总体标准差，截断在 [-2, 2]。d 日收盘后可用，最早用于 d+1 执行。固定 499 股参考结果共 925,419 条有效值；全市场版本须另行计算并核验日线资格、历史窗口及覆盖率。固定池参考重算命令为 `python -B scripts/vrb.py 新运行名`。[因子值](outputs/vrb-v1-20261124/factors.parquet) · [运行清单](outputs/vrb-v1-20261124/manifest.json) · [原始提交（含 v2 weaken 段内评分研究）](artifacts/vrb-20261121/VRB因子研究_组员提交_20261121.zip)

两套分钟因子沿用参考公式的时间口径，每个交易日取源 14:56 标签及同一下午的固定分钟位置，最长回溯至 13:56。逐公式检查字段与偏移，缺失输入和非有限输出留空。全市场实验按全市场 `scope` 报告逐项覆盖率，共同样本上的因子或模型比较另报交集覆盖率。

**全市场基本面实验：L7 七项与财报代理四项。** [全市场运行检验](outputs/fundamental-full-market-20261203/README.md)以 5,408 只历史证券、10,113,478 个证券日为分母。L7 包括 `EP_TTM`、`BP_LF`、`股息率_TTM`、`Rev_YoY`、`Revenue_TTM_YoY`、`ROA_TTM_YoY`、`ROE_TTM`；前三项已按库内口径核对，其余四项为供应方成品，原生成公式待取证，观测日仍缺公告可得时间证明。

财报代理试算基于冻结三表与代理可用日，计算 `Rev_YoY`、`Revenue_TTM_YoY`、`ROA_TTM_YoY`、`ROE_TTM`，全期覆盖率分别为 79.37%、36.08%、37.25%、58.46%。这四项采用本次试算设定，尚未证明与 L7 同名因子公式一致；缺输入、零分母或历史报表尚未达到代理可用日时留空。仅靠三表重算价值类三项仍缺对应 PE/PB 或已确认的历史市值及现金分红序列。当前结果用于探索性实验，正式 PIT 回测及归因仍需首次披露与数值版本证据。[逐年覆盖与公式说明](outputs/fundamental-full-market-20261203/README.md) · [输入输出校验清单](outputs/fundamental-full-market-20261203/results/manifest.json)


固定池参考研究采用 d 日信号、d+1 收盘执行和 d+2 收盘标签到期的口径，使用参考最终版 `outcomes.parquet` 中的 `forward_return_d1_d2`，按市场交易日历推进。全市场实验采用该时序前须单独验收相应标签及资格。实际模拟成交及容量需要独立的收盘阶段量额证据。 [固定池输入验收与公式版本](docs/local/minute-alpha158-fit.md)

## 滚动预测与跟踪基准

采用 **7+1 年度滚动预测**：每折用前 7 年训练，预测紧接的 1 年；每年向前滚动 1 年并重训。选参只用这 7 年内按时间划分的验证数据。现有数据对应 2023、2024、2025 三个样本外预测年度。

组合以中证 500 为跟踪目标，按历史生效成分及权重构建，正式绩效与中证 500 全收益指数比较。缺少相应历史数据时，固定 499 股仅用于样本研究。 [五周计划与研究口径](docs/project/中证500指数增强项目_5周计划.md)

## 本地运行

从 ITA 根目录运行。现有环境已用 Python 3.13 验证。新环境安装 [Python 依赖](requirements.txt) 后可运行抽检。

```powershell
Set-Location 'D:\QuantResearch\projects\ITA'
python -m pip install -r requirements.txt
python -B scripts/audit.py smoke-01 --smoke
```

全量复现时换一个新的运行名，去掉 `--smoke`，随后对同一运行执行独立回读。

```powershell
python -B scripts/audit.py run-01
python -B scripts/verify.py run-01
```

[交易所公开日行情试查](docs/local/exchange-pilot.md)可用 `python -B scripts/exchange_pilot.py exchange-01` 重查。该命令会联网访问公开接口。

分钟最终版导出及严格版公式资格复核的命令见 [最终数据说明](docs/local/final-factor-data.md) 和 [Alpha158 分钟版验收](docs/local/minute-alpha158-fit.md)。
