# ITA

截至 2026-11-17，固定 499 股的分钟窗口和日线端点已完成全期验收，分钟最终版已交付，Alpha158 分钟版已完成全期输入资格核验和六日公式抽检。下一步是生成正式因子值并开展首轮日频验证。历史中证 500 成分及权重和独立收盘竞价量额仍待补证。

- [文档导航与文件结构](docs/README.md)
- [现行计划 · 5 周与 5 人分工](docs/project/中证500指数增强项目_5周计划.md)
- [分钟数据最终版 · 数据说明](docs/local/final-factor-data.md) · [字段字典](docs/local/final-factor-data-fields.md)
- [Alpha158 分钟版 · 因子说明与公式](docs/local/minute-alpha158.md) · [输入验收](docs/local/minute-alpha158-fit.md)

## 唯一数据源

**ITA 的新研究和重跑统一使用分钟数据最终版 [final-factor-data-20261116](outputs/final-factor-data-20261116/)。** 数据集覆盖 2016-01-04 至 2025-12-31、2,430 个市场交易日和固定 499 股，包括 13:56–14:56 分钟窗口、配套日线、分钟资格、交易日历和独立收益标签。所有研究派生量从该版本生成。

- 开跑前按 [数据集清单](outputs/final-factor-data-20261116/manifest.json) 的 `output_sha256` 核验所用文件，运行清单记录数据集版本和文件哈希。TRD_Dalyr 快照 `20261111T171040402190+0800` 是配套日线的上游，清洗复现按原清单校验上游哈希。历史运行按各自清单复现。
- 分钟价格为未复权实报，配套日线和收益按各自字段口径使用。信号按 `research_eligible` 和各公式的输入资格生成，未来收盘端点只用于标签及事后核验。字段缺失保留原状态。 [配套日线字段](docs/local/daily-fields.md) · [最终版表结构](docs/local/final-factor-data-fields.md)
- 历史成分及权重、全收益指数、行业、财报、FF3、无风险利率及独立收盘竞价量额仍缺证。依赖这些输入的正式结果登记阻断。固定 499 股结果按实际样本披露。新增或更换数据源须经项目负责人授权并在此登记。

SFTP 选股因子作为外部来源登记。[因子目录](outputs/sftp-factors-20261124/catalog.json)收录低频 170 项、高频 75 项，保留供应方排序方向与描述。241 项已按同名 Parquet 文件核对远端存量路径及字节数，另 4 项路径待确认。历史值保存在远端，正式入模前须冻结所用数据、核对有效日期、可得时间及固定 499 股覆盖。[来源与校验清单](outputs/sftp-factors-20261124/manifest.json)

## 因子口径

**日频原版公式库（259 项）。** [Qlib Alpha158](docs/factors/alpha158-daily.json) 收录 0.9.8 版的 158 个名称和表达式，取自项目已核验的公式清单。[世坤 Alpha101](docs/factors/alpha101-daily.json) 收录本地因子库按[论文附录 A](https://arxiv.org/pdf/1601.00991v3)整理的第 1 至 101 号原式。两份 JSON 均按名称或编号查表达式。日频窗口按交易日计，例如 Alpha158 的 ROC5 取五个交易日前的收盘价除以当日收盘价。使用当日完整日线的信号在收盘后可用。

日频原版目前登记到公式层，全期因子值及逐项输入资格待验收。日频计算使用唯一数据源中的配套日线，单独核对复权、量额单位和历史窗口。Alpha101 的行业中性化公式还需对应层级的历史行业分组。下述 62 项筛选仅适用于分钟版。

**项目可用因子包括严格版 Alpha158 分钟版的 158 项公式，以及世坤 Alpha101 分钟版的 62 项公式。** 世坤 101 项原式中，39 项因字段或窗口限制暂缓使用。世坤分钟版的因子值抽检覆盖 2025-12-31 一个交易日。[世坤分钟版说明与可用清单](outputs/minute-alpha101-20261123/README.md)

**自建经济因子 VRB v1（量能异动 × 布林位置）** 已加入研究因子池。按证券计算近 5、60 条日线成交额中位数之比的对数，取正部，再乘以布林位置的相反数。布林位置为收盘价偏离 20 日均价的幅度除以两倍总体标准差，截断在 [-2, 2]。d 日收盘后可用，最早用于 d+1 执行。固定 499 股共 925,419 条有效值。重算命令为 `python -B scripts/vrb.py 新运行名`。[因子值](outputs/vrb-v1-20261124/factors.parquet) · [运行清单](outputs/vrb-v1-20261124/manifest.json) · [原始提交（含 v2 weaken 段内评分研究）](artifacts/vrb-20261121/VRB因子研究_组员提交_20261121.zip)

两套分钟因子每个交易日取源 14:56 标签及同一下午的固定分钟位置，最长回溯至 13:56。逐公式检查字段与偏移，缺失输入和非有限输出留空。共同样本上的因子或模型比较另报覆盖率。

首轮日频研究采用 d 日信号、d+1 收盘执行和 d+2 收盘标签到期的口径。使用最终版 `outcomes.parquet` 中的 `forward_return_d1_d2`，按市场交易日历推进。实际模拟成交及容量需要独立的收盘阶段量额证据。 [输入验收与公式版本](docs/local/minute-alpha158-fit.md)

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
