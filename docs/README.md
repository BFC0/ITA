# ITA 文档导航

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，VRB v1 必选。历史模型和报告保留原运行事实，不能视为新口径结果。**

数据源、目录树和运行命令见[项目首页](../README.md)。

## 项目计划与协作

- [项目执行约定](../AGENTS.md)
- [模型训练与交付公共要求](../shared/model_training_requirements.md)
- [行情缺失判定与补数规范](../shared/market_data_quality.md)

## 现行数据与因子

- [合成数据集与清洗验收](../outputs/combined-data-20261205/README.md)

- [数据访问与保密说明](../outputs/combined-data-20261205/docs/保密说明.md)
- [指定数据集修改说明](../outputs/combined-data-20261205/docs/designated-dataset-changes.md)
- [指定因子库与必选 VRB](../FACTORS.md)
- [SFTP 低频因子登记与复算](factors/sftp-low-frequency.md)

## 历史数据与因子

| 文档 | 内容 |
| --- | --- |
| [分钟数据最终版](local/final-factor-data.md) | 固定 499 股参考数据的文件、字段资格、标签及复现命令 |
| [分钟最终版字段字典](local/final-factor-data-fields.md) | 六类数据表的键、字段类型、值域、缺失语义和版本清单 |
| Alpha158 分钟版因子说明（本地历史归档） | 158 项公式、固定窗口、字段依赖和验收产物字段 |
| Alpha158 分钟版输入验收（本地历史归档） | 覆盖率、全期输入资格和六日有限性抽检 |
| [世坤 Alpha101 分钟版](local/minute-alpha101/README.md) | 62 项可用公式、39 项排除原因及单日抽检 |
| [分钟字段与清洗上游](local/minute-fields.md) | 整日分钟分片、修订和审计读取入口 |
| [配套日线字段字典](local/daily-fields.md) | 日线上游、复权、收益口径和字段定义 |
| [交易所公开日行情试查](local/exchange-pilot.md) | 公开接口的试查范围、证据和复现入口 |

## 清洗与验收

- [分钟行情清洗与验收规则](local/minute-plan.md)
- [分钟行情清洗执行计划与完成状态](local/minute-execution.md)
- [本地分钟行情验收与待补证清单](local/minute-audit.md)
- 本地缺口试查记录见 分钟缺口（本地归档）、公开网页（本地归档）和 Investing 试查（本地归档）。

## 历史与冻结证据

- [已废止的五周计划](archive/中证500指数增强项目_5周计划.md)
- [原八周计划](archive/中证500指数增强项目_8周计划.md)
- 迁移报告（本地归档）
- 冻结证据见 分钟验收（本地归档）和 TRD_Dalyr 发布说明（本地归档）。
- 历史副本见 早期项目备份（本地归档）和 数据源、GitHub 发布与项目整理记录（本地归档）。
