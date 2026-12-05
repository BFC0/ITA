# ITA 文档导航

数据源和运行命令见[项目首页](../README.md)。

## 项目计划与协作

- [项目执行约定](../AGENTS.md)
- [模型训练与交付公共要求](../shared/model_training_requirements.md)
- [行情缺失判定与补数规范](../shared/market_data_quality.md)

## 现行数据与因子

- 两份实验数据包清单（本地归档）
- [指定因子库与必选 VRB](../FACTORS.md)
- [SFTP 低频因子登记与复算](factors/sftp-low-frequency.md)

## 历史数据与因子

| 文档 | 内容 |
| --- | --- |
| [分钟数据最终版](local/final-factor-data.md) | 固定 499 股参考数据的文件、字段资格、标签及复现命令 |
| [分钟最终版字段字典](local/final-factor-data-fields.md) | 六类数据表的键、字段类型、值域、缺失语义和版本清单 |
| [Alpha158 分钟版因子说明](local/minute-alpha158.md) | 158 项公式、固定窗口、字段依赖和验收产物字段 |
| [Alpha158 分钟版输入验收](local/minute-alpha158-fit.md) | 覆盖率、全期输入资格和六日有限性抽检 |
| [世坤 Alpha101 分钟版](local/minute-alpha101/README.md) | 62 项可用公式、39 项排除原因及单日抽检 |
| [分钟字段与清洗上游](local/minute-fields.md) | 整日分钟分片、修订和审计读取入口 |
| [配套日线字段字典](local/daily-fields.md) | 日线上游、复权、收益口径和字段定义 |
| [交易所公开日行情试查](local/exchange-pilot.md) | 公开接口的试查范围、证据和复现入口 |

## 清洗与验收

- [分钟行情清洗与验收规则](local/minute-plan.md)
- [分钟行情清洗执行计划与完成状态](local/minute-execution.md)
- [本地分钟行情验收与待补证清单](local/minute-audit.md)

## 历史日线资料

- [TRD_Dalyr 发布说明](trd-dalyr/RELEASE_NOTES.md)

