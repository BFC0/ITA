# 新增因子交付

截至 2026-12-03。本页列出已上传的公式、计算入口和本地已有结果；研究状态以各目录说明为准。

| 因子集合 | 定义与入口 | 已有结果与限制 |
|---|---|---|
| 日频 Alpha158 / Alpha101 | [158 项原式](docs/factors/alpha158-daily.json)、[101 项原式](docs/factors/alpha101-daily.json) | 公式登记；未交付全期日频因子值 |
| 严格分钟 Alpha158 | [公式与窗口](docs/local/minute-alpha158.md)、[资格验收](docs/local/minute-alpha158-fit.md) | [158 项覆盖率](outputs/alpha158-minute-fit-20261116/factor_coverage.csv)；资格不等同于全期因子值 |
| 分钟 Alpha101 | [62 项可用公式及 39 项阻断](outputs/minute-alpha101-20261123/README.md)、[计算脚本](scripts/minute_alpha101.py) | [2025-12-31 样例](outputs/minute-alpha101-20261123/20251231.parquet)，非十年面板 |
| VRB v1 | [计算脚本](scripts/vrb.py) | [固定 499 股因子值](outputs/vrb-v1-20261124/factors.parquet)、[输入清单](outputs/vrb-v1-20261124/manifest.json) |
| 基本面 7 项及 4 项财报代理 | [定义目录](docs/factors/fundamental.json)、[全市场检验及公式](outputs/fundamental-full-market-20261203/README.md) | 逐年覆盖率、末日代理样例及清单；四项代理与供应方原因子并不等价，正式 PIT 证据仍缺 |
| 外部低频 170 项 / 高频 75 项 | [245 项目录](outputs/sftp-factors-20261124/catalog.json)、[来源清单](outputs/sftp-factors-20261124/manifest.json) | 241 项远端路径及字节数已核对，4 项路径待确认；远端历史原值未包含在本仓库 |

分钟 Alpha101 的计算引擎及原始公式随脚本放在 `scripts/`。运行环境除根目录依赖外，参见 [因子依赖](requirements-factors.txt)。原始行情、财报、外部仓库和历史归档仍须按运行清单在本地配置；本次上传未重新计算因子或开展收益回测。

上传文件的字节级 SHA-256 见 [交付清单](docs/factors/upload-manifest.json)。历史运行清单保留原路径和原哈希。
