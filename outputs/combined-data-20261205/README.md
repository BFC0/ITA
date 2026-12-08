# ITA 合成数据集

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，VRB v1 必选。历史模型和报告保留原运行事实，不能视为新口径结果。**

2026-12-05 版用于现行研究与新实验。日行情覆盖至 2026-09-30，采用停牌修订版和修补后的日市值。

合成包在授权环境中的文件名为 combined.zip，内含 15 张 Parquet 表。日行情、日市值、月度收益、月末财务快照、财报三表、股本和分红位于包根目录，6 张股票参考表位于 ref_data/。[包内文件结构](manifest.json)

- [停牌修订、复权与回测取用](docs/designated-dataset-changes.md)
- [日行情缺行与市值修补](docs/market-data-repairs.md)
- 汇总验收：[停牌修订](docs/audit/suspension-adjustment.json) · [市值修补](docs/audit/market-cap-repair.json) · [沪市](docs/audit/sse-acceptance.json) · [深市](docs/audit/szse-acceptance.json)
- [数据质量与覆盖缺口](docs/data-quality.md)
- [数据访问与保密说明](docs/保密说明.md)

在授权环境中从本地校验清单取得 SHA-256，验证合成包及所用表。运行时登记版本、表名、哈希、样本、覆盖率及缺口。
