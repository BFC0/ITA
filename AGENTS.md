# ITA 执行约定

1. 开始数据处理、因子研究、训练、回测或归因前，阅读[数据源约定](README.md#唯一数据源)与[现行策略口径](README.md#研究与复现)。现行研究与新实验以 2026-12-05 版 ITA 合成数据集为唯一数据源。计算前核验合成包及所用表的 SHA-256，记录版本、样本、覆盖率及缺口。停牌修订、复权与实报报价使用按[指定数据集修改说明](outputs/combined-data-20261205/docs/designated-dataset-changes.md)执行。合成包、登记原包及随附资料、解压文件和可还原原始记录的派生材料**严禁外传**。[本地清单与保密说明](outputs/combined-data-20261205/docs/保密说明.md)
2. 现行策略以日频特征构建周度训练样本并按周调仓。因子库使用启用的日频 Alpha158、日频 Alpha101、SFTP 低频本地重算项和必选 VRB v1。分钟因子仅供历史复现。正式训练按[因子选用要求](FACTORS.md#选用要求)执行。
3. 历史复现按原运行清单读取快照，固定 499 股参考输入位于 `outputs/final-factor-data-20261116/`。参考分钟公式包括严格版 Alpha158 和[已登记的 62 项 Alpha101](docs/local/minute-alpha101/selected.json)。
4. 以本目录为工作根。冻结结果及原清单存于 `artifacts/`，按[本地命令](README.md#本地运行)重算至 `outputs/<运行名>/`。
