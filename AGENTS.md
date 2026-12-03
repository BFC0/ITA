# ITA 执行约定

开始数据处理、因子研究、训练、回测或归因前，读取 [README 的唯一数据源约定](README.md#唯一数据源)及[现行五周计划](docs/project/中证500指数增强项目_5周计划.md)。新研究和重跑使用 README 登记的分钟数据最终版及其衍生数据，可用因子包括严格版 Alpha158 分钟版及世坤 Alpha101 分钟版中[已登记的 62 项公式](outputs/minute-alpha101-20261123/selected.json)。开始计算前按数据集清单核验所用文件的 SHA-256。历史复现按原运行清单使用对应快照。遇到必需字段缺口时，按 README 记录阻断范围。

以本目录为工作根。正式研究输入从 `outputs/final-factor-data-20261116/` 读取。清洗与导出复现按清单读取 `data/snapshots/` 等已登记上游。新运行写入 `outputs/<运行名>/`。冻结结果及其原始清单保存在 `artifacts/`，按 [README 的本地命令](README.md#本地运行)重算到新目录。
