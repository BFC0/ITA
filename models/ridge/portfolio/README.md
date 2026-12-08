# 三个线性模型的组合代理复算

**训练输入统一使用计算后的因子值。SFTP 直接使用供应方成品值，不按说明重算；Alpha101、VRB 等其他启用因子也读取已计算并验收的数值表。公式与代码仅用于定义、溯源及必要时生成值，不作为模型特征输入；已有值须核验版本、哈希、样本和可得时点后复用。Alpha158 仍全部禁用。**

**现行口径（2026-12-08）：禁用全部 Alpha158；直接使用 SFTP 已计算的全部 170 项低频因子值，不按公式本地重算；75 项高频仍禁用。Alpha101 保留 82 项，VRB v1 必选。历史模型和报告保留原运行事实，不能视为新口径结果。**

本目录复用 LightGBM 第三阶段的组合与撮合程序。先按模型说明，在项目授权环境复算 `outputs/linear-base-20261207` 和 `outputs/linear-panel-20261207`，并将核验通过的合成包和校验 JSON 放入 `outputs/linear-input-20261207/`，文件名为 `combined.zip` 和 `checksums.json`。使用新的本地输出目录执行。

```sh
python -B models/ridge/portfolio/run.py outputs/linear-portfolio-recheck
python -B models/ridge/portfolio/verify.py outputs/linear-portfolio-recheck
```

[模型训练与复算](../README.md) · [已完成的代理回测报告和汇总数据](../../../docs/reports/linear-portfolio-20261207/README.md)
