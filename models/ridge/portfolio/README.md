# 三个线性模型的组合代理复算

本目录复用 LightGBM 第三阶段的组合与撮合程序。先按模型说明，在项目授权环境复算 `outputs/linear-base-20261207` 和 `outputs/linear-panel-20261207`，并将核验通过的合成包和校验 JSON 放入 `outputs/linear-input-20261207/`，文件名为 `combined.zip` 和 `checksums.json`。使用新的本地输出目录执行。

```sh
python -B models/ridge/portfolio/run.py outputs/linear-portfolio-recheck
python -B models/ridge/portfolio/verify.py outputs/linear-portfolio-recheck
```

[模型训练与复算](../README.md) · [已完成的代理回测报告和汇总数据](../../../docs/reports/linear-portfolio-20261207/README.md)
