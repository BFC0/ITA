# 下载主数据包

主数据 ZIP 以 12 个分卷提供。按附件 JOIN-PARTS.md 拼接，用 PARTS-SHA256SUMS.txt 校验分卷，用 SHA256SUMS.txt 校验拼接后的主包和独立 Alpha158 配套包。

# ITA 分钟研究数据分享副本

源数据为项目登记的 final-factor-data-20261116，覆盖 2016–2025 年固定 499 股。分享副本保留年度分钟分片及其行序。大文件使用 Parquet 内层 Brotli 11 无损重写。配套包包含 Alpha158 分钟版逐因子覆盖、输入资格及六日有限性诊断。

## 读取与验证

1. 按 SHA256SUMS.txt 校验两个分享 ZIP，或直接读取同名目录里的 Parquet、CSV。
2. 从 ITA 根目录解压时，将两个 ZIP 的内层目录放在一个专用分享目录下。正式冻结目录已有同名文件时保留原件。
3. 用各分享目录 manifest.json 的 output_sha256 核对分享文件。source-manifest.json 保存原始清单，字段 distribution.files 保存两版文件的 SHA-256、字节数及重写参数。资格验收 manifest 的 input_sha256 仍记录生成验收结果时使用的冻结输入。
4. 重写文件已按原顺序对比 Arrow 字段及元数据、逐值、空值与非空 Float64 的位模式。真实数据文件中的压缩页字节随编码重写而改变。

数据表和公式见 [项目文档](https://github.com/BFC0/ITA/pull/4)。正式研究的冻结版身份仍以项目 README 为准。分享副本供获准访问的团队成员使用。

## 文件

- final-factor-data-20261116-share.zip 包含正式数据集的逻辑副本、原始清单与分享清单。
- alpha158-minute-fit-20261116-share.zip 包含因子资格产物、原始清单与分享清单。
- compression-by-file.csv 记录全量重写前后大小。
- compression-benchmark.md 记录同一年度分钟分片上各算法的比较。
