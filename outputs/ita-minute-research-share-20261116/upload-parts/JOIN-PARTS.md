# ITA 主包分卷

下载所有 .part01 至 .part12 附件到同一目录。先按 PARTS-SHA256SUMS.txt 校验各分卷，再按编号顺序以二进制拼接，得到 final-factor-data-20261116-share.zip。

以下 Python 命令在下载目录执行：

```python
from pathlib import Path
from shutil import copyfileobj

name = "final-factor-data-20261116-share.zip"
parts = sorted(Path(".").glob(name + ".part??"))
assert len(parts) == 12
with open(name, "xb") as result:
    for part in parts:
        with part.open("rb") as stream:
            copyfileobj(stream, result)
```

按 SHA256SUMS.txt 核对拼接后的 ZIP，再解压。Alpha158 配套 ZIP 可直接解压。
