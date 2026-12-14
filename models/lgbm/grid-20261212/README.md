# lgbm-5d-industry / 20261212-grid
[本地报告](../../../outputs/lgbm-grid-20261212/report.html) · [冻结版本](../../../artifacts/models/lgbm/20261212-grid/manifest.json)
仅限授权本地研究。依赖相邻 outputs/lgbm-5d-20261212 快照，Python、LightGBM、Polars、NumPy、Pandas 版本见清单，另需 scipy、duckdb、pyarrow。将此目录脚本和 plan.md 复制到新的 outputs 子目录，在其中依次运行 python -B check.py、audit.py、grid.py、evaluate.py、metrics.py、report.py（每个脚本独立运行）。归档脚本 archive.py 绑定当前版本，新版本须改路径。grid 每深度独立拟合 2000 树并保留预测前缀，原生缺值，验证 MSE 最小。仅复现 166 项低频版本，成交限制和估计偏差详见报告。
推理时按年度 chosen-YYYY.txt 读取权重，X 为同口径已对齐的候选因子 DataFrame，非有限值转 NaN。
```python
import lightgbm as lgb
import numpy as np
m=lgb.Booster(model_file='chosen-2025.txt')
score=m.predict(X[m.feature_name()].replace([np.inf,-np.inf],np.nan).astype('float32'))
```
