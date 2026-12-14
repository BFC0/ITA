"""Local supplementary daily flags. 简单涨跌停判断未经事实核验。"""
import hashlib
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/combined-data-20261205"
FLAGS = DATA / "simple_limits.parquet"
KEY = ["stock_code", "trade_date"]
NOTE = "未复权开高低收相等且源收盘涨跌停标志为1，排除停牌。未经事实核验，仅收盘后可知。"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def classify(frame):
    c = pl.col
    price = c("close_price")
    flat = ((c("trade_status") != "停牌") & price.is_finite() & (price > 0)
            & pl.all_horizontal([c(f"{k}_price") == price for k in ("open", "high", "low")]))
    return frame.select(*KEY, *[
        (flat & (c("limit_" + side) == 1)).fill_null(False).alias("simple_limit_" + side)
        for side in ("up", "down")
    ])


def build():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf8"))
    source = manifest["members"]["eod_prices.parquet"]
    path = ROOT / source["source"]
    for file, expected in [(DATA / "combined.zip", manifest["zip_sha256"]), (path, source["sha256"])]:
        if digest(file) != expected:
            raise ValueError(f"SHA-256 mismatch: {file}")
    raw = pl.scan_parquet(path)
    flags = classify(raw).collect()
    up, down = flags["simple_limit_up"], flags["simple_limit_down"]
    if flags.height != source["rows"] or (up & down).any() or flags.select(KEY).is_duplicated().any():
        raise ValueError("Bad coverage, duplicate keys or conflicting directions")
    flags.write_parquet(FLAGS, compression="zstd")
    info = dict(version=DATA.name, note=NOTE, zip_sha256=manifest["zip_sha256"],
                source=source, rows=flags.height, stocks=flags["stock_code"].n_unique(),
                start=flags["trade_date"].min(), end=flags["trade_date"].max(),
                up=up.sum(), down=down.sum(), coverage=1, gaps=manifest["coverage_notes"][0],
                sha256=digest(FLAGS))
    FLAGS.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    print(info)


if __name__ == "__main__":
    build()
