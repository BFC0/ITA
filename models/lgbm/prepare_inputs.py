"""Stage and verify the specified ITA archive and registered benchmark snapshots."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

import polars as pl

from build_weekly import ROOT, digest

TABLES = (
    "eod_prices.parquet", "market_cap.parquet", "fin_pit_monthly.parquet", "income.parquet",
    "cashflow.parquet", "dividend.parquet", "ref_data/AShareDescription.parquet",
)


def main(out):
    source = ROOT / "outputs/combined-data-20261205"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    archive = source / "combined.zip"
    assert digest(archive) == manifest["zip_sha256"]
    benchmark = ROOT / "data/benchmarks/csi500"
    bm = json.loads((benchmark / "manifest.json").read_text(encoding="utf8"))
    for name, entry in bm["files"].items():
        assert digest(benchmark / name) == entry["sha256"], name
    weights = pl.read_parquet(sorted(benchmark.glob("csi500_month_end_weights_*.parquet")))
    assert weights.height == 60500 and weights.n_unique(["snapshot_date", "stock_code"]) == 60500
    checks = weights.group_by("snapshot_date").agg(pl.len().alias("n"), pl.col("weight_pct").sum().alias("sum"))
    assert checks.height == 121 and checks["n"].min() == 500 and checks["n"].max() == 500
    assert checks["sum"].min() > 99.98 and checks["sum"].max() < 100.02
    out.mkdir(exist_ok=False)
    staged = {}
    with zipfile.ZipFile(archive) as package:
        for name in TABLES:
            group = "ref" if "/" in name else "db"
            filename = Path(name).name
            target = out / "input" / group / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(name) as stream, target.open("xb") as destination:
                shutil.copyfileobj(stream, destination, 1024 * 1024)
            assert digest(target) == manifest["members"][name]["sha256"], name
            staged.setdefault(group, dict(package=archive.relative_to(ROOT).as_posix(),
                sha256=manifest["zip_sha256"], tables={}))["tables"][filename] = manifest["members"][name]
    staged.update(dataset_version="2026-12-05", benchmark=bm,
                  benchmark_policy="strictly earlier month-end; release timestamp unverified; month-end membership proxy")
    (out / "inputs.json").write_text(json.dumps(staged, indent=2, ensure_ascii=False), encoding="utf8")
    print("Verified 7 factor source tables and 121 benchmark snapshots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
