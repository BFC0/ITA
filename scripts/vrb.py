"""Generate the submitted daily VRB v1 factor from the registered final dataset."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/final-factor-data-20261116"


def generate(run_name):
    if not run_name or Path(run_name).name != run_name or run_name == "..":
        raise ValueError("Expected a new run directory name")
    source = DATA / "daily_inputs.parquet"
    expected = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected["output_sha256"][source.name]:
        raise ValueError("daily_inputs.parquet SHA-256 mismatch")
    df = pd.read_parquet(source, columns=[
        "code", "date", "Dnvaltrd", "Clsprc", "research_eligible"
    ]).sort_values(["code", "date"])
    groups = df.groupby("code", sort=False)
    v5 = groups.Dnvaltrd.transform(lambda s: s.rolling(5).median())
    v60 = groups.Dnvaltrd.transform(lambda s: s.rolling(60).median())
    mean = groups.Clsprc.transform(lambda s: s.rolling(20).mean())
    std = groups.Clsprc.transform(lambda s: s.rolling(20).std(ddof=0))
    impact = np.log(v5.where(v5 > 0) / v60.where(v60 > 0))
    position = ((df.Clsprc - mean) / (2 * std.where(std > 0))).clip(-2, 2)
    df["vrb"] = (-impact.clip(lower=0) * position).where(
        np.isfinite(impact) & df.research_eligible.fillna(False))
    out = ROOT / "outputs" / run_name
    out.mkdir(exist_ok=False)
    df[["code", "date", "vrb"]].to_parquet(out / "factors.parquet", index=False)
    metadata = dict(factor="VRB v1", dataset=DATA.name, input_sha256={source.name: digest},
                    rows=len(df), valid=int(df.vrb.count()), securities=df.code.nunique())
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    generate(sys.argv[1])
