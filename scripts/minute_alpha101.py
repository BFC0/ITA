"""ITA minute Alpha101 candidates. Run: python -B scripts/minute_alpha101.py YYYYMMDD OUTPUT_DIR"""
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / "factor-library"))
import worldquant_alpha101 as wq

DATA = PROJECT / "outputs/final-factor-data-20261116"


def bars(node):
    """Number of consecutive bars needed to support all expression branches."""
    if isinstance(node, ast.Name):
        if node.id.startswith("adv"):
            return int(node.id[3:])
        return 2 if node.id == "returns" else 1
    if isinstance(node, ast.Call):
        op = node.func.id
        depth = max(map(bars, node.args))
        if op in {"delay", "delta"}:
            return depth + int(node.args[-1].value)
        if (op in wq.ROLLING or op in {"correlation", "covariance"} or
                (op in {"min", "max"} and isinstance(node.args[-1], ast.Constant))):
            return depth + int(node.args[-1].value) - 1
        return depth
    return max((bars(child) for child in ast.iter_child_nodes(node)), default=1)


def catalog():
    rows = []
    for f in wq.definitions():
        depth = bars(wq.syntax(f["expression"]))
        reasons = list(f["missing_inputs"])
        if depth > 61:
            reasons.append("requires_more_than_61_bars")
        rows.append(dict(id="ITA.minute." + f["name"], expression=f["expression"],
                         inputs=f["required_fields"], bars=depth, blocked=reasons))
    return rows


def run(date, dest):
    hashes = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["output_sha256"]
    used = {}
    def read(name, columns):
        with (DATA / name).open("rb") as stream:
            used[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if used[name] != hashes[name]:
            raise ValueError(f"Hash mismatch: {name}")
        return pd.read_parquet(DATA / name, columns=columns, filters=[("date", "=", date)])

    eligibility = read("minute_eligibility.parquet", ["code", "research_eligible"])
    codes = eligibility.loc[eligibility.research_eligible, "code"].sort_values()
    fields = ["open", "high", "low", "close", "vol", "amount", "vwap"]
    frame = read(f"minutes/{date[:4]}.parquet", ["code", "lag", "applicable", *fields])
    if codes.empty or frame.empty:
        raise ValueError(f"No eligible sample for {date}")
    data = {}
    for field in fields:
        matrix = frame.pivot(index="lag", columns="code", values=field)
        matrix = matrix.reindex(index=range(60, -1, -1), columns=codes)
        data["volume" if field == "vol" else field] = matrix.to_numpy(dtype=float)
    rows = catalog()
    selected = [r for r in rows if not r["blocked"]]
    adv = {}
    output = pd.DataFrame({"date": date, "code": codes.to_numpy()})
    with np.errstate(all="ignore"):
        data["returns"] = data["close"] / wq.shift(data["close"], 1) - 1
        for row in selected:
            end = wq.evaluate(wq.syntax(row["expression"]), data, adv)[-1]
            output[row["id"]] = np.where(np.isfinite(end), end, np.nan)
    dest.mkdir(parents=True, exist_ok=False)
    for name, obj in [("catalog101", rows), ("selected", selected), ("input_sha256", used)]:
        (dest / (name + ".json")).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    output.to_parquet(dest / (date + ".parquet"), index=False)
    print(len(rows), len(selected), len(output), output.iloc[:, 2:].count().min())


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
