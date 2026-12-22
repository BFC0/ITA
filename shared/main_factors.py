"""Default 6/1/1 main windows only. Run this file to rebuild the local snapshot."""
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/main611"
YEARS = (2023, 2024, 2025)
BAN = {"sftp__" + x for x in (
    "TargetReturn EP_FY0 EP_FY1 EP_Fwd12M EPS_FY0_CV EPS_FY0_R1M "
    "EPS_FY0_R3M ROE_FY0_R1M ROE_FY0_R3M").split()}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _load():
    path = OUT / "selected.csv"
    manifest = json.loads((OUT / "manifest.json").read_text())
    if sha(path) != manifest["files"][path.name] or sha(Path(__file__)) != manifest["builder"]:
        raise ValueError("Rebuild with python -B shared/main_factors.py")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {y: tuple(r["factor"] for r in rows if r[str(y)] == "1") for y in YEARS}


def selected_factors(test_year):
    """Sorted, immutable feature order. Unknown years raise KeyError."""
    return _load()[test_year]


def is_selected(factor, test_year):
    return factor in selected_factors(test_year)


def build():
    import subprocess
    import sys
    import numpy as np
    import pandas as pd

    OUT.mkdir(exist_ok=True)
    old = OUT.parent / "leaf611"
    lib = OUT.parent / "factor-library-20261212"
    subprocess.run([sys.executable, "-B", str(old / "verify.py")], cwd=OUT, check=True)
    source = json.loads((old / "manifest.json").read_text())
    hashes = source["files"]
    files = {}
    for p in [OUT / "inputs.json", old / "filters.csv",
              *(old / f"ic{i}.csv" for i in range(4)),
              *(old / f"coverage{y}.csv" for y in YEARS)]:
        files[p.name] = sha(p)
        if files[p.name] != hashes[p.name]:
            raise ValueError(p)
    labels = OUT.parent / "lgbm-weekly-opt-20261213/labels.parquet"
    if sha(labels) != source["labels"]:
        raise ValueError(labels)

    # Match the original weekly IC parser and sample standard deviation.
    ic = pd.concat([pd.read_csv(old / f"ic{i}.csv", index_col=[0, 1])
                    for i in range(4)], axis=1, verify_integrity=True)
    if ic.shape != (405, 435) or not ic.index.get_level_values(0).is_unique:
        raise ValueError("Unexpected IC panel")
    missing = set(pd.read_csv(lib / "missing.csv").factor)
    aliases = pd.read_csv(lib / "aliases.csv").set_index("alias").canonical.to_dict()
    names = sorted(set(ic.columns) | missing)
    ic = ic.drop(columns=sorted(BAN))
    if len(names) != 438 or len(missing) != 3 or missing.intersection(ic.columns):
        raise ValueError("Candidate registry changed")
    flags = pd.DataFrame(index=pd.Index(names, name="factor"))
    keep = set(ic.columns)
    history = pd.read_csv(old / "filters.csv", index_col=0)
    details = []
    counts = {}
    date, ex = ic.index.get_level_values(0), ic.index.get_level_values(1)
    for y in YEARS:
        u = ic[(date >= (y-7)*10000+101) & (ex < (y-1)*10000)]
        t = u.mean() * np.sqrt(u.count()) / u.std()
        passed = set(t.index[np.isfinite(t) & (t.abs() > 2)])
        keep &= passed
        chosen = keep.difference(aliases)
        for alias, canonical in aliases.items():
            if not u[alias].equals(u[canonical]):
                raise ValueError(alias)
        prior = history[history.year == y]
        cover = pd.read_csv(old / f"coverage{y}.csv").set_index("factor").train
        if (chosen != set(prior.index[prior.selected]) - BAN or
                not np.allclose(t, prior.loc[t.index, "t"], equal_nan=True) or
                not (cover.loc[sorted(chosen)] > 0).all()):
            raise ValueError(f"Selection audit failed for {y}")
        flags[str(y)] = flags.index.isin(chosen).astype(int)
        part = pd.DataFrame(index=flags.index)
        part["test_year"] = y
        part["weeks"] = u.count()
        part["t"] = t
        part["passed"] = part.index.isin(passed)
        part["cumulative"] = part.index.isin(keep)
        part["selected"] = flags[str(y)]
        part["selected_train_coverage"] = cover.where(cover.index.isin(chosen))
        part["reason"] = [
            "banned" if n in BAN else "missing_file" if n in missing else
            "invalid_t" if not np.isfinite(t[n]) else "threshold" if n not in passed else
            "prior_window" if n not in keep else "alias_of_" + aliases[n] if n in aliases
            else "selected" for n in names]
        details.append(part)
        counts[y] = dict(weeks=len(u), passed=len(passed), cumulative=len(keep),
                         selected=len(chosen), mean_coverage=cover.loc[sorted(chosen)].mean())
    flags.to_csv(OUT / "selected.csv")
    pd.concat(details).to_csv(OUT / "details.csv")
    files.update({k: sha(OUT / k) for k in ("selected.csv", "details.csv")})
    meta = dict(version="ITA 2026-12-05", shift=0, vrb=False, labels=source["labels"],
                builder=sha(Path(__file__)), files=files, folds=counts)
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2))
    _load.cache_clear()
    print(counts)


if __name__ == "__main__":
    build()
