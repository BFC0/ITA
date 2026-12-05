import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


TABLES = {
    "market": {"db": ("eod_prices",), "ref": ("AShareDescription",)},
    "financial": {"db": ("fin_pit_monthly", "eod_prices", "market_cap", "income", "cashflow", "dividend"),
                  "ref": ("AShareDescription",)},
}


def start(group):
    parser = argparse.ArgumentParser(description=f"Compute ITA SFTP catalog factors ({group}) locally")
    parser.add_argument("prepared_run", type=Path, help="Verified local coverage run with inputs.json and input/")
    parser.add_argument("output", type=Path, help="Output directory on local storage")
    parser.add_argument("--values", action="store_true", help="Also save confidential factor values locally")
    args = parser.parse_args()
    manifest = json.loads((args.prepared_run / "inputs.json").read_text(encoding="utf-8-sig"))
    for source, names in TABLES[group].items():
        entries = {Path(name).name: row for name, row in manifest[source]["tables"].items()}
        with (Path(manifest[source]["package"]) if Path(manifest[source]["package"]).is_absolute()
              else args.prepared_run.parents[1] / manifest[source]["package"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest[source]["sha256"]:
                raise ValueError(f"Package verification failed: {source}")
        for name in names:
            filename = name + ".parquet"
            with (args.prepared_run / "input" / source / filename).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != entries[filename]["sha256"]:
                raise ValueError(f"Input verification failed: {source}/{filename}")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{group}_coverage.csv").exists() or (args.output / f"{group}.parquet").exists():
        raise FileExistsError("Choose a fresh output directory for this factor group")
    return args, args.output, args.prepared_run / "input/db", args.prepared_run / "input/ref"


def write_coverage(rows, output, group):
    path = output / f"{group}_coverage.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"{group}: {len({row['factor'] for row in rows})} factors, {len(rows)} yearly observations")
