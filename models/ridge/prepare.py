"""Build the existing ITA weekly panel and record the derived input hashes."""
import argparse
from pathlib import Path
import subprocess
import sys

from train import LABEL, PANEL_INPUTS, ROOT, digest, save_json
from build_weekly import main as build_weekly
from prepare_inputs import main as stage


def prepare(base, archive, checksum_manifest):
    base = base.resolve()
    stage(base, archive, checksum_manifest)
    for group in ("samples", "a158", "a101"):
        build_weekly(base, group)
    weekly = base / "weekly_samples.parquet"
    build_weekly(base, "samples", weekly)
    for family in ("market", "financial"):
        subprocess.run(
            [sys.executable, "-B", str(ROOT / f"scripts/sftp_low_frequency_{family}.py"),
             str(base), str(base / "factors"), "--values"],
            check=True, cwd=ROOT,
        )
    save_json(base / "weekly_manifest.json", dict(
        config={"label": LABEL},
        input_manifest_sha256=digest(base / "inputs.json"),
        panel_inputs={name: digest(base / name) for name in PANEL_INPUTS},
        weekly_samples={"path": weekly.name, "sha256": digest(weekly)},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "checksum_manifest"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
