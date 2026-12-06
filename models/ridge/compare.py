"""Compare the baseline and shifted validation runs on identical OOS rows."""
import argparse
from pathlib import Path

import pandas as pd

from train import ABLATION, KEY, MODELS, check_hash, digest, read_json
from weekly_common import rank_ic


def compare(base, shift, output):
    frames = []
    specs = [read_json(folder / "manifest.json") for folder in (base, shift)]
    if (specs[0]["shift_weeks"] != 0
            or specs[1]["baseline_manifest_sha256"] != digest(base / "manifest.json")
            or specs[1]["shift_weeks"] != specs[1]["protocol"]["validation_shift_weeks"]
            or any(specs[0][key] != specs[1][key] for key in ("inputs", "protocol", "models", "source"))):
        raise ValueError("Runs must share frozen inputs, code and configuration.")
    for folder, spec in zip((base, shift), specs):
        path = folder / "predictions.parquet"
        check_hash(path, spec["outputs"][path.name])
        frames.append(pd.read_parquet(path).set_index(KEY, verify_integrity=True).sort_index())
    original, shifted = frames
    pd.testing.assert_frame_equal(original[["eligible", "target"]], shifted[["eligible", "target"]])
    scores = [*MODELS, *(model + ABLATION for model in MODELS)]
    records = []
    years = original.index.get_level_values("trade_date").str[:4]
    for year in [*sorted(years.unique()), "all"]:
        mask = (years == year) if year != "all" else original["eligible"]
        for score in scores:
            paired = pd.DataFrame({"target": original["target"], "base": original[score],
                                   "shift": shifted[score]}).loc[mask].dropna().reset_index()
            ic = rank_ic(paired, ["base", "shift"]).dropna()
            mse = paired[["base", "shift"]].sub(paired["target"], axis=0).pow(2).mean()
            records.append(dict(year=year, model=score, rows=len(paired), common_ic_weeks=len(ic),
                                base_ic=ic["base"].mean(), shifted_ic=ic["shift"].mean(),
                                ic_delta=(ic["shift"] - ic["base"]).mean(),
                                base_mse=mse["base"], shifted_mse=mse["shift"]))
    pd.DataFrame(records).to_csv(output, index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "shift", "output"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
