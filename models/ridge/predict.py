"""Apply frozen linear weights using the corresponding annual preprocessing."""
import argparse
from pathlib import Path

import polars as pl

from train import ABLATION, KEY, check_hash, frozen_predict, panel, read_json


def predict(artifact, year, inputs, output, without_vrb):
    manifest = read_json(artifact / "manifest.json")
    variant = "without_vrb" if without_vrb else "core"
    entry = manifest["folds"][str(year)]["variants"][variant]
    for name in ("preprocess", "weights"):
        file = entry[name]
        check_hash(artifact / file, manifest["artifacts"][file])
    state = read_json(artifact / entry["preprocess"])
    weights = read_json(artifact / entry["weights"])
    data, _ = panel(inputs)
    selected = data.filter(pl.col("eligible") & pl.col("trade_date").str.starts_with(str(year)))
    if selected.is_empty() or selected.n_unique(KEY) != selected.height:
        raise ValueError(f"No unique eligible inference rows for {year}.")
    model_id = manifest["model_id"] + (ABLATION if without_vrb else "")
    result = selected.select(KEY).with_columns(
        pl.Series(model_id, frozen_predict(selected.select(state["features"]).to_pandas(), state, weights))
    )
    with output.open("xb") as stream:
        result.write_parquet(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("year", type=int)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--without-vrb", action="store_true")
    predict(**vars(parser.parse_args()))
