"""Score an ITA feature Parquet with the frozen model for its prediction year."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import polars as pl

from build_weekly import KEY, digest
from train import panel, transform


def main(artifact, year, inputs, output):
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf8"))
    model_name = f"{year}-lgbm.txt"
    state_name = f"{year}-lgbm-preprocess.json"
    for name in (model_name, state_name):
        assert digest(artifact / name) == manifest["artifacts"][name], name
    state = json.loads((artifact / state_name).read_text(encoding="utf8"))
    data, _ = panel(inputs)
    data = data.select(*KEY, "eligible", *state["features"])
    data = data.filter(pl.col("eligible") & pl.col("trade_date").str.starts_with(str(year)))
    assert data.height > 0 and data.n_unique(KEY) == data.height
    model = lgb.Booster(model_file=str(artifact / model_name))
    assert model.feature_name() == state["features"]
    data.select(KEY).with_columns(
        pl.Series("lgbm", model.predict(transform(data.to_pandas(), state)))
    ).write_parquet(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("year", type=int)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
