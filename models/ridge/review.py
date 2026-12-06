"""Recompute disclosure-safe annual tables from the verified local ITA runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train import ABLATION, KEY, MODELS, VRB, check_hash, digest

SCORES = [*MODELS, *(name + ABLATION for name in MODELS), "ols", VRB]


def read_run(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["outputs"].items():
        check_hash(folder / name, expected)
    pred = pd.read_parquet(folder / "predictions.parquet", columns=[*KEY, "eligible", "target", *SCORES])
    if pred.duplicated(KEY).any():
        raise ValueError("Duplicate security-week key.")
    pred = pred.sort_values(KEY).reset_index(drop=True)
    folds = json.loads((folder / "folds.json").read_text())
    return manifest, pred, folds


def weekly_metrics(pred):
    records = []
    for date, rows in pred.loc[pred.eligible].groupby("trade_date"):
        for score in SCORES:
            pairs = rows[[score, "target"]].dropna()
            values = pairs[score]
            labels = pairs["target"]
            if values.nunique() < 2 or labels.nunique() < 2:
                ic = np.nan
            else:
                ic = values.rank().corr(labels.rank())
            groups = np.floor(5 * (values.rank() - 1) / len(values)) + 1 if len(values) >= 5 else None
            spread = np.nan
            if groups is not None and values.nunique() >= 2:
                grouped = labels.groupby(groups).agg(["mean", "size"])
                if {1, 5}.issubset(grouped.index) and grouped.loc[[1, 5], "size"].min() >= 5:
                    spread = grouped.loc[5, "mean"] - grouped.loc[1, "mean"]
            loss = ((values - labels) ** 2).sum() if score != VRB else np.nan
            records.append((date, score, len(pairs), ic, spread, loss))
    return pd.DataFrame(records, columns=["date", "model", "rows", "ic", "spread", "sum_squared_error"])


def aggregate(weekly, run):
    for year in ("2023", "2024", "2025", "all"):
        period = weekly if year == "all" else weekly.loc[weekly.date.str.startswith(year)]
        for score, group in period.groupby("model", sort=False):
            rows = group.rows.sum()
            mean, sd = group.ic.mean(), group.ic.std()
            yield dict(run=run, year=year, model=score, labeled_rows=rows, ic_weeks=group.ic.count(),
                       rank_ic=mean, ic_sd=sd, icir=mean / sd if sd > 0 else None,
                       mse=group.sum_squared_error.sum(min_count=1) / rows if rows else None,
                       spread_weeks=group.spread.count(), q5_minus_q1=group.spread.mean())


def fold_tables(folds, run):
    windows, selections = [], []
    for fold in folds:
        year = fold["year"]
        boundaries = fold["partitions"]
        if not (boundaries["fit"]["last_label_end"] < boundaries["validation"]["first"]
                and max(boundaries[p]["last_label_end"] for p in ("validation", "refit"))
                < boundaries["test"]["first"]):
            raise ValueError(f"Labels cross a training boundary for {run} {year}.")
        for phase, entry in boundaries.items():
            windows.append(dict(run=run, year=year, phase=phase, **entry))
        for model, variants in fold["models"].items():
            for variant, record in variants.items():
                chosen = record["chosen"]
                if chosen != min(record["trials"], key=lambda item: item["mse"]):
                    raise ValueError(f"Selected parameter is inconsistent for {run} {year} {model}.")
                uses_vrb = variant == "core"
                if (VRB in record["features"]) != uses_vrb:
                    raise ValueError(f"VRB configuration mismatch for {run} {year} {model}.")
                selections.append(dict(run=run, year=year, model=model, variant=variant,
                    grid_size=len(record["trials"]), selected_features=len(record["features"]),
                    nonzero_coefficients=sum(value != 0 for value in record["coefficients"].values()),
                    ridge_strength=chosen["strength"].get("alpha_per_training_row"),
                    alpha_fraction=chosen["strength"].get("alpha_fraction"),
                    l1_ratio=record["refit_params"].get("l1_ratio"),
                    validation_alpha=chosen["params"]["alpha"], refit_alpha=record["refit_params"]["alpha"],
                    validation_mse=chosen["mse"], vrb_test_coverage=fold["vrb_test_coverage"],
                    mean_abs_vrb_contribution=record.get("vrb_mean_abs_contribution")))
    return windows, selections


def paired_tables(base, shift):
    original = base.pivot(index="date", columns="model", values="ic")
    shifted = shift.pivot(index="date", columns="model", values="ic")
    comparisons = []
    for name in MODELS:
        comparisons.extend([
            (name, "vs_ols", original[name] - original.ols),
            (name, "vrb_ablation", original[name] - original[name + ABLATION]),
            (name, "validation_shift", shifted[name] - original[name]),
        ])
    generator = np.random.default_rng(20261207)
    for model, comparison, diff in comparisons:
        diff = diff.dropna().to_numpy()
        n = len(diff)
        starts = generator.integers(n, size=(10000, (n + 3) // 4))
        samples = diff[((starts[..., None] + np.arange(4)) % n).reshape(10000, -1)[:, :n]]
        lo, hi = np.percentile(samples.mean(axis=1), [2.5, 97.5])
        yield dict(model=model, comparison=comparison, weeks=n, delta_rank_ic=diff.mean(),
                   ci95_lo=lo, ci95_hi=hi)


def main(base, shift, output):
    _, base_pred, base_folds = read_run(base)
    shifted, shift_pred, shift_folds = read_run(shift)
    if shifted["baseline_manifest_sha256"] != digest(base / "manifest.json"):
        raise ValueError("Shift run does not reference this baseline.")
    pd.testing.assert_frame_equal(base_pred[[*KEY, "eligible", "target"]], shift_pred[[*KEY, "eligible", "target"]])
    output.mkdir(parents=True, exist_ok=True)
    annual, windows, selection, weekly = [], [], [], []
    for name, path, pred, folds in (("base", base, base_pred, base_folds), ("shift", shift, shift_pred, shift_folds)):
        metrics = weekly_metrics(pred)
        weekly.append(metrics)
        records = pd.DataFrame(aggregate(metrics, name))
        expected = pd.read_csv(path / "annual_metrics.csv", dtype={"year": str})
        keys = ["year", "model"]
        expected = expected.set_index(keys).reindex(pd.MultiIndex.from_frame(records[keys]))
        for metric in ("rank_ic", "mse", "labeled_rows", "ic_weeks"):
            np.testing.assert_allclose(records[metric], expected[metric], rtol=0, atol=1e-12, equal_nan=True)
        annual.append(records)
        window_rows, selection_rows = fold_tables(folds, name)
        windows.extend(window_rows)
        selection.extend(selection_rows)
    tables = {
        "sample_coverage": pd.read_csv(base / "sample_coverage.csv"),
        "fold_windows": pd.DataFrame(windows),
        "selected_parameters": pd.DataFrame(selection),
        "oos_metrics": pd.concat(annual, ignore_index=True),
        "paired_rank_ic": pd.DataFrame(paired_tables(*weekly)),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "shift", "output"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
