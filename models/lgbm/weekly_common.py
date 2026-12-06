"""Shared ITA weekly panel, preprocessing, metrics and rolling windows."""
import json

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import rankdata

from build_weekly import KEY, ROOT

PANEL_INPUTS = (
    "samples.parquet", "a158.parquet", "a101.parquet",
    "factors/market.parquet", "factors/financial.parquet",
)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def panel(run, weekly_samples=None):
    catalog = json.loads((ROOT / "docs/factors/sftp-low-frequency.json").read_text(encoding="utf8"))
    names = {frequency: {item["factor"]: item["feature"] for item in catalog["entries"]
                         if item["status"] == "enabled" and item["frequency"] == frequency}
             for frequency in ("day", "month")}
    assert tuple(map(len, names.values())) == (40, 66)
    data = pl.read_parquet(weekly_samples or run / "samples.parquet")
    for group in ("a158", "a101"):
        data = data.join(pl.read_parquet(run / f"{group}.parquet"), on=KEY, validate="1:1")
    day = pl.scan_parquet(run / "factors/market.parquet").select(*KEY, *names["day"]).rename(names["day"])
    data = data.lazy().join(day, on=KEY, how="left", validate="1:1").collect()
    monthly = (
        pl.scan_parquet(run / "factors/financial.parquet").select("stock_code", "month_end", *names["month"])
        .rename(names["month"]).sort("month_end").collect()
    )
    assert monthly.n_unique(["stock_code", "month_end"]) == monthly.height
    data = data.sort("trade_date").join_asof(monthly, by="stock_code", left_on="trade_date",
        right_on="month_end", allow_exact_matches=False, check_sortedness=False)
    assert data.filter(pl.col("month_end") >= pl.col("trade_date")).is_empty()
    features = [col for col in data.columns if col.startswith(("a158_", "a101_", "sftp__")) or col == "vrb_v1"]
    assert len(features) == 347
    return data.sort(KEY), features


def rank_ic(frame, cols, target="target"):
    records = {}
    for date, part in frame.groupby("trade_date", sort=True):
        x = part[cols].to_numpy(dtype=float)
        y = part[target].to_numpy(dtype=float)[:, None]
        valid = np.isfinite(x) & np.isfinite(y)
        xr = rankdata(np.where(valid, x, np.nan), axis=0, nan_policy="omit")
        yr = rankdata(np.where(valid, y, np.nan), axis=0, nan_policy="omit")
        midpoint = (valid.sum(axis=0) + 1) / 2
        xr -= midpoint
        yr -= midpoint
        denominator = np.sqrt(np.nansum(xr ** 2, axis=0) * np.nansum(yr ** 2, axis=0))
        records[date] = np.divide(np.nansum(xr * yr, axis=0), denominator,
                                  out=np.full(len(cols), np.nan), where=denominator > 0)
    return pd.DataFrame.from_dict(records, orient="index", columns=cols)


def fit_preprocess(frame, candidates, config, include_vrb):
    x = frame[candidates].replace([np.inf, -np.inf], np.nan)
    coverage = x.notna().mean()
    reasons, eligible, seen = {}, [], {}
    for name in candidates:
        if name == "vrb_v1":
            if not include_vrb:
                reasons[name] = "ablation"
            continue
        values = x[name].to_numpy()
        if coverage[name] < config["minimum_feature_coverage"]:
            reasons[name] = "coverage"
        elif x[name].nunique() < 2:
            reasons[name] = "constant"
        else:
            fingerprint = hash(np.nan_to_num(values, nan=np.inf).tobytes())
            if fingerprint in seen and x[name].equals(x[seen[fingerprint]]):
                reasons[name] = f"duplicate of {seen[fingerprint]}"
            else:
                seen[fingerprint] = name
                eligible.append(name)
    if include_vrb:
        assert x["vrb_v1"].nunique() > 1, "Required VRB has no usable variation"
    measured = eligible + (["vrb_v1"] if include_vrb else [])
    ic = rank_ic(frame, measured).mean().replace([np.inf, -np.inf], np.nan)
    ordered = sorted(eligible, key=lambda name: (-abs(ic.get(name, np.nan))
                      if pd.notna(ic.get(name, np.nan)) else np.inf, name))
    kept = [name for name in ordered if pd.notna(ic.get(name, np.nan))][:config["maximum_optional_features"]]
    if include_vrb:
        kept.append("vrb_v1")
    for name in eligible:
        if name not in kept:
            reasons[name] = "outside_rank_ic_limit" if pd.notna(ic.get(name, np.nan)) else "rank_ic_unavailable"
    direction = np.where(ic.reindex(kept).fillna(0).to_numpy() < 0, -1, 1)
    x = x[kept].astype(np.float64)
    medians = x.median()
    filled = x.fillna(medians)
    scales = filled.std(ddof=0).replace(0, 1)
    state = dict(features=kept, direction=direction.tolist(), median=medians.tolist(),
                 mean=filled.mean().tolist(), scale=scales.tolist())
    assert np.isfinite(state["median"]).all() and np.isfinite(state["mean"]).all()
    assert np.isfinite(state["scale"]).all()
    audit = {name: dict(coverage=float(coverage[name]), selected=name in kept,
                        reason=reasons.get(name), rank_ic=None if pd.isna(ic.get(name)) else float(ic[name]))
             for name in candidates}
    return state, audit


def transform(frame, state):
    x = np.asarray(frame[state["features"]], dtype=np.float64)
    x = np.where(np.isfinite(x), x, state["median"])
    return (x - state["mean"]) / state["scale"] * state["direction"]


def summarize(frame, cols):
    weekly = pd.DataFrame(index=sorted(frame["trade_date"].unique()))
    for col in cols:
        weekly[f"{col}_ic"] = rank_ic(frame, [col])[col]
        for date, sample in frame.groupby("trade_date"):
            valid = sample.dropna(subset=[col, "target"])
            if len(valid) < 5 or valid[col].nunique() < 2:
                continue
            buckets = np.floor(5 * (valid[col].rank() - 1) / len(valid)).astype(int) + 1
            for group, mean in valid["target"].groupby(buckets).mean().items():
                weekly.loc[date, f"{col}_q{group}"] = mean
    weekly.index.name = "trade_date"
    return weekly


def split(frame, year, shift, config):
    dates = frame["trade_date"]
    history = frame[(dates >= str(year - config["training_years"])) & (dates < str(year))]
    future = frame[dates.str.startswith(str(year))]
    cutoff = future["trade_date"].min()
    days = sorted(history["trade_date"].unique())
    boundary = len(days) - shift
    validate = days[boundary - config["validation_weeks"]:boundary]
    valid_end = days[boundary] if shift else cutoff
    usable = lambda data, end: data[data["target"].notna() & (data["exit"] < end)]
    fit = usable(history[history["trade_date"] < validate[0]], validate[0])
    val = usable(history[history["trade_date"].isin(validate)], valid_end)
    refit = usable(history, cutoff)
    assert fit["exit"].max() < val["trade_date"].min() and refit["exit"].max() < cutoff
    return fit, val, refit, future
