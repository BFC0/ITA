"""WorldQuant Alpha101 appendix formulas on the local A-share daily panel."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.stats import rankdata

SOURCE = "worldquant_alpha101"
REFERENCE = "https://arxiv.org/pdf/1601.00991v3"
FORMULAS = Path(__file__).with_name("worldquant_alpha101_formulas.json")
FIELDS = ("open", "high", "low", "close", "volume", "vwap", "factor", "amount")
LOOKBACK = 300
PRICE_FIELDS = {"open", "high", "low", "close", "vwap"}
REVISION = "sse-20261110T135349554+0800"


def definitions():
    for number, formula in json.loads(FORMULAS.read_text(encoding="utf-8")).items():
        n = int(number)
        name = f"Alpha{n:03d}"
        fields = set(re.findall(r"\b(?:open|high|low|close|volume|vwap|returns|cap|adv\d+|indclass\.\w+)\b",
                                formula.lower()))
        blocked = sorted(x for x in fields if x.startswith("indclass.") or x == "cap")
        tags = []
        if fields & (PRICE_FIELDS | {"returns"}):
            tags.append("价格/收益")
        if fields & {"volume"} or any(x.startswith("adv") for x in fields):
            tags.append("成交量/成交额")
        if "vwap" in fields:
            tags.append("VWAP")
        if any(x.startswith("indclass.") for x in fields):
            tags.append("行业中性化")
        if "cap" in fields:
            tags.append("市值复合")
        if n in {42, 101}:
            tags.append("短期反转" if n == 42 else "日内动量")
        yield dict(id=f"{SOURCE}.{name}", source=SOURCE, family="WorldQuant Alpha101",
                   name=name, expression=formula, formula_sha256=hashlib.sha256(formula.encode()).hexdigest(),
                   alias_of=None, category="量价技术", tags=tags, direction=0, frequency="day",
                   timing="日线收盘后，检验最早下一交易日开盘", pit="unverified" if blocked else "price_only",
                   status="candidate", required_fields=sorted(fields), missing_inputs=blocked,
                   source_url=REFERENCE, paper_alpha_number=n, paper_execution_delay=0 if n in {42, 48, 53, 54} else 1,
                   rationale="论文附录复合信号。标签按输入和算子划分，方向由训练期确定。",
                   calculation_status="blocked_missing_input" if blocked else "supported")


def syntax(formula):
    # The appendix encloses each conditional in parentheses. Translate innermost first.
    expr = formula.lower().replace("^", "**").replace("||", " or ")
    while "?" in expr:
        q = expr.rfind("?")
        stack = []
        for i, char in enumerate(expr[:q]):
            if char == "(":
                stack.append(i)
            elif char == ")":
                stack.pop()
        start = stack[-1]
        depth = 0
        for end in range(q + 1, len(expr)):
            char = expr[end]
            if char == ":" and depth == 0:
                colon = end
            if char == ")" and depth == 0:
                break
            depth += (char == "(") - (char == ")")
        expr = f"{expr[:start]}choose({expr[start+1:q]}, {expr[q+1:colon]}, {expr[colon+1:end]}){expr[end+1:]}"
    return ast.parse(expr, mode="eval").body


def window_filter(fn, x, days, fill):
    return fn(x, days, axis=0, mode="constant", cval=fill, origin=(days-1)//2)


def count(x, days):
    return window_filter(uniform_filter1d, np.isfinite(x).astype(float), days, 0)


def mean(x, days):
    return window_filter(uniform_filter1d, np.nan_to_num(x), days, 0)


def shift(x, days):
    out = np.roll(x, days, axis=0)
    out[:days] = np.nan
    return out


def moments(x, y, days, correlation):
    if correlation and days == 2:
        a, b = np.sign(x-shift(x, 1)), np.sign(y-shift(y, 1))
        return np.where((a != 0) & (b != 0), a*b, np.nan)
    # Shift by the first valid level to reduce cancellation in rolling moments.
    cols = np.arange(x.shape[1])
    x = x - x[np.argmax(np.isfinite(x), axis=0), cols]
    y = y - y[np.argmax(np.isfinite(y), axis=0), cols]
    mx, my = mean(x, days), mean(y, days)
    cov = mean(x*y, days) - mx*my
    valid = (count(x, days) > 1-0.5/days) & (count(y, days) > 1-0.5/days)
    if not correlation:
        return np.where(valid, cov*days/(days-1), np.nan)
    vx, vy = mean(x*x, days)-mx*mx, mean(y*y, days)-my*my
    for a in (x, y):
        valid &= window_filter(maximum_filter1d, np.nan_to_num(a), days, 0) > window_filter(
            minimum_filter1d, np.nan_to_num(a), days, 0)
    return np.where(valid & (vx > 0) & (vy > 0), np.clip(cov/np.sqrt(vx*vy), -1, 1), np.nan)


def rolling(name, x, days):
    if name == "delay":
        return shift(x, days)
    if name == "delta":
        return x - shift(x, days)
    if name in {"sum", "ts_min", "ts_max", "stddev"}:
        if name == "sum":
            out = mean(x, days) * days
        elif name == "stddev":
            return np.sqrt(np.maximum(moments(x, x, days, False), 0))
        else:
            fn = minimum_filter1d if name == "ts_min" else maximum_filter1d
            out = window_filter(fn, np.nan_to_num(x), days, 0)
        return np.where(count(x, days) > 1-0.5/days, out, np.nan)
    result = np.full_like(x, np.nan)
    if days > len(x):
        return result
    for start in range(0, x.shape[1], 128):
        end = start + 128
        win = np.lib.stride_tricks.sliding_window_view(x[:, start:end], days, axis=0)
        if name == "ts_rank":
            last = win[..., -1:]
            rank = (win < last).sum(axis=-1) + ((win == last).sum(axis=-1)+1)/2
            out = (rank-1)/(days-1) if days > 1 else np.full_like(rank, .5)
        elif name == "decay_linear":
            weights = np.arange(1, days+1, dtype=float)
            out = np.einsum("ijk,k->ij", win, weights/weights.sum())
        elif name == "product":
            out = win.prod(axis=-1)
        else:
            fn = np.argmax if name == "ts_argmax" else np.argmin
            out = fn(win, axis=-1) + 1
        result[days-1:, start:end] = np.where(np.isfinite(win).all(axis=-1), out, np.nan)
    return result


BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
COMPARE = {ast.Lt: np.less, ast.Gt: np.greater, ast.Eq: np.equal}
ROLLING = {"sum", "stddev", "ts_min", "ts_max", "delay", "delta", "ts_rank", "ts_argmax",
           "ts_argmin", "product", "decay_linear"}


def evaluate(node, data, adv):
    if isinstance(node, ast.Name):
        name = node.id
        if name.startswith("adv"):
            if name not in adv:
                d = int(name[3:])
                adv[name] = rolling("sum", data["amount"], d) / d
            return adv[name]
        return data[name]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -evaluate(node.operand, data, adv)
    if isinstance(node, ast.BinOp):
        left, right = (evaluate(x, data, adv) for x in (node.left, node.right))
        value = BINARY[type(node.op)](left, right)
        return np.where(np.isfinite(left) & np.isfinite(right) & np.isfinite(value), value, np.nan)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = (evaluate(x, data, adv) for x in (node.left, node.comparators[0]))
        return np.where(np.isfinite(left) & np.isfinite(right), COMPARE[type(node.ops[0])](left, right), np.nan)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        left, right = (evaluate(x, data, adv) for x in node.values)
        return np.where(np.isfinite(left) & np.isfinite(right), (left != 0) | (right != 0), np.nan)
    if isinstance(node, ast.Call):
        name = node.func.id
        args = [evaluate(x, data, adv) for x in node.args]
        x = args[0]
        if name == "choose":
            return np.where(np.isfinite(x), np.where(x != 0, args[1], args[2]), np.nan)
        if name == "rank":
            n = np.isfinite(x).sum(axis=1, keepdims=True)
            rank = rankdata(x, axis=1, nan_policy="omit")
            return np.where((n == 1) & np.isfinite(x), .5, (rank-1)/(n-1))
        if name == "scale":
            return x / np.nansum(np.abs(x), axis=1, keepdims=True)
        if name in {"abs", "log", "sign"}:
            value = getattr(np, name)(x)
            return np.where(np.isfinite(value), value, np.nan)
        if name == "signedpower":
            return np.sign(x) * np.abs(x)**args[1]
        if name in {"correlation", "covariance"}:
            return moments(x, args[1], int(args[2]), name == "correlation")
        if name in {"min", "max"}:
            if np.isscalar(args[1]):
                return rolling("ts_"+name, x, int(args[1]))
            return (np.minimum if name == "min" else np.maximum)(x, args[1])
        if name in ROLLING:
            return rolling(name, x, int(args[1]))
    raise ValueError(f"Unsupported Alpha101 expression: {ast.dump(node)}")


def load_panel(provider, revision, evidence):
    from factor_library import a_share_index, digest

    verified = json.loads((revision/"verification.json").read_text(encoding="utf-8"))
    overlay = revision/"provider/features"
    patched = {p.name.upper() for p in overlay.iterdir() if p.is_dir()}
    if patched != set(verified["symbols"]) or verified["target_rows"] != verified["restored_rows"]:
        raise ValueError("Incomplete SSE provider overlay")
    calendar_path = provider/"calendars/day.parquet"
    instruments_path = provider/"instruments/all.parquet"
    dates = pd.DatetimeIndex(pd.read_parquet(calendar_path)["date"])
    instruments = pd.read_parquet(instruments_path).instrument
    symbols = np.sort(instruments[a_share_index(instruments)].unique())
    assert dates.is_monotonic_increasing and dates.is_unique and patched <= set(symbols)
    panel = {field: np.full((len(dates), len(symbols)), np.nan, dtype="float32", order="F")
             for field in FIELDS}
    with (evidence/"inputs.sha256").open("w", encoding="utf-8") as index:
        for path in (calendar_path, instruments_path, revision/"verification.json", revision/"manifest.json"):
            index.write(f"{digest(path)}  {path}\n")
        for j, symbol in enumerate(symbols):
            root = overlay if symbol in patched else provider/"features"
            for field in FIELDS:
                path = root/symbol.lower()/f"{field}.day.parquet"
                blob = path.read_bytes()
                index.write(f"{hashlib.sha256(blob).hexdigest()}  {path}\n")
                table = pq.ParquetFile(BytesIO(blob)).read(use_threads=False)
                pos = int(table.schema.metadata[b"start_index"])
                end = pos + len(table)
                if pos < 0 or end > len(dates):
                    raise ValueError(f"Outside market calendar: {path}")
                panel[field][pos:end, j] = table["value"].to_numpy()
            if (j+1) % 1000 == 0:
                print(f"Alpha101 inputs {j+1}/{len(symbols)}", flush=True)
    return dates, symbols, panel


def build(evidence):
    from factor_library import HORIZONS, PROVIDER, STORE, digest, write_json, write_parquet

    raw, monthly = (STORE/layer/SOURCE for layer in ("raw", "monthly"))
    marker = STORE/f"{SOURCE}_complete.json"
    if marker.exists() or raw.exists() or monthly.exists():
        raise FileExistsError("Alpha101 output already exists. Archive the affected source outputs before rebuilding.")
    staged = STORE/"staging"/evidence.name
    staged.mkdir(parents=True)
    dates, symbols, inputs = load_panel(PROVIDER, STORE/"revisions"/REVISION, evidence)
    traded = (np.isfinite(inputs["volume"]) & (inputs["volume"] > 0) &
              np.isfinite(inputs["factor"]) & (inputs["factor"] > 0) &
              np.isfinite(inputs["close"]) & (inputs["close"] > 0))
    anchor = inputs["factor"][np.argmax(traded, axis=0), np.arange(len(symbols))]
    anchor = np.where(traded.any(axis=0), anchor, np.nan)
    month_end = np.r_[dates[:-1].month != dates[1:].month, True]
    factors = {f["id"]: syntax(f["expression"]) for f in definitions() if not f["missing_inputs"]}
    def write_year(year):
        lo, hi = dates.year.searchsorted([year, year+1])
        start = max(0, lo - LOOKBACK)
        use = traded[start:hi].any(axis=0)
        valid = traded[start:hi, use]
        data = {k: np.where(valid & np.isfinite(v) & (v > 0), v, np.nan)
                for k in FIELDS if k != "factor" for v in [inputs[k][start:hi, use].astype(float)]}
        for field in PRICE_FIELDS:
            data[field] /= anchor[use]
        data["volume"] *= inputs["factor"][start:hi, use].astype(float) * 100
        data["amount"] *= 1000
        offset = lo - start
        valid_out = valid[offset:]
        row, col = np.where(valid_out)
        if not len(row):
            return None
        output = {"date": dates[lo:hi][row], "instrument": symbols[use][col]}
        for field in ("close", "open", "volume"):
            output[field] = data[field][offset:][valid_out].astype("float32")
        adv = {}
        coverage = []
        with np.errstate(all="ignore"):
            data["returns"] = data["close"]/shift(data["close"], 1)-1
            for fid, tree in factors.items():
                values = evaluate(tree, data, adv)[offset:][valid_out].astype("float32")
                output[fid] = np.where(np.isfinite(values), values, np.nan)
                usable = output[fid][np.isfinite(output[fid])]
                coverage.append({"year": int(year), "factor_id": fid, "eligible": len(values),
                                 "finite": len(usable), "zero": int((usable == 0).sum()),
                                 "minimum": float(usable.min()) if len(usable) else None,
                                 "maximum": float(usable.max()) if len(usable) else None})
        frame = pd.DataFrame(output)
        raw_path = staged/"raw"/f"{year}.parquet"
        write_parquet(raw_path, frame)
        m = month_end[lo:hi][row]
        sample = frame.loc[m].copy()
        base, stocks = lo + row[m], np.flatnonzero(use)[col[m]]
        for h in HORIZONS:
            entry, exit_ = base + 1, base + h + 1
            good = exit_ < len(dates)
            a, b = entry[good], exit_[good]
            names = stocks[good]
            r = np.full(len(sample), np.nan, dtype="float32")
            p, q = inputs["open"][a, names], inputs["open"][b, names]
            ok = traded[a, names] & traded[b, names] & np.isfinite(p) & np.isfinite(q) & (p > 0) & (q > 0)
            r[np.flatnonzero(good)[ok]] = q[ok]/p[ok]-1
            sample[f"ret_{h}"] = r
        monthly_path = staged/"monthly"/raw_path.name
        write_parquet(monthly_path, sample)
        shard = {"file": raw_path.name, "rows": len(frame), "monthly_rows": len(sample),
                 "start": str(frame.date.min().date()), "end": str(frame.date.max().date()),
                 "sha256": digest(raw_path), "monthly_sha256": digest(monthly_path)}
        print(f"Alpha101 {year}: {len(frame):,} stock-days", flush=True)
        return shard, coverage

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [r for r in pool.map(write_year, dates.year.unique()) if r is not None]
    shards = [shard for shard, _ in results]
    coverage = [row for _, records in results for row in records]
    write_parquet(evidence/"coverage.parquet", pd.DataFrame(coverage))
    assert len(shards) and sum(s["monthly_rows"] for s in shards) > 0
    raw.parent.mkdir(exist_ok=True)
    monthly.parent.mkdir(exist_ok=True)
    (staged/"raw").rename(raw)
    (staged/"monthly").rename(monthly)
    staged.rmdir()
    write_json(marker, {"evidence": str(evidence), "revision": REVISION, "symbols": len(symbols),
                        "formula_count": len(factors), "input_list_sha256": digest(evidence/"inputs.sha256"),
                        "code_sha256": {p.name: digest(p) for p in (Path(__file__), FORMULAS)},
                        "shards": shards})
