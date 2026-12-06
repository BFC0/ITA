"""Verify and report fixed-sample tree size, target and validation-window comparisons."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from build_weekly import KEY, ROOT, digest, scan
from report import verified
from train import rank_ic


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_labels(base, run, sample):
    sessions = scan(base, "eod_prices").select("trade_date").unique().sort("trade_date").collect()
    dates = sessions["trade_date"].to_list()
    calendar = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"))
    signals = pd.Series(np.arange(len(dates)), index=calendar).groupby(calendar.to_period("W-SUN")).last()
    bounds = {dates[i]: (dates[i + 1], dates[j + 1], j - i)
              for i, j in zip(signals, signals.iloc[1:]) if j + 1 < len(dates)}
    weeks = sample.select("trade_date", "entry", "exit").unique().sort("trade_date")
    assert all((entry, exit_) == bounds[date][:2] for date, entry, exit_ in weeks.iter_rows())
    assert sample.n_unique(KEY) == sample.height == 500 * weeks.height
    assert sample["target"].equals(sample["excess_return"])
    assert sample.filter(pl.col("unresolved_action") & pl.col("target").is_not_null()).is_empty()
    assert sample.filter(
        (pl.col("entry_open").is_null() | pl.col("exit_open").is_null()) & pl.col("target").is_not_null()
    ).is_empty()
    check = sample.group_by("trade_date").agg(pl.col("target").mean().abs())
    assert check["target"].max() < 1e-12
    lengths = pd.Series({date: bounds[date][2] for date in weeks["trade_date"]}, name="sessions")
    lengths.to_csv(run / "holding_length.csv", index_label="trade_date")
    return lengths


def endpoint_gaps(base, run, sample):
    quotes = scan(base, "eod_prices").select(
        "stock_code", pl.col("trade_date").alias("date"), "trade_status", pl.lit(True).alias("source_row"))
    gaps = pl.concat([
        sample.filter(pl.col(f"{endpoint}_open").is_null()).select(
            "stock_code", pl.col(endpoint).alias("date"), pl.col("trade_date").str.slice(0, 4).alias("year"),
            pl.lit(endpoint).alias("endpoint"))
        for endpoint in ("entry", "exit")
    ]).lazy().join(quotes, on=["stock_code", "date"], how="left", validate="m:1").with_columns(
        pl.when(pl.col("source_row").is_null()).then(pl.lit("missing_source_row"))
        .when(pl.col("trade_status") == "停牌").then(pl.lit("suspension"))
        .otherwise(pl.lit("unusable_quote")).alias("reason")
    ).group_by("year", "endpoint", "reason").len().sort("year", "endpoint", "reason").collect()
    assert gaps["len"].sum() == sample["entry_open"].null_count() + sample["exit_open"].null_count()
    gaps.write_csv(run / "endpoint_gaps.csv")
    return {reason: count for reason, count in gaps.group_by("reason").agg(pl.col("len").sum()).iter_rows()}


def main(base, old_large, run, small, shift):
    versions = [base, old_large, small, run, shift]
    checked = [verified(folder) for folder in versions]
    sample_path = run / "samples.parquet"
    sample = pl.read_parquet(sample_path)
    lengths = verify_labels(base, run, sample)
    gaps = endpoint_gaps(base, run, sample)
    labels = sample.select(*KEY, "eligible", "target").filter(pl.col("eligible")).sort(KEY)
    names = ["旧标签 7/31", "旧标签 9/63", "新标签 7/31", "新标签 9/63", "新标签 9/63 前移"]
    models = [f"model_{i}" for i in range(len(names))]
    comparison = labels.drop("eligible")
    for i, ((prediction, _, manifest), model) in enumerate(zip(checked, models)):
        if i >= 2:
            assert digest(sample_path) == manifest["weekly_samples"]["sha256"]
            assert prediction.filter(pl.col("eligible")).select(*KEY, "eligible", "target").equals(
                labels.filter(pl.col("trade_date").str.slice(0, 4).is_in(["2023", "2024", "2025"]))
            )
        comparison = comparison.join(prediction.select(*KEY, pl.col("lgbm").alias(model)),
                                     on=KEY, how="inner", validate="1:1")
    adjusted, weekly, manifest = checked[3]
    adjusted.select(
        *KEY, pl.col("month_end").alias("factor_month_end"),
        pl.col("month_end").str.strptime(pl.Date, "%Y%m%d").cast(pl.Datetime)
        .dt.replace_time_zone("Asia/Shanghai").dt.offset_by("15h").alias("assumed_available_at"),
        pl.lit(None, dtype=pl.Datetime(time_zone="Asia/Shanghai")).alias("verified_published_at"),
    ).write_parquet(run / "monthly_factor_timing.parquet")
    base_folds = read_json(run / "folds.json")
    shift_folds = read_json(shift / "folds.json")
    controls = ["ridge", "without_vrb", "ridge_small", "without_vrb_small"]
    comparison = comparison.join(adjusted.select(*KEY, *controls[:2]), on=KEY, validate="1:1")
    comparison = comparison.join(
        checked[2][0].select(*KEY, pl.col("ridge").alias("ridge_small"),
                             pl.col("without_vrb").alias("without_vrb_small")),
        on=KEY, validate="1:1")
    common = comparison.drop_nulls(["target", *models, *controls]).sort(KEY).to_pandas()
    ic = rank_ic(common, models + controls)
    assert ic.notna().all().all()
    test_dates = adjusted.select("trade_date", "entry", "exit").unique().sort("trade_date")
    same_scores = np.array_equal(common["model_3"], common["model_4"])
    same_rounds = all(a["lgbm"]["chosen"]["rounds"] == b["lgbm"]["chosen"]["rounds"]
                      for a, b in zip(base_folds, shift_folds, strict=True))
    ic.to_csv(run / "common_rank_ic.csv", index_label="trade_date")
    periods = ["2023", "2024", "2025", "全期"]
    lines = [
        "# LightGBM 周频标签与模型规模交付报告",
        "",
        "## 结果",
        "",
        f"{ic.index.min()} 至 {ic.index.max()} 的共同样本外区间覆盖 {len(ic)} 周、{len(common):,} 条证券周。"
        f"同用新版标签时，7/31、9/63、9/63 前移版的 Rank IC 分别为 "
        f"{ic['model_2'].mean():.6f}、{ic['model_3'].mean():.6f}、{ic['model_4'].mean():.6f}。"
        f"扩大版相对小树的 MSE 差为 "
        f"{((common['model_3'] - common['target']) ** 2).mean() - ((common['model_2'] - common['target']) ** 2).mean():+.8f}。"
        f"Ridge 的全期 Rank IC 为 {ic['ridge'].mean():.6f}。"
        f"样本外标签的首个调仓开盘为 {test_dates['entry'].min()}，末个持有期到 {test_dates['exit'].max()} 开盘。",
        "",
        "正式组合绩效、交易敏感性、容量和 FF3 归因仍缺已核验的组合输入，状态逐项列在报告后半部分。",
        "",
        "## 训练口径",
        "",
        "每周最后一个市场交易日收盘后生成信号，标签取下一个交易日开盘至下一次周度调仓开盘的个股总收益，"
        "减去信号日股票池内同期有可用总收益的成分股等权均值。行情日期用于推导市场交易日历。"
        "总收益用实报未复权开盘价与持有期可核验税前现金分红计算。缺可用端点、缺现金记录的除息或未核验的送转配股留空。",
        "",
        "股票池为信号日前最近一期月末快照。月内成分调样和快照实际发布时间尚未核验。"
        "以下结果属于月末成分近似下的预测研究。SFTP 月频值按严格早于信号日的最近月末连接，"
        "财报按记录中的可见日期约束计算，月末快照的独立发布时间尚未核验。",
        "",
        f"2016–2025 年共 {len(lengths)} 个信号周，{sample.height:,} 条候选记录，"
        f"{sample['stock_code'].n_unique():,} 只证券。持有期交易日数 → 周数为 "
        + "、".join(f"{n} → {count}" for n, count in lengths.value_counts().sort_index().items()) + "。",
        "",
        "维持 MSE 损失、每叶最少 100 个样本和每折从 100、250 棵树中选择。以深度 7、31 叶为缩小规模对照，"
        "深度 9、63 叶沿用既有扩大设置，使两种标签的规模比较使用同一组参数。扩大版另将验证窗前移 13 周重新选参。",
        "",
        "## 共同样本外预测指标",
        "",
    ]
    metrics = []
    for title, is_ic in [("逐周 Rank IC 均值", True), ("逐行 MSE（收益率小数平方）", False)]:
        headers = [*names, "9/63 同因子 Ridge", "9/63 去 VRB", "7/31 同因子 Ridge", "7/31 去 VRB"]
        lines += [f"### {title}", "", "| 年度 | 周数 | 样本数 | " + " | ".join(headers) + " |",
                  "|---|" + "---:|" * (len(headers) + 2)]
        for period in periods:
            a, b = (common, ic) if period == "全期" else (
                common[common["trade_date"].str.startswith(period)], ic[ic.index.str.startswith(period)])
            values = b.mean() if is_ic else a[models + controls].sub(a["target"], axis=0).pow(2).mean()
            metrics.extend(dict(period=period, metric="rank_ic" if is_ic else "mse", model=name,
                                weeks=len(b), rows=len(a), value=value) for name, value in values.items())
            lines.append(f"| {period} | {len(b)} | {len(a):,} | " +
                         " | ".join(f"{value:.6f}" for value in values) + " |")
        lines.append("")
    pd.DataFrame(metrics).to_csv(run / "common_metrics.csv", index=False)
    lines += [
        "全部模型使用同一批有标签、有预测的证券周，统一对新版周频超额标签评分。旧模型使用当时冻结的原始分数。",
        "",
        "## 年度滚动、实际树规模与样本覆盖",
        "",
        "| 预测年度 | 训练（周） | 验证（周） | 重训（周） | 预测（周） | 7/31 实际树数·深度·叶数 | 9/63 实际树数·深度·叶数 | 前移版实际树数·深度·叶数 |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    fold_boundaries = []
    for fold in base_folds:
        year = fold["year"]
        ranges = fold["ranges"]
        actual = []
        for (_, _, m), folder in zip(checked[2:], versions[2:]):
            f = next(f for f in read_json(folder / "folds.json") if f["year"] == year)
            r = f["ranges"]
            assert r["fit"]["label_end"] < r["validation"]["start"]
            assert max(r["refit"]["label_end"], r["validation"]["label_end"]) < r["test"]["start"]
            if m["shift_weeks"]:
                prior = sorted({date for date in lengths.index if str(year - 7) <= date < str(year)})
                assert r["validation"]["label_end"] < prior[-m["shift_weeks"]]
            frozen = ROOT / "artifacts/models/lgbm" / m["version"] / f"{year}-lgbm.txt"
            model = lgb.Booster(model_file=str(frozen)).dump_model()["tree_info"]
            depth = lambda node: 1 + max(depth(node["left_child"]), depth(node["right_child"])) if "split_index" in node else 0
            actual.append(f"{len(model)} · {max(depth(t['tree_structure']) for t in model)} · "
                          f"{max(t['num_leaves'] for t in model)}")
            fold_boundaries.extend(dict(run=folder.name, prediction_year=year, partition=name, **window)
                                   for name, window in r.items())
        boundaries = [f"{x['start']}–{x['end']}（{x['weeks']}）" for x in ranges.values()]
        lines.append(f"| {year} | " + " | ".join(boundaries + actual) + " |")
    if same_rounds and same_scores:
        lines += ["", "前移验证窗后三折仍各选中相同轮数。按同一完整训练窗重训后，共同样本的主模型预测逐条相同。"]
    pd.DataFrame(fold_boundaries).to_csv(run / "fold_boundaries.csv", index=False)
    lines += ["", "三个新版运行的起止信号、标签末日、有效周与行数列在窗口明细。"
              "样本外边界采用每年第一笔实际预测信号。2023、2024 年重训的末个标签分别在 "
              "2023-01-03、2024-01-02 开盘实现，早于各年首个预测信号。"
              "SFTP 月频时点表保留特征所属月末及研究采用的月末收盘时点（北京时间 15:00），"
              "实际发布时间字段留空。"]
    lines += ["", "| 年度 | 周数 | 证券数 | 候选 | 有效信号 | 有效标签 | 缺开盘端点 | 未决公司行动 | 最少有效成分收益 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in pl.read_csv(run / "sample_coverage.csv").iter_rows():
        lines.append("| " + " | ".join(str(x) if i == 0 else f"{x:,}" for i, x in enumerate(row)) + " |")
    lines += ["", f"按端点分别计数，停牌 {gaps.get('suspension', 0):,} 次，"
              f"缺源行 {gaps.get('missing_source_row', 0):,} 次，其余不可用报价 {gaps.get('unusable_quote', 0):,} 次。"
              "同一证券周的入场和离场可同时缺失。",
              "", "每折候选池为 347 项，含必选 VRB v1；可选因子以训练窗覆盖率 60% 为门槛，"
              "按平均 Rank IC 绝对值最多保留 80 项。逐折筛选原因、方向、填补标准化、选参与特征贡献可查逐窗和冻结产物。",
              "", "## VRB v1",
              "", "量能放大时，价格处于布林区间高位对应较弱的后续相对收益。因子在信号日收盘后计算，"
              "用 5 日与 60 日成交额中位数比和 20 日收盘价布林位置构造，历史不足、退化或信号日行情不可用时留空。",
              "", "| 年度 | 覆盖数 / 有效信号 | 平均 Rank IC（有效周） | Q1 | Q2 | Q3 | Q4 | Q5 | Q5−Q1 | 平均绝对 SHAP |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for period in periods:
        p = adjusted.filter(pl.col("eligible"))
        w = weekly
        if period != "全期":
            p, w = p.filter(pl.col("trade_date").str.starts_with(period)), w.loc[w.index.str.startswith(period)]
        vrb = w["vrb_v1_ic"].dropna()
        buckets = [w[f"vrb_v1_q{i}"].dropna() for i in range(1, 6)]
        spread = (w["vrb_v1_q5"] - w["vrb_v1_q1"]).dropna()
        returns = [f"{group.mean() * 10000:.2f}（{len(group)}）" for group in [*buckets, spread]]
        lines.append(f"| {period} | {p['vrb_v1'].is_not_null().sum():,}/{p.height:,} | {vrb.mean():.5f}（{len(vrb)}） | "
                     + " | ".join([*returns, f"{p['vrb_shap'].abs().mean() * 10000:.2f}"]) + " |")
    lines += ["", "分组收益和 SHAP 单位为基点，括号内为有效周数。分组收益为组内当周平均超额的跨周均值，"
              "并列因子值保留在同组，部分中间组可为空。Q5−Q1 按当周两组同时有效计算。"
              "逐周 VRB Rank IC 和分组收益见周度指标。", ""]
    lines += (Path(__file__).with_name("weekly_delivery_status.md")).read_text(encoding="utf8").splitlines()
    lines += [
        "", "## 复算与核验", "",
        "合成包与入用的七张表在标签生成前按原登记清单复核 SHA-256。训练前核对因子面板与历史样本哈希。"
        "报告复核五个运行的预测、输出和冻结产物哈希，独立从行情日期重算相邻两次调仓开盘，"
        "检查去均值标签、端点缺失和各折边界。训练时核对冻结树重读预测与内存预测一致。",
        "",
        f"[模型说明](../../models/lgbm/README.md) · [输入清单](../{base.name}/inputs.json) · "
        f"[主运行清单](manifest.json) · [小树运行](../{small.name}/manifest.json) · [验证窗前移](../{shift.name}/manifest.json) · "
        f"[冻结版本](../../artifacts/models/lgbm/{manifest['version']}/manifest.json)",
        "",
        "[逐窗记录](folds.json) · [周度指标](weekly_metrics.csv) · [共同样本 Rank IC](common_rank_ic.csv) · "
        "[共同样本指标](common_metrics.csv) · [年度覆盖](sample_coverage.csv) · "
        "[端点缺口](endpoint_gaps.csv) · [逐周持有期](holding_length.csv) · [窗口明细](fold_boundaries.csv) · "
        "[SFTP 月频时点](monthly_factor_timing.parquet)",
        "",
    ]
    (run / "README.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("base", "old_large", "run", "small", "shift"):
        parser.add_argument(arg, type=Path)
    main(**vars(parser.parse_args()))
