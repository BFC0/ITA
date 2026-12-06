"""Verify frozen results and summarize both validation-window runs."""
import argparse
import json
from pathlib import Path

import pandas as pd
import polars as pl

from build_weekly import KEY, ROOT, digest


def verified(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf8"))
    frozen = ROOT / "artifacts/models/lgbm" / manifest["version"]
    assert json.loads((frozen / "manifest.json").read_text(encoding="utf8")) == manifest
    for folder, records in ((run, manifest["outputs"]), (frozen, manifest["artifacts"])):
        for name, sha256 in records.items():
            assert digest(folder / name) == sha256, name
    predictions = pl.read_parquet(run / "predictions.parquet").sort(KEY)
    assert predictions.n_unique(KEY) == predictions.height
    assert list(predictions["trade_date"].str.slice(0, 4).unique().sort()) == ["2023", "2024", "2025"]
    assert predictions.filter(
        (pl.col("snapshot_date") >= pl.col("trade_date")) |
        (pl.col("month_end") >= pl.col("trade_date")) |
        (pl.col("trade_date") >= pl.col("entry")) | (pl.col("entry") >= pl.col("exit"))
    ).is_empty()
    weekly = pd.read_csv(run / "weekly_metrics.csv", dtype={"trade_date": str}).set_index("trade_date")
    return predictions, weekly, manifest


def main(base, shift, adjusted):
    bp, b, bm = verified(base)
    sp, s, _ = verified(shift)
    ap, a, _ = verified(adjusted)
    assert bp.select(*KEY, "target", "eligible").equals(sp.select(*KEY, "target", "eligible"))
    assert bp.select(*KEY, "target", "eligible").equals(ap.select(*KEY, "target", "eligible"))
    assert b.index.equals(s.index) and b.index.equals(a.index)
    common = b["lgbm_ic"].notna() & s["lgbm_ic"].notna() & a["lgbm_ic"].notna()
    b, s, a = b.loc[common], s.loc[common], a.loc[common]
    lines = [
        "# LightGBM 中证 500 周频预测",
        "",
        "基于已登记的月末成分近似进行研究。每个信号关联严格早于信号日的最近一期月末成分。"
        "月内调样与快照实际发布时刻仍待核验。指标衡量个股收益预测，组合交易与正式基准比较尚未执行。",
        "",
        "训练标签为 d+1 开盘到 d+6 开盘的 5 个交易日个股总收益。使用实报开盘价和持有期已核验的税前现金分红。"
        "入口或出口缺可用报价、除息缺现金记录或持有期存在待核验的送转配股记录时留空。"
        "预测明细附有相对于有效成分等权收益的超额收益。",
        "",
        "LightGBM 固定最大深度 7、31 叶、MSE 损失。基准最少叶样本数为 100。"
        "调整版使用相同验证窗，在 50、100、200 中按验证 MSE 选最少叶样本数。验证窗前移 13 周另行复测。",
        "",
        "VRB 捕捉成交额短期放大时的价格偏离，预期高位放量后的相对收益偏弱。"
        "采用日成交额中位数和后复权收盘价，窗口不足或退化时留空。报告同时保留树模型的 VRB 贡献和同样本消融结果。",
        "",
        "| 样本外年度 | 共同有效周 | LightGBM | 调整版 | 移除 VRB | Ridge | VRB 单因子 | 验证窗前移 13 周 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for year in ["2023", "2024", "2025", "全期"]:
        use = b.index.str.startswith(year) if year != "全期" else slice(None)
        bb, ss = b.loc[use], s.loc[use]
        ic = [bb["lgbm_ic"].mean(), a.loc[use, "lgbm_ic"].mean(),
              *[bb[f"{name}_ic"].mean() for name in ("without_vrb", "ridge", "vrb_v1")]]
        fields = " | ".join(f"{value:.4f}" for value in [*ic, ss["lgbm_ic"].mean()])
        lines.append(f"| {year} | {len(bb)} | {fields} |")
    lines += [
        "",
        "上表为有效周的等权平均 Rank IC。VRB 单因子只使用当周能同时取得因子和标签的行。",
        "",
        "| 年度 | 基准 MSE | 调整版 MSE | 前移验证窗 MSE | 基准 / 调整版最少叶样本数 |",
        "|---|---:|---:|---:|---:|",
    ]
    chosen = [{fold["year"]: fold["lgbm"]["chosen"]["min_child_samples"]
               for fold in json.loads((run / "folds.json").read_text(encoding="utf8"))}
              for run in (base, adjusted)]
    for year in ("2023", "2024", "2025", "全期"):
        use = b.index[b.index.str.startswith(year)] if year != "全期" else b.index
        mse = [table.filter(pl.col("trade_date").is_in(use.to_list())).select(
            ((pl.col("lgbm") - pl.col("target")) ** 2).mean()
        ).item() for table in (bp, ap, sp)]
        minimums = "逐年选参" if year == "全期" else f"{chosen[0][int(year)]} / {chosen[1][int(year)]}"
        lines.append(f"| {year} | {mse[0]:.6f} | {mse[1]:.6f} | {mse[2]:.6f} | {minimums} |")
    lines += [
        "",
        "| 年度 | VRB 有值 / 有效信号 | 平均绝对 VRB SHAP（基点） | LightGBM 最高减最低五分组（基点/周） |",
        "|---|---:|---:|---:|",
    ]
    for year in ("2023", "2024", "2025"):
        pp = bp.filter(pl.col("trade_date").str.starts_with(year) & pl.col("eligible"))
        bb = b.loc[b.index.str.startswith(year)]
        lines.append(f"| {year} | {pp['vrb_v1'].is_not_null().sum()}/{pp.height} | "
                     f"{pp['vrb_shap'].abs().mean() * 10000:.2f} | "
                     f"{(bb['lgbm_q5'] - bb['lgbm_q1']).mean() * 10000:.2f} |")
    lines += [
        "",
        f"全样本共 {bm['sample_counts']['weeks']} 周、{bm['sample_counts']['rows']:,} 条候选样本，"
        f"其中 {bm['sample_counts']['label_eligible']:,} 条满足信号及标签要求。",
        "",
        f"[模型说明](../../models/lgbm/README.md) · [基准运行](manifest.json) · "
        f"[调整版](../{adjusted.name}/manifest.json) · [验证窗前移运行](../{shift.name}/manifest.json) · "
        "[逐窗明细](folds.json) · "
        "[逐年覆盖](sample_coverage.csv) · [周度指标](weekly_metrics.csv)",
        "",
    ]
    (base / "README.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Verified {len(b)} common OOS weeks and both frozen manifests. {base / 'README.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("shift", type=Path)
    parser.add_argument("adjusted", type=Path)
    main(**vars(parser.parse_args()))
