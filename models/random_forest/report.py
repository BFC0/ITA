"""Check frozen runs and compare both validation schedules on common OOS rows."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import polars as pl

from model import (ARTIFACTS, KEY, MODEL, ROOT, VARIANTS, digest, panel, predict, rank_ic,
                   read_json, save_json, verify_hash)


def checked_run(run):
    manifest = read_json(run / "manifest.json")
    archive = ARTIFACTS / manifest["version"]
    assert manifest == read_json(archive / "manifest.json")
    for folder, key in ((archive, "artifacts"), (run, "outputs")):
        for name, sha256 in manifest[key].items():
            verify_hash(folder / name, sha256)
    for fold in read_json(run / "folds.json"):
        ranges = fold["ranges"]
        assert ranges["fit"]["label_end"] < ranges["validation"]["start"]
        assert max(ranges["refit"]["label_end"], ranges["validation"]["label_end"]) < f'{fold["year"]}0101'
        assert all(name.startswith(("a101_", "a191_", "sftp__")) for name in fold[MODEL]["features"][:-1])
        assert fold[MODEL]["features"] == [*fold["without_vrb"]["features"], "vrb_v1"]
    return manifest, pl.read_parquet(run / "predictions.parquet").sort(KEY)


def replay(run_records):
    manifest, _ = run_records[0]
    base = (ROOT / manifest["input_manifest"]).parent
    data, _ = panel(base, ROOT / manifest["weekly_samples"])
    for manifest, predictions in run_records:
        archive = ARTIFACTS / manifest["version"]
        for year in manifest["config"]["oos_years"]:
            expected = predictions.filter(pl.col("eligible") & pl.col("trade_date").str.starts_with(str(year)))
            columns = manifest["folds"][str(year)]["features"]
            features = expected.select(KEY).join(data.select(*KEY, *columns), on=KEY, validate="1:1")
            with TemporaryDirectory(dir=ROOT / "outputs") as temporary:
                inputs = Path(temporary) / "features.parquet"
                scored = Path(temporary) / "scored.parquet"
                features.write_parquet(inputs)
                predict(archive, year, inputs, scored)
                result = pl.read_parquet(scored).sort(KEY)
            assert result.select(KEY).equals(expected.select(KEY))
            np.testing.assert_allclose(result[MODEL].to_numpy(), expected[MODEL].to_numpy(), atol=1e-12, rtol=0)


def main(run, shift):
    base_record, shift_record = checked_run(run), checked_run(shift)
    base_manifest, base = base_record
    shift_manifest, shifted = shift_record
    assert base_manifest["input_hashes"] == shift_manifest["input_hashes"]
    assert base_manifest["shift_weeks"] == 0
    assert shift_manifest["shift_weeks"] == base_manifest["config"]["validation_shift_weeks"]
    keys = [*KEY, "eligible", "target"]
    assert base.select(keys).equals(shifted.select(keys))
    raw = pl.read_parquet(ROOT / base_manifest["weekly_samples"]).filter(
        pl.col("trade_date").str.slice(0, 4).is_in(["2023", "2024", "2025"])
    ).select(keys).with_columns(pl.when(pl.col("eligible")).then(pl.col("target")).alias("target")).sort(KEY)
    assert base.select(keys).equals(raw)
    replay((base_record, shift_record))
    columns = [*VARIANTS, f"{MODEL}_shift", "without_vrb_shift"]
    common = base.join(shifted.select(*KEY, pl.col(MODEL).alias(columns[3]),
                                     pl.col("without_vrb").alias(columns[4])), on=KEY, validate="1:1")
    common = common.filter(pl.col("eligible") & pl.col("target").is_not_null()).to_pandas()
    assert np.isfinite(common[columns + ["target"]]).all().all()
    ic = rank_ic(common, columns)
    ic.to_csv(run / "common_rank_ic.csv", index_label="trade_date")
    lines, records = [], []
    for year in ["2023", "2024", "2025", "全期"]:
        rows = common if year == "全期" else common[common["trade_date"].str.startswith(year)]
        weekly = ic.loc[rows["trade_date"].unique()].mean()
        mse = (rows[columns].sub(rows["target"], axis=0) ** 2).mean()
        for name in columns:
            records.append(dict(year=year, model=name, rows=len(rows), weeks=rows["trade_date"].nunique(),
                                rank_ic=weekly[name], mse=mse[name]))
        lines.append(f"| {year} | {rows['trade_date'].nunique()} | {len(rows):,} | "
                     + " | ".join(f"{weekly[name]:.5f}" for name in columns) + " |")
    pd.DataFrame(records).to_csv(run / "common_metrics.csv", index=False)
    daily = pd.read_csv(run / "weekly_metrics.csv", dtype={"trade_date": str})
    vrb_lines = []
    for year in ["2023", "2024", "2025", "全期"]:
        sample = base.filter(pl.col("eligible"))
        intervals = daily
        if year != "全期":
            sample = sample.filter(pl.col("trade_date").str.starts_with(year))
            intervals = daily[daily["trade_date"].str.startswith(year)]
        coverage = sample["vrb_v1"].is_not_null().sum() / sample.height
        groups = intervals[[f"vrb_v1_q{i}" for i in range(1, 6)]].mean() * 10000
        spread = (intervals["vrb_v1_q5"] - intervals["vrb_v1_q1"]).mean() * 10000
        vrb_lines.append(f"| {year} | {coverage:.2%} | {intervals['vrb_v1_ic'].mean():.5f} | "
                         + " | ".join(f"{value:.2f}" for value in groups) + f" | {spread:.2f} |")
    base_folds = read_json(run / "folds.json")
    shift_folds = read_json(shift / "folds.json")
    windows = []
    for fold, moved in zip(base_folds, shift_folds, strict=True):
        validation, shifted_validation = fold["ranges"]["validation"], moved["ranges"]["validation"]
        depth, shifted_depth = fold[MODEL]["chosen"]["depth"], moved[MODEL]["chosen"]["depth"]
        importance = fold[MODEL]["impurity_importance"]["vrb_v1"]
        windows.append(f"| {fold['year']} | {validation['start']}–{validation['end']} | "
                       f"{shifted_validation['start']}–{shifted_validation['end']} | "
                       f"{depth} | {shifted_depth} | {importance:.2%} |")
    report = [
        "# 随机森林周频收益预测",
        "",
        "## 样本外结果",
        "",
        "| 年度 | 周数 | 共同样本 | 随机森林 | 去 VRB | Ridge | 前移随机森林 | 前移去 VRB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *lines, "",
        "表中为逐周 Rank IC 的等权均值。逐行 MSE 以收益率小数的平方计，见[共同样本指标](common_metrics.csv)。",
        "",
        "## 逐折选参与验证窗前移",
        "",
        "| 预测年度 | 基准验证信号 | 前移验证信号 | 基准深度 | 前移深度 | 基准 VRB 不纯度重要性 |",
        "| --- | --- | --- | ---: | ---: | ---: |", *windows, "",
        "按验证 MSE 独立选择树深。前移 13 周后重新选参，再使用各年度开始前已兑现的标签重训。"
        "VRB 重要性是树中不纯度下降占比，可与同样本去 VRB 的样本外结果交叉查看。",
        "",
        "## VRB v1 样本外分组",
        "",
        "| 年度 | 有效信号覆盖 | Rank IC | Q1 | Q2 | Q3 | Q4 | Q5 | 当周 Q5−Q1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *vrb_lines, "",
        "分组收益单位为基点。并列因子值留在同组，部分组周为空。Q5−Q1 在两组同时有效的周计算。",
        "",
        "## 口径与核验",
        "",
        "使用 2026-12-05 版合成数据集及已登记月末成分，复用按该版本生成的 347 项候选特征和周频标签。"
        "使用信号日前最近的月末成分代理历史股票池，月内调样和快照实际发布时间待核验。"
        "SFTP 财务月末快照按月末收盘可得的研究假设对齐，实际发布时间在时点明细中留空。"
        "不可用开盘端点、未核实公司行动等缺口保留，具有信号资格的证券周照常评分。",
        "",
        "已核验合成包及七张入用表、月末权重、衍生面板、两组模型产物和预测文件的 SHA-256。"
        "独立用行情交易日核对相邻周调仓开盘，检查标签均值、端点与训练边界。"
        "六个年度主模型通过冻结权重推理复算，误差容差为 1e-12。",
        "",
        "正式组合回测、费后绩效、滑点敏感性、容量和 FF3 归因待核验历史生效成分及权重、执行日有效限价、"
        "中证 500 全收益基准、FF3 和无风险利率后制作。参见[输入口径及缺口](../lgbm-weekly-excess-20261206/README.md)。",
        "",
        f"[模型说明](../../models/{MODEL}/README.md) · [基准清单](manifest.json) · "
        f"[前移清单](../{shift.name}/manifest.json) · [逐折审计](folds.json) · [样本覆盖](sample_coverage.csv) · "
        "[端点缺口](endpoint_gaps.csv) · [周度指标](weekly_metrics.csv) · [月频时点](monthly_factor_timing.parquet) · "
        "[核验记录](verification.json)",
        "",
    ]
    (run / "README.md").write_text("\n".join(report), encoding="utf8")
    (shift / "README.md").write_text(
        f"# 随机森林验证窗前移复测\n\n验证窗前移 13 周。见[共同样本报告](../{run.name}/README.md)"
        "、[运行清单](manifest.json)和[逐折审计](folds.json)。\n", encoding="utf8")
    save_json(run / "verification.json", dict(
        run_manifests={folder.name: digest(folder / "manifest.json") for folder in (run, shift)},
        report_files={name: digest(run / name) for name in ("README.md", "common_metrics.csv", "common_rank_ic.csv")},
        checks=dict(run_and_artifact_hashes="passed", temporal_boundaries="passed", shared_label_keys="passed",
                    frozen_primary_model_replays=6, common_oos_rows=len(common)),
        pending=["historical effective constituents and weights", "opening price limits",
                 "CSI 500 total return benchmark", "FF3", "risk-free rates"],
    ))
    print(f"Verified {len(common):,} matched OOS rows and six frozen model replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("shift", type=Path)
    args = parser.parse_args()
    main(args.run, args.shift)
