# 组员一分钟补源第 016 批：001914.SZ

本批处理 883 个“日线有成交但缺分钟”证券日，冻结外源为项目旧修订已使用的 Hugging Face 固定提交文件。

- `15:00` 候选修订：825 个证券日，其中零量候选 2 个。
- 全日确认：0 个；13:56–14:56 研究窗确认：0 个。
- 两次熔断日下午排除，其余未通过收盘、全日量、paused、四价或 VWAP 检查的键均保留待补原因。

## 使用边界

`candidate-repairs-1500.parquet` 只是候选补丁，不是完整清洗分钟，也尚未进入正式研究视图。外源 `09:31` 是主源 `09:30` 与 `09:31` 的聚合桶，另存 `opening-aggregate.parquet`，禁止拆分。14:56 前覆盖在补丁前后均为 0，未发生资格提升。

`overlap-by-clock.csv` 记录 2020–2022 年逐时钟对账，`results.csv` 记录全部 883 个键，`daily-reconciliation.parquet` 保存逐日证据，`window-coverage.csv` 保存研究窗覆盖。共享进度尚未更新，需另一组员独立复核，并另找逐分钟一致的外源或交易所逐笔完成其余时段。

复跑：在 `E:/ITA-team1` 工作根运行 `.venv/Scripts/python.exe tools/process_team1_minute_016.py`。
