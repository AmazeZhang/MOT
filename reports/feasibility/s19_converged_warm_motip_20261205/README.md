# S19 六轮温启动对照

北京时间 2026-12-07 00:17 完成 Stage E，冻结裁决为 `STOP_AT_FROZEN_NUMERIC_GATE`。HOTA 增加 1.036 点，低于 1.5 点的门槛。AssA 增加 1.310 点，低于 2.0 点的门槛。IDF1、拥挤三段 IDSW 和逐视频 HOTA 胜场三项通过。[冻结协议](protocol_snapshot.yaml) · [完整精度](aggregate_metrics.csv)

| 条件 | HOTA | DetA | AssA | IDF1 | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| M_BASE_CLEAN | 48.421 | 63.728 | 37.395 | 49.430 | 3423 | 6412 | 13335 |
| M_OUR_CLEAN | 49.457 | 64.378 | 38.705 | 50.554 | 2442 | 6280 | 13131 |

逐视频 HOTA 胜出 6/8，差值中位数 +0.234 点，最大变化为 `0053` +7.863 点和 `0037` −1.390 点。拥挤三段合并 HOTA 31.745 → 32.168，AssA 19.299 → 19.579，IDSW 2,969 → 2,077（−30.04%），FN 增加 144。序列 `0020` 占拥挤三段 IDSW 减少量的 826/892，HOTA 和 AssA 分别下降 0.381 和 0.360 点，FP 增加 247，FN 增加 274。序列 `0044` 的 FP 减少 480，AssA 下降 0.444 点。[逐视频](per_sequence_metrics.csv) · [分层、分数分位数和预检](diagnostics.json)

相对各自 S18 三轮结果，基线 HOTA 增加 8.229 点，处理臂增加 2.110 点，两臂差距从 7.154 缩至 1.036 点。两轮实验的训练长度和学习率日程同时变化。历史 `T2_TH040` 的 HOTA 为 57.572，检测与关联流程不同，作为项目历史参照。S19 两臂共享 S17 检测起点和 seed 13，各跑六轮、33,306 步。`epoch4.pth` 只用于恢复，两臂各以 `epoch6.pth` 跑一次已重复使用的 dev8（8 段、7,565 帧）。单次末轮评测无法判断收敛。[历史对照](historical_comparison.csv) · [学习曲线](learning_curves.csv)

总墙钟 35.114 小时，记账 209.002 GPUh。训练仅用物理 GPU 1、2、3、4、6、7，评测仅用 GPU1。预检和后检覆盖全部 GPU 尝试，未记录新增 GPU 错误。Stage D 样本来自独立闭环的同一 GT/帧事件，Route A 预检只度量候选输入差异。下一步由研究端按冻结规则关闭当前变体并审议另立假设的 S20，S19 保持停止。[事件样本](cases.jsonl) · [运行谱系](run_manifest.json) · [自检](checks.json) · [审计](EXPERIMENT_AUDIT.md) · [结论边界](CLAIMS_FROM_RESULTS.md)
