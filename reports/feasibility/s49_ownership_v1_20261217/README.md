# S49 v1 空间记忆写入

**`COMPLETED / STOP`**。停在 `R`。完成冻结范围的推理、封存、评分和判门。

新闭环 32/32，正式总体 4/4、逐视频 32/32。卡时 2.374323 GPUh，导出前墙钟 2878.0 秒。

| 新臂 | HOTA | AssA | IDF1 | DetA | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROBUST_MIX | 63.76736 | 49.18783 | 62.76189 | 82.86003 | 922 | 2596 | 4563 |
| JOINT_MIX | 64.05059 | 49.58437 | 62.95094 | 82.93138 | 877 | 2538 | 4516 |
| SELF_MIX | 65.76512 | 52.30222 | 64.78567 | 82.88755 | 917 | 2537 | 4465 |
| MATCH_MIX | 65.24572 | 51.36386 | 64.47272 | 83.06054 | 901 | 2491 | 4491 |

冻结判门通过 12/34。ROBUST 有 8/8 段满足实际读取曝光。 [判门](evidence/gates.csv)

ROBUST 比 S4 高 0.05696 HOTA，低 0.02570 AssA，增加 75 次 IDSW。JOINT、SELF、MATCH 的 HOTA、AssA、IDF1 均高于冻结主臂。SELF 是本轮数值最高的对照，较 S4 高 2.05473 HOTA，且多 70 次 IDSW。 [全精度差值](evidence/score_deltas.csv)

范围为复用的 `motion_dev8`，历史检测器的微调包含这八段，运行使用单一种子 73。正式指标为 TrackEval 官方聚合，56 个病例与共同检测另属离线诊断。 [病例](cases.jsonl) · [主张边界](CLAIMS_FROM_RESULTS.md)

完整性审阅为 `WARN`。A1 已验证 200 帧历史前缀、K=2 同组复读及 K≤1 原值复用。任务要求的单独无额外锚同组复读未执行，严格工程验收标为 `INCOMPLETE`。已执行的正式分数和数值裁决 `STOP` 保留。研究端下一步复核并归档。 [完整性审阅](EXPERIMENT_AUDIT.md)

[冻结协议](../../../manifests/protocols/s49_ownership_v1_20261217.yaml) · [覆盖](evidence/rollout_coverage.csv) · [核验](checks.json) · [总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv)

| 对照 | ROBUST HOTA 差 | AssA 差 | IDF1 差 | 逐段 HOTA 胜/平/负 |
|---|---:|---:|---:|---:|
| S4_MIX | +0.05696 | -0.02570 | +0.04108 | 3/0/5 |
| S0_MIX | +0.64470 | +0.67979 | +1.33926 | 5/0/3 |
| S0_DET | +0.59534 | +0.72203 | +1.36306 | 5/0/3 |
| REF_MK3 | +0.24027 | -0.08759 | -0.19495 | 6/0/2 |
| JOINT_MIX | -0.28324 | -0.39654 | -0.18905 | 4/0/4 |
| SELF_MIX | -1.99777 | -3.11439 | -2.02379 | 4/0/4 |
| MATCH_MIX | -1.47837 | -2.17603 | -1.71083 | 4/0/4 |

[全精度差值](evidence/score_deltas.csv) · [逐段分布](evidence/paired_comparison_summary.json) · [共同检测诊断](evidence/common_detection.csv)
