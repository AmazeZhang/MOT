# S50 局部身份来源监督 v1

**COMPLETED / STOP**。执行至 R。

完成 6/6 次全量拟合、189/189 次标定、64/64 个闭环。
官方总体 8/8，逐段 64/64。卡时 6.3190 GPUh。
截至报告导出墙钟 5381.6 秒。

| 条件 | HOTA | AssA | IDF1 | DetA | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2 | 54.90543 | 36.01755 | 53.08792 | 83.91913 | 663 | 522 | 4620 |
| HYBRID | 59.19029 | 41.41518 | 57.31815 | 84.74510 | 601 | 484 | 4739 |
| POOL | 55.86995 | 37.26297 | 54.30536 | 83.97789 | 651 | 518 | 4599 |
| HEAD | 55.90504 | 37.50975 | 54.15159 | 83.51620 | 658 | 519 | 4609 |
| BAG | 55.85420 | 37.16958 | 54.77265 | 84.11772 | 634 | 501 | 4642 |
| LOCAL | 55.60481 | 36.73723 | 53.92031 | 84.35284 | 710 | 488 | 4701 |
| FULL | 56.14080 | 37.71514 | 55.46045 | 83.74219 | 663 | 505 | 4630 |
| FULL_OFF | 56.93434 | 38.78750 | 55.76299 | 83.75202 | 681 | 505 | 4634 |

所有分数来自重复使用的 motion_dev8，固定检测器的训练覆盖 dev8。单种子 73 用于开发阶段。
研究端下一步复核并归档本轮 `STOP` 裁决。

[任务书](../../../docs/a2a/S50_SOURCE_TASK.md) · [核验](checks.json) · [覆盖](evidence/coverage.csv) · [完整总体](aggregate_metrics.csv) · [完整逐视频](per_sequence_metrics.csv)

## 主臂、参照与配对项

闭环 HOTA 数值最高的组为 `HYBRID`。冻结系统参照为 `HYBRID`，主臂 `FULL` 保持独立报告。FULL 的 HOTA 为 56.14080，相对参照 HOTA -3.04949、AssA -3.70004、IDF1 -1.85769、DetA -1.00291 点，并伴随 IDSW +62 次。逐段 HOTA 胜/平/负为 2/0/6。 [全精度配对差](evidence/paired_deltas.csv)

系统 HOTA 投入线为 59.94029。五个新头均未达到系统四门，FULL 的四项系统门均未通过。FULL 对 LOCAL 的 HOTA、AssA 差分别为 +0.53599、+0.97791 点，配对性能门总计过 4/8 项。FULL_OFF 复用 FULL 权重和标定，HOTA 高 0.79354、AssA 高 1.07236 点，IDSW 同时多 18 次。冻结裁决为 `STOP`，候选为空。 [逐门记录](evidence/gates.csv)

0012 原图端到端测速使用 GPU 1，前 20 帧预热。B2 为 17.662 FPS、811,349,504 字节峰值显存，FULL 为 17.488 FPS、811,693,568 字节。FULL 慢 0.174 FPS，峰值显存多 344,064 字节。 [效率表](evidence/efficiency.csv)

同状态比较在 77,934 个有完整标签的可比较检测中记录 25 次纠正、10 次损伤。双方都分配的 81,169 个检测中，有 84 个选了不同历史，另有 3,235 个检测缺少所需标签。跨臂共同检测按实际发射的原始检测键对齐，在各自轨迹内判连续，24 个病例按冻结层级取样。16 个跨臂病例另附两端前后 8 帧与旁人匹配记录。 [同状态](evidence/same_state.csv) · [共同检测](evidence/common_detection.csv) · [病例](cases.jsonl) · [跨臂病例上下文](evidence/common_case_context.jsonl)

`r0` 完成训练、标定和全部预测，封存时发现 0044 的账本与预测同帧行顺序不同，报告的可选损失列也触发导出错误。`r1` 使用两项兼容额度，复验并复用 `r0` 的训练、标定和预测。615,660 行可按检测键与轨迹号逐行重建。评分在 151 项盲态文件锁定后执行一次。 [兼容修复](evidence/compatibility_repairs.json) · [行校验](evidence/seal_row_checks.json) · [GT 边界](evidence/gt_boundary.json)

替代只读审阅为 `WARN`，指出的报告缺失原因、跨臂病例上下文和测速精度已补齐。 [完整性审阅](EXPERIMENT_AUDIT.md)

[输入与输出复验](evidence/artifact_replay.json) · [648 个指标原值复算](evidence/deterministic_replay.json) · [训练曝光](evidence/training_exposure.json) · [标定选择](evidence/calibration_selected.csv) · [历史结果旁列](evidence/historical_reference_only.csv)

含审阅服务等待和最终回传，总墙钟 5.075 小时，上限 6 小时。 [资源核验](evidence/resources_reconciled.json)
