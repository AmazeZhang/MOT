# S50 v1 主张边界

冻结裁决为 `STOP`。同检测器、同序列、分别标定的两套基础方法中，HYBRID 的 HOTA 为 59.19029，达到本轮最高值。FULL 为 56.14080，较 HYBRID 低 3.04949 点，AssA 低 3.70004 点，IDF1 低 1.85769 点。五个新头都未过系统投入线。 [总体分数](aggregate_metrics.csv) · [冻结判门](evidence/gates.csv)

FULL 相对 LOCAL 提高 0.53599 HOTA 和 0.97791 AssA，配对增量门总计通过 4/8。使用同一权重和标定的 FULL_OFF 的 HOTA 高 0.79354、IDSW 多 18。77,934 个可比较的同状态检测中，开启分支有 25 个纠正、10 个损伤。分配层的局部观测与全段独立闭环分别解释。 [配对差](evidence/paired_deltas.csv) · [同状态核验](evidence/same_state.csv)

原图端到端测速在 0012、同一卡下为 B2 17.66 FPS、FULL 17.49 FPS。速度到其他序列、模型增益到新种子和验证划分的外推均缺证据。开发集使用种子 73，固定检测器的训练覆盖 dev8。 [效率表](evidence/efficiency.csv) · [执行清单](run_manifest.json)
