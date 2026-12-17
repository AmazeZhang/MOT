# S48 v1 · B 身份诊断补齐

**B 已通过。** 续接保留原覆盖与锚龄表各 88 行，补齐 88 行共同检测、32 行四组 A 配对、192 行残余画像和 2,585 条切换。切换逐臂逐段与 S47 官方 IDSW 核对，S0 为 925、S7 为 813、S4 为 847。G/D 属后续授权，本次结束在 B 回传。

[共同检测](evidence/common_detection.csv) · [四组 A 配对](evidence/acm_pairs.csv) · [残余画像](evidence/residual_counts.csv) · [切换明细](evidence/idsw_flags.csv.gz) · [案例](evidence/pair_cases.jsonl)

## 固定 C、M 后的长期记忆配对

分母为交集检测中、同一 GT 在 1–30 帧内的相邻观测对。逐臂在内部判断 tid 是否连续。净变化为修复减损伤，净率使用所有合格观测对加权。

| A 开减关 | 合格观测对 | 修复 | 损伤 | 净变化 | 净率 | 逐段净正 / 净负 |
|---|---:|---:|---:|---:|---:|---:|
| S2-S0 | 74,392 | 601 | 692 | -91 | -0.122% | 4 / 4 |
| S4-S1 | 74,846 | 552 | 543 | +9 | +0.012% | 4 / 3 |
| S6-S3 | 73,833 | 508 | 559 | -51 | -0.069% | 0 / 8 |
| S7-S5 | 74,372 | 509 | 473 | +36 | +0.048% | 3 / 5 |

共同检测连续性是描述性代理，受检测覆盖与轨迹合并影响。逐段配对表并列报告官方 IDF1 和 FN。`0037` 上，`S4−S1` 的共同检测连续性净变化为 0，官方 IDF1 却下降 9.2046 点。这个分歧表明，共同检测连续性无法单独解释该视频的身份质量下降。

## CLEAR 残余与案例

| 臂 | IDSW | 当前无候选 | 原始碰撞 | 历史写入不一致 | 持有新 tid 时长中位数 / 最长 |
|---|---:|---:|---:|---:|---:|
| S0 | 925 | 3 | 56 | 643 | 4 / 568 帧 |
| S7 | 813 | 8 | 59 | 547 | 5 / 580 帧 |
| S4 | 847 | 5 | 76 | 596 | 5 / 540 帧 |

共 321 条逐 GT 记录、2,585 条切换后持有记录和 28 个冻结抽样案例。标记允许重叠。持有长度统计连续匹配的新 tid，末帧右删失另作标记。案例记录两端检测分数及其他人的 CLEAR 连续性。

[逐 GT 持有](evidence/clear_gt_duration.csv) · [切换后持有](evidence/clear_new_tid_holds.csv) · [持有时长分布](evidence/clear_hold_distribution.json) · [ID 双向映射](evidence/clear_id_maps.json) · [抽样清单](evidence/pair_case_sampling.json)

## 执行与交接

CPU 尝试 `b_completion_r0` 用时 77.77 秒，核验时增补累计墙钟 271.81 秒，限额 2,700 秒。实耗 0 GPUh。S47 原始成绩和原停机档案继续有效。S48 v1 原轮的 `PARTIAL / INCONCLUSIVE` 保留。新增 B 证据来自重复使用的开发集，历史检测器训练包含八段。

下一步由研究端用四组逐段配对和残余画像审阅长期记忆的身份代价。此增补在 B 封存后结束。

[增补协议](../../../manifests/protocols/s48_identity_diagnostics_b_completion_20261217.yaml) · [原停机档案](../s48_identity_diagnostics_v1_20261217/README.md) · [原官方总体](../../feasibility/s47_online_lifecycle_v2_20261217/aggregate_metrics.csv) · [核验](checks.json)

回传只读复算命令

```sh
CUDA_VISIBLE_DEVICES="" /media/imc/data/mot-data/envs/s01-motip/bin/python -B scripts/s48_b_replay.py
```
