# S23 B2 多种子确认与尺度扩展

北京时间 2026-12-08 03:21:49 完成并停在 Stage E。**dev8 三种子确认通过，LONG 未晋级，val25 完整主张门未通过。**[冻结协议](protocol_snapshot.yaml) · [逐项裁决](diagnostics.json)

| 范围与对照 | B2 HOTA 差值 | AssA 差值 | IDF1 差值 | 高交叠 IDSW 差值 |
| --- | ---: | ---: | ---: | ---: |
| dev8，配对 B1 | +2.532 | +3.056 | +2.866 | −69.7 |
| val25，配对 B1 | +2.301 | +3.136 | +3.019 | −98.7 |
| val25，S21 原生 B0 | +4.268 | +5.747 | +4.384 | **+187** |
| val25，静态 B1a | +5.111 | +6.627 | +5.278 | −150 |

dev8 的 seed 13/37/73 都有正向 HOTA 与 AssA 差值。seed 37 的 AssA 提升 1.617 点，冻结 AssA 门比较三种子均值。val25 上 B2 的均值为 57.810 HOTA、42.811 AssA、57.976 IDF1，18/25 段的配对平均 HOTA 更高。相对 B1，B2 平均少 144 次总 IDSW；相对 B0 平均多 341.7 次总 IDSW，且高交叠切换 1,454 → 1,641。按运行前锁定的三对照口径，val25 唯一失败条款是相对 B0 的高交叠身份切换。只比较配对学习 B1 时，该对照的五项描述性检查均通过。[三种子统计](seed_summary.csv) · [错因](clear_breakdown.csv)

seed 13 的 2×2 消融中，仅空间掩码组合对 B1 提升 2.770 HOTA / 3.339 AssA，高交叠 IDSW 少 91 次。仅质量记忆组合低 0.670 HOTA，交叠 IDSW 多 75 次。在空间掩码上加回质量记忆，HOTA 再高 0.398 点，交叠切换多 15 次。该观察限于本轮定义的组件包与单种子 dev8。B2_LONG 相对 B1_LONG 提升 3.038 HOTA / 3.617 AssA，绝对 HOTA 46.341，低于 48.741 门槛，两组 LONG 均未进入 val25。[组件消融](ablation_decomposition.csv) · [LONG 裁决](diagnostics.json)

实际 3.310 墙钟小时、9.719 GPUh。完成 12 组 dev8、8 组 val25；dev8 的 seed 13 配对结果复用 S22b。val25 有 G1 与 S16 历史使用，S23 对新策略执行固定权重和阈值的一次比较。标定限于 train32 尾部，正式推理未读 GT，物理 GPU0/5 全程排除。[运行清单](run_manifest.json) · [审计](EXPERIMENT_AUDIT.md)

下一步由研究端使用已归档的 CLEAR 记录复核 B2 对 B0 的交叠切换代价，再决定后续协议。本轮停在 Stage E。[精确指标](aggregate_metrics.csv) · [逐段指标](per_sequence_metrics.csv) · [结论范围](CLAIMS_FROM_RESULTS.md)
