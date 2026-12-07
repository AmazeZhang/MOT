# S22b 方案 X 收官验证

北京时间 2026-12-07 22:18:59 完成并停在 Stage E。**只有掩码与记忆组 B2 通过 S23 晋级门。** 完整组 X 未过门。裁决按冻结协议，以官方总体 HOTA 最高的 `B1_WHOLEBOX_VIT` 为主对照。S23 未启动。[冻结协议](protocol_snapshot.yaml) · [逐项裁决](diagnostics.json)

| 条件 | HOTA | AssA | IDF1 | DetA | IDSW |
|---|---:|---:|---:|---:|---:|
| B1a_VIT_STATIC_BYTE | 42.426 | 24.795 | 42.785 | 73.341 | 1347 |
| B1_WHOLEBOX_VIT | 44.573 | 27.202 | 41.914 | 73.738 | 1374 |
| B2_VDA_MASK_ONLY | 47.741 | 31.087 | 46.427 | 73.902 | 1316 |
| X_OUR_FULL | 45.694 | 28.688 | 44.763 | 73.423 | 1444 |
| B0_OCSORT_USEBYTE | 43.168 | 25.915 | 41.708 | 72.523 | 1127 |

相对 B1，B2 的 HOTA / AssA / IDF1 分别提高 **3.168 / 3.885 / 4.513** 点，7/8 段 HOTA 胜出，DetA +0.164 点，高交叠 IDSW 1,000 → 924，总 IDSW 1,374 → 1,316。B2 相对 S21 B0 的 HOTA 也提高 4.572 点，伴随总 IDSW 多 189 次、高交叠 IDSW 多 119 次。相对 B1，B2 在 `0024` 下降 4.864 HOTA，缺口后切换增加 17 次。[精确指标](aggregate_metrics.csv) · [逐段差值](paired_sequence_deltas.csv) · [错因计数和案例](diagnostics.json)

X 对 B1 的 HOTA / AssA 提升 1.121 / 1.485 点，5/8 段 HOTA 胜出，高交叠 IDSW 多 23 次。X 相对 B2 低 2.047 HOTA、2.400 AssA，多 128 次总 IDSW。X 在 82,239 个检测框中有 48,262 个满足偏移门控条件；其离线可见性几何代理误差略低于 B2。两组同时存在训练目标和标定参数差异，现有比较无法单独归因给偏移分支。[错因和门控摘要](diagnostics.json) · [train32 标定](calibration.csv)

总墙钟 1.230 小时，2.931 GPUh。两次前置兼容故障均保留，分别发生在提取 worker 启动前的源码哈希记录，以及短测启动前的 TrackEval 源码检查。四组共用固定 S21 MOT17CH 检测和 ImageNet-1K ViT-B/16 裁切 token，各覆盖复用 dev8 的 8 段、7,565 帧。B0 引用 S21 正式结果。新结果仅覆盖 seed 13。预训练来源由官方 ImageNet-1K 训练配方和权重哈希核验，缺少逐图重复清单。可见性只与 GT 几何代理对账。[运行清单](run_manifest.json) · [完整性审计](EXPERIMENT_AUDIT.md)

下一步由研究端复核并单独冻结以 B2 为候选的 S23 确认协议。[结论范围](CLAIMS_FROM_RESULTS.md) · [交接](../../../docs/a2a/LATEST.md)
