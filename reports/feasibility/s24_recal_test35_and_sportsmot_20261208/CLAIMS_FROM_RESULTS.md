# S24 结果范围

同家族独立上下文审阅为暂定 **`partial`**，置信度高。完整性审计为 `WARN`。证据预检确认 274 个值存在，正式表另逐项核对源评分与逐种子差值。[完整性审计](EXPERIMENT_AUDIT.md) · [指标](aggregate_metrics.csv)

- **DanceTrack 通过冻结策略门，高交叠代价仍存在。** `STRICT_HIGH_EMIT` 是唯一入选预设。val25 中 B2 达 58.374 HOTA，对配对 B1 平均提升 2.845 HOTA、3.967 AssA、4.203 IDF1。高交叠 IDSW 为 1,631.3，低于 S23 原策略 9.7 次、低于同管线纯运动对照 131.7 次，高于原生 OC-SORT 177.3 次。相对 S23，B2 总 IDSW 增加 18，FP 减少 6,361.7，FN 增加 6,262.7，Frag 增加 555.7。B2 seed 13 的总切换与高交叠切换均比配对 B1 多。val25 已参与策略选择。两份 B2 权重仍选到原标定阈值下界。[策略门](phase1_policy_selection.json) · [候选表](phase1_and_sportsmot_calibration.csv) · [三种子差值](seed_summary.csv)
+- **高置信输出过滤解释 RECAL 与 STRICT 的差别。** 在 dev8 与 val25，8 个条件的权重、标定和 264 对关联日志完全一致。val25 的 B2 相对 RECAL 增加 0.337 HOTA，减少 67.3 次高交叠切换，并增加 6,289.7 个 FN 和 548 次碎片。该变化发生在轨迹写出环节。[实现](../../../scripts/s24_track.py#L29) · [策略门](phase1_policy_selection.json)
+- **SportsMOT 有总体配对收益，也有项目差异。** 在共享的 S21 检测器下，冻结 DanceTrack 权重迁移的 B2 相对 B1 提升 0.877 HOTA、2.126 AssA 和 0.756 IDF1，域内复训分别提升 0.742、1.108 和 0.438。两条路径的总体 HOTA 均为 3/3 正增量。迁移总 IDSW 平均增加 2。域内排球的 HOTA、AssA、IDF1 三种子均下降，HOTA 均值差 −1.145，总 IDSW 平均增加 31。域内总体 FN 增加 206，缺口后 IDSW 增加 59。SportsMOT 结果应限定为共享跨数据集检测器的本地 val45 比较。验证集参与 COCO 回退门。B2 比 B1 多 129 个有效参数，同时改变空间掩码、质量记忆及各臂标定，跨路径比较还改变训练域。[按运动与种子](seed_summary.csv) · [错因明细](clear_breakdown.csv) · [训练记录](sportsmot_learning_curves.json) · [检测器门](sportsmot_detector_selection.json)
+- **test35 已具备工程打包证据。** 九份 ZIP 齐全，首段 200 帧因果验收与格式核验通过。线上分数须由官方提交取得。[包清单](test35_submission_manifest.json)

**下一步。** 研究端审核本报告的限定措辞及公开使用范围，再决定是否授权提交已核验的配对 test35 包。当前停在 Stage E。
