# S24 标定与跨数据集验证

北京时间 2026-12-08 16:43:50 停在 Stage E。Stage B/C/D 状态为 COMPLETED/COMPLETED/COMPLETED。冻结主策略为 `STRICT_HIGH_EMIT`。val25 的 B2 均值 HOTA 58.374，高交叠 IDSW 1631.3。

墙钟 4.435 小时、17.544 GPUh。完整性审计为同家族暂定 `WARN`，研究结论为 `partial`。DanceTrack 训练更新为 0。DanceTrack 阈值仅在 train32 尾段标定，val25 用于冻结规则下的策略选择。test35 只打包与核验，未上传评测平台。SportsMOT 检测器选择为 `CROSS_TRACKING_DETECTOR_TRANSFER`。

## DanceTrack val25 策略门

| 策略 | B2 HOTA | B2−B1 HOTA | B2−B1 AssA | B2 高交叠 IDSW | 晋级门 |
| --- | ---: | ---: | ---: | ---: | --- |
| `S23_BASE` | 57.810 | +2.301 | +3.136 | 1641.0 | 原策略 |
| `RECAL_PENALIZED` | 58.037 | +2.783 | +3.873 | 1698.7 | 未通过 |
| `STRICT_HIGH_EMIT` | 58.374 | +2.845 | +3.967 | 1631.3 | 通过 |

相对 S23 原策略，STRICT 平均减少 9.7 次高交叠切换，总 IDSW 增加 18。与原生 OC-SORT 仍相差 177.3 次高交叠切换。高交叠 IDSW 统计切换时与同帧其他 GT 框 IoU ≥ 0.30 的事件。绝对次数随检测匹配覆盖变化。[逐项门槛](phase1_policy_selection.json) · [完整指标](aggregate_metrics.csv)

## DanceTrack test35

完成 9 份 ZIP，每份覆盖 35 段。检查包含轨迹行有效性、首段 200 帧截断、序列名和 ZIP 校验。[提交包清单](test35_submission_manifest.json)

## SportsMOT val45

COCO 静态检测 DetA 为 12.608，冻结门槛为 65.000。后续标记为 `CROSS_TRACKING_DETECTOR_TRANSFER`。 [检测器门](sportsmot_detector_selection.json)

| 路径 | 条件 | HOTA | AssA | IDF1 | DetA | IDSW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DanceTrack 权重迁移 | `B1_WHOLEBOX_VIT` | 41.442 | 51.112 | 38.015 | 33.612 | 1564.333 |
| DanceTrack 权重迁移 | `B2_VDA_MASK_ONLY` | 42.318 | 53.238 | 38.771 | 33.645 | 1566.333 |
| SportsMOT 同配方复训 | `B1_WHOLEBOX_VIT` | 63.547 | 53.796 | 66.403 | 75.133 | 1582.667 |
| SportsMOT 同配方复训 | `B2_VDA_MASK_ONLY` | 64.289 | 54.904 | 66.841 | 75.347 | 1568.333 |

迁移与域内复训的配对 HOTA 在三种子均为正。域内排球三种子各有下降，HOTA 均值差为 −1.145。两条路径均为本地比较，S21 的外部跟踪预训练超出 SportsMOT 竞赛数据规则。[SportsMOT 规则](https://mcg-nju.github.io/SportsVideo/SportsMOT.html)

表内是三个种子的官方聚合均值。指标比例以 0–100 表示。[逐种子与运动分层](aggregate_metrics.csv) · [配对差值](seed_summary.csv) · [逐段](per_sequence_metrics.csv)

首次磁盘版特征预算门与后续匿名内存方案均已归档。内存版复用相同检测与提取配置，数据盘最终占用 20.91 GiB。已复核 124 个白名单 GPU 作业、1,500 条逐组逐段指标、110 条聚合与分层结果。

研究端复核结果与公开数据范围，再决定是否提交 test35 包。 [审计](EXPERIMENT_AUDIT.md) · [结论范围](CLAIMS_FROM_RESULTS.md) · [检查](checks.json) · [诊断](diagnostics.json) · [运行清单](run_manifest.json)
