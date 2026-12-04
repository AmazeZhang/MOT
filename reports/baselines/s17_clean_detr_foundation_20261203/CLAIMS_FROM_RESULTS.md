# S17 · 结果支持的主张

**裁决 `partial`，同模型家族复核，暂定。完整性审计 `WARN`。** 新会话 GPT-6.2-Sol Ultra 对固定比较及数值门的判定信心为高。引用的 22 个数值均在现有证据中定位，另复算总体和逐视频差值。审计限制包括单 seed、复用的 dev8、S16 指标口径及依赖快照缺失。[完整性审计](EXPERIMENT_AUDIT.md)

在 seed 13、固定上游分数阈值 0.30 和各 7,565 帧的复用 dev8 上，train32 单帧微调相对 COCO 初始化提升 DetA 11.326、DetRe 9.052、DetPr 8.587、LocA 2.271 个百分点。DetA 升至 67.219，8/8 段胜出。IoU 0.50 的 FP 由 13,737 降至 6,682，FN 由 20,434 降至 12,200。两臂同步 GPU1 前向均约 34.53 ms/帧。[总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv)

冻结门要求 DetA 至少 72.000，实测差 4.781 个百分点，裁决 `FOUNDATION_GATE_NOT_MET`。拥挤三段 DetA 增加 7.940 点至 57.544，其余五段增加 17.973 点至 82.407。`0020` 的 DetA 改善，DetPr（76.293 → 73.797）和 LocA（82.357 → 80.044）下降。`0044` 的末轮 DetA 和增幅均最低（49.943，+5.606）。[冻结协议](protocol_snapshot.yaml) · [分层和门槛](diagnostics.json)

证据覆盖固定检测口径和单 seed。S16 的 63.938 来自另一套输出和匹配策略的闭环跟踪，仅作历史背景。当前没有同口径 S16 比较、跟踪关联收益、跨 seed 或完整基准证据。末轮权重归档为未晋级的候选检测基线。接手时先核对现有拥挤场景检测误差，研究端决定后续方案。[服务器交接](../../../docs/a2a/S17_CLEAN_DETR_FOUNDATION_SERVER_RETURN_20261204.md)
