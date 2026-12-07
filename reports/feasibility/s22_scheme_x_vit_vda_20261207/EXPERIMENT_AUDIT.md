# S22 实验完整性审计

2026-12-07。独立上下文审阅使用 GPT-6.2-Sol ultra，同家族暂定裁决为 **`WARN`**。原始数值、哈希和晋级门可从归档证据核对。审阅期间只读检查，未重训、重做推理或重跑 TrackEval。[结构化审计](EXPERIMENT_AUDIT.json) · [检查记录](checks.json)

| 检查 | 状态 | 证据 |
| --- | --- | --- |
| A. 真值来源 | PASS | 官方评测用 DanceTrack GT；训练在 train32 使用 GT 构造标签和几何代理，历史来自先前检测的 IoU 关联。特征和闭环读图像及检测缓存；控制器为身份校验读取 GT 哈希。[训练](../../../scripts/s22_train.py#L47) · [提取](../../../scripts/s22_assets.py#L124) |
| B. 分值归一化 | PASS | 官方汇总沿用 TrackEval 的 0–100 换算；在线关联用余弦和 sigmoid。[指标导出](../../../scripts/run_s15_motip.py#L681) · [关联](../../../scripts/s22_track.py#L117) |
| C. 结果存在且一致 | PASS | 归档摘要逐字段核对 495 个导出值，五份官方原始明细另核对 405 个字段（按源表序列化精度），GT 总计 81,099 框。32 条逐段配对和 CLEAR 切换计数一致。原有 367 项证据哈希均通过，终版含补充索引。[指标](aggregate_metrics.csv) · [明细](per_sequence_metrics.csv) · [证据索引](artifacts.json) |
| D. 评测路径 | PASS | 实际执行 TrackEval、CLEAR 错因分类、逐段配对和代理校准。根据导出分箱复算了 Brier/ECE。[导出入口](../../../scripts/export_s22.py#L32) · [诊断](diagnostics.json) |
| E. 证据范围 | WARN | 单种子、复用 dev8 的八段及固定 S21 检测。DINOv2 权重能下载，零重叠来源无法验证，Stage A 在训练前启用 S21 冻结 PAFPN 回退。结论限于执行配置。[协议](protocol_snapshot.yaml) · [谱系](run_manifest.json) |
| F. 评测类型 | PASS | 官方 MOT 指标和 CLEAR 错因使用真实标注。可见性用框交叠和底边顺序的 GT 几何代理。100 步短测及前 200 帧轨迹字节一致性属于工程验收。[错因](../../../scripts/export_s22.py#L100) · [代理](../../../scripts/export_s22.py#L131) · [前缀检查](../../../scripts/s22_track.py#L194) |

完整方案 X 对最强同检测对照 B1a 低 3.491 HOTA、4.439 AssA，高交叠 IDSW 多 465 次，3/8 段 HOTA 胜出。对等容量 B1 仅增加 0.762 HOTA 和 0.744 AssA，低于两项晋级门槛。历史 T2_TH040 基准采用另一检测谱系。结合现场记录，Stage E 的 `PROMOTION_GATE_NOT_MET` 成立。[冻结门禁](protocol_snapshot.yaml) · [指标与差异](diagnostics.json)

三学习组各 33,366 步、100,086 样本，B1 和 X 可训练参数量相差 1.146%。共享层初始化受组别模块消耗随机数影响。B2 同时改变邻居上下文、可见性监督、池化、时序质量加权和锚更新；X 还学习合成偏移并修正关联与 Kalman 更新，评测轨迹仍用原始检测框。训练历史来自检测 IoU，闭环历史来自 Kalman 和学习记忆。静态标定三档均错 53/717，按规则取 0.25。配对来自独立闭环，记录的接受边和新生轨迹不足以区分候选拒绝、阈值或同状态因果作用。[模型](../../../scripts/s22_model.py#L46) · [标定](../../../scripts/s22_train.py#L217) · [闭环](../../../scripts/s22_track.py#L95)

审阅核对 40 段检测缓存和 GT/seqinfo 哈希、14 份源码快照及提取控制器快照、100,098 条正训步记录、32 组轨迹前缀和 21 对 GPU 守卫记录。实际消耗 1.216 墙钟小时、3.607 GPU 小时及 12.504 GiB。守卫记录 UUID 与 PCI 映射，进程环境由源码和 UUID 重建。并行阶段单组故障时控制器等待其他任务，CPU 评分完成后检查硬预算。S22 未单独锁定 TrackEval 树，现场可访问树匹配 S21 锁。上述执行控制缺口在本次已完成任务中无已观察到的影响。[运行清单](run_manifest.json) · [守卫](../../../scripts/s22_guard.py#L97) · [调度](../../../scripts/s22_pipeline.py#L181)

归档本轮闭环负结果，保留 B2 对 B1 的整组观察。S23 持续关闭。机制拆解、DINOv2 实测、多种子和正式基准仍缺证据。[结论范围](CLAIMS_FROM_RESULTS.md) · [交接](../../../docs/a2a/LATEST.md)
