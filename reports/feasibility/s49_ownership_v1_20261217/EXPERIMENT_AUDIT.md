# S49 完整性审阅

2026-12-17 · **WARN**。GPT-6.3 Astra Ultra 对主产物进行同族只读复核，结论为暂定。首个审阅调用因模型用量限制退出，替代审阅已完成。运行产物、正式评分和数值裁决 `STOP` 可核验。完整 A1 工程验收存在一项缺口。

| 项目 | 状态 | 证据 |
|---|---|---|
| A · GT 来源与边界 | PASS，有保护范围说明 | 160 个封存文件复验通过，锁定先于 GT 边界，八段原始 GT 和留存诊断归档哈希一致。Python 钩子检查已知 GT 和历史路径，引擎按当前帧顺序取图，审阅未进行 OS 级文件追踪。 [封存锁](evidence/prediction_lock.json) · [GT 边界](evidence/gt_boundary.json) |
| B · 指标换算 | PASS | 使用 TrackEval pedestrian 官方聚合、HOTA 阈值平均与百分制换算。 [评测投影](../../../scripts/run_s15_motip.py) |
| C · 成果与覆盖 | PASS | 324 个新指标值与 TrackEval 原始明细匹配，36 行历史分数与 32 个预测哈希匹配旧包。 [总体](aggregate_metrics.csv) · [逐段](per_sequence_metrics.csv) |
| D · 代码与冻结门 | WARN | 32 轮首次写入帧及此前前缀精确一致，复算 34 门通过 12 项。A1 同组复读为 K=2、批次 16，K≤1 只验证原值复用。任务要求的单独无额外锚同组复读缺少执行。 [A1 现场](evidence/A1_summary.json) · [判门](evidence/gates.csv) |
| E · 范围 | PASS | 四臂、八个重复开发视频、单种子、30,260 帧次。已登记检测器重叠、旧种子标签及 REF_MK3 前视。 [运行清单](run_manifest.json) |
| F · 评测类型 | PASS | 官方评分使用原始 GT。共同检测连续性为离线描述性诊断。复算 32 行、16 个病例分层和 8 个最差段首例。A1 与写后读取核验无 GT。 [共同检测](evidence/common_detection.csv) · [病例抽样](evidence/case_plan.json) |

报告期从封存账本补齐了 56 个病例的 S4 写入、晋升、实际条件帧来源、FIFO 空间读取数以及首次结构性分配分歧。历史账本的 FIFO 证据粒度为数量，逐帧源号仅在新臂中可核验。跨臂通过相同检测键对照，各自使用本地 tid。 [病例上下文](evidence/case_context.jsonl)

确定性复算覆盖 160 个盲态文件、324 个新指标、34 项判门与 56 个病例键。独立全轮推理复现和 TrackEval 重跑状态为 `NOT_RUN`。 [复算记录](evidence/deterministic_replay.json)
