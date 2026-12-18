# S50 v1 完整性审阅

**审阅等级 `WARN`，数值裁决 `STOP`。** 首次审阅因模型用量限制退出。GPT-6.3 Astra 完成替代同族只读审阅，结论为暂定。正式分数、冻结判门和运行覆盖均可复验。审阅发现的报告问题已在回传阶段补齐。

| 项目 | 状态 | 核验 |
|---|---|---|
| GT 来源与边界 | PASS | 核对 16,681 个 train32 拟合查询、四个尾段、八份 DanceTrack GT 和 151 项盲态文件。盲态锁先于 CPU GT 边界。访问保护使用 Python 审计钩子，OS 级访问追踪未执行。 [盲态锁](evidence/blind_lock.json) · [GT 边界](evidence/gt_boundary.json) |
| 指标与分母 | PASS | TrackEval 官方比例乘 100，事件保留整数。189 个标定目标与七组选择单独复算。 [总体](aggregate_metrics.csv) · [标定](evidence/calibration.csv) · [选择](evidence/calibration_selected.csv) |
| 产物与覆盖 | WARN | 八个总体和 64 个逐段共 648 个指标值与 TrackEval 明细完全匹配。回传前补清完整覆盖的缺失原因字段、16 个跨臂病例的上下文和旁人记录，以及两项测速的精确差值。 [数值复算](evidence/deterministic_replay.json) · [病例上下文](evidence/common_case_context.jsonl) · [效率表](evidence/efficiency.csv) |
| 执行、修复与判门 | PASS | 核对 38 个源码快照、六项 A0 运行文件、54 个拟合文件、258 个父尝试复用文件和 28 项门。复用后的监控日志追加测速记录，原 79,501 字节仍为完整前缀。五个新头均未过系统门，FULL 的配对性能条件通过 4/8。 [修复谱系](evidence/compatibility_repairs.json) · [判门](evidence/gates.csv) |
| 范围 | PASS | 单种子 73、复用的 dev8，固定检测器的训练包含这八段。结论限开发范围。 [主张边界](CLAIMS_FROM_RESULTS.md) |
| 评测类型 | PASS | 正式分数为真实 GT 的 TrackEval 结果。标定、同状态配对与共同检测连续性各用独立口径。混合来源视图限训练。 [诊断](diagnostics.json) · [拟合](evidence/fit.csv) |

回传阶段从已封存预测和账本补齐跨臂病例，原 24 个抽样键与正式分数保持其权威来源。独立训练、推理及正式评分重跑状态均为 `NOT_RUN`。 [产物核验](checks.json)
