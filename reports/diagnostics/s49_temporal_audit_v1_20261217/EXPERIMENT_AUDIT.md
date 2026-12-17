# S49 时间尺度补充核验完整性审阅

**审阅结论 `WARN`**。GPT-5.6-Sol Ultra 完成同族只读审阅，结论为暂定。警告针对事后诊断范围。数值复算和冻结裁决 `ARCHIVE_STOP` 通过核验。

| 项目 | 状态 | 核验 |
|---|---|---|
| GT 来源与边界 | PASS | 40 份封存预测先核对，随后打开八段原始 DanceTrack GT 的只读核验边界。 [预测锁](evidence/prediction_input_lock.json) · [GT 边界](evidence/gt_boundary.json) |
| 数值与归一分母 | PASS | 审阅复算 40 个全段最优值、6,760 个分窗相位、40 条单调链、分解、6 项门和 5 个总体 IDF1。分窗按相位数取平均，总体 IDF1 的分母为 GT 与预测人帧之和。 [相位](phases.csv) · [总体 IDF1](pooled_idf1.csv) |
| 真实产物与覆盖 | PASS | 审阅时清单内 28 份 Git 文件和 208 份服务器文件哈希一致。报告收口后重新核验附件清单。 [覆盖](coverage.csv) · [清单](artifacts.json) |
| 执行管线与切换回放 | PASS | 核对 37,825 帧次、4,464 次切换保持、180 行时长分层和 20 个病例。S4 与 S48 的 847 条记录逐键一致。 [运行验收](evidence/acceptance_B.json) · [保持时长](hold_distribution.csv) |
| 可支持范围 | WARN | 八段 `motion_dev8`、五组已有输出、单种子或历史标签、检测器训练覆盖及事后选定主尺度。可用于封存输出的时间尺度诊断。独立种子、全量基准与单次写入因果证据均未取得。 [冻结任务](../../../docs/a2a/S49_TEMPORAL_AUDIT_DESIGN.md) |
| 评测类型 | PASS | 分窗和 CLEAR 回放是使用真实 GT 的局部诊断。总体 IDF1 是对已有官方值的计数复验。合成夹具用于工程验收。本轮未发起正式评分。 [核验](checks.json) |

执行者另用独立实现从原始诊断账本复算 40 个全段最优值、400 个预定抽核相位、4,464 次切换保持及 20 个病例窗口。独立推理复现与 TrackEval 重跑均为 `NOT_RUN`。 [原始账本复算](evidence/raw_replay.json)
