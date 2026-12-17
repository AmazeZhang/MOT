# S47 v2 实验完整性核验

2026-12-17 · `WARN`。只读评审使用独立上下文的 GPT-6.3 Astra（ultra），评审类型 `same-family`，判断状态 `provisional`。数值、覆盖与文件哈希另作确定性检查。

| 项目 | 状态 | 核验 |
|---|---|---|
| GT 来源和时序 | PASS | 预测锁定于 12:36:13.333852 +08:00，C 开放 GT 于 12:36:18.113548。448 个文件在评分前复验。正式分数来自 DanceTrack train 的八段真实行人标注，81,099 个行人帧。在线路径记录了输入锁与 Python GT 打开拦截。证据不覆盖操作系统级隔离。 |
| 分数口径 | PASS | 34 份 TrackEval `pedestrian_detailed.csv` 对应 2754 个指标值。五项点数依冻结接口转为 0–100，四项计数直接保留。数值与官方 JSON 和回传 CSV 精确一致。 |
| 文件与覆盖 | PASS | 88/88 个作业共 83,215 帧次。34 总体、272 逐视频、306 个来源定位逐一核对。S0 三视图和 MK3 共 32 个历史预测哈希一致。36 个历史指标行、324 个指标精确吻合。核对 36 个有效执行源文件及 10 个尝试日志。 |
| 运行完整性 | WARN | 正式评分成功。C 在 `compute_residual_profile_and_cases` 的逐段 `IDSW` 读取处失败，诊断表与案例未持久化。首试保留。A1 已耗尽兼容修复额度。正式裁决 `PARTIAL / INCONCLUSIVE`。 |
| 范围与追溯 | WARN | 八段为重复开发集，检测器微调包含这些视频，MK3 有 60 帧窗口。73 为配置与报告标签，生产入口未显式重置 RNG。渲染导入清空了作业级 CUDA 环境字段，88 项实际 UUID 均与启动映射吻合。 |
| 评估类型 | PASS | 官方 TrackEval 为 `real_gt`。CPU 合成夹具是工程验收。闭环机制诊断未完成。 |

[原始官方分数](evidence/scores_all_34_compact.json) · [评测日志](evidence/stage_c_trackeval_34.log) · [正式覆盖](evidence/actual_rollout_coverage.csv) · [历史锚点核验](evidence/anchor_parity.csv) · [GT 开放记录](evidence/gt_phase_opened.json) · [C 失败记录](evidence/c_r0_stdout.log)

审阅者另外按冻结公式从已锁定分数复算了 18 项数值门、24 条逐视频对照差、621 项聚合效应及 4,968 条逐段效应，差值与回传表一致。`S4_MIX` 为分数领先臂，11/18 项数值门通过。复算没有启动新的评估。独立整轮复现未执行。 [分数复算](evidence/score_only_replay.json) · [数值判门](evidence/score_only_gates.csv) · [效应表](evidence/score_only_effects.csv)
