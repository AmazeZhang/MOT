# S30 · SAM2像素可见性蒸馏

状态 `STOPPED_PARTIAL`。执行停在门禁：RuntimeError('A1_TEACHER_MASK_GATE_NOT_MET')；未运行的下游组明确列为NOT_RUN。

问题：只替换训练期可见性标签，是否修复SportsMOT排球负增益并保持DanceTrack的零SAM2学生推理性能？协议为v1，单轮3种子13/37/73，禁止追加调参。

SAM2独立环境 `/media/imc/data/mot-data/envs/sam2`，Python3.11 / torch2.5.1cu121；原PAFPN环境保留实际torch2.6.0cu124，未按任务示例降级。已核验固定物理GPU1/2/3/4/6/7 UUID/PCI，GPU0/5禁用。安装缺少setuptools的失败与修复1/2已保留。

尚无本轮闭环科研结果；A0冒烟不是HOTA证据。

[完整精度总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [种子汇总](seed_summary.csv) · [曲线](learning_curves.csv) · [效率](efficiency_frontier.csv) · [检查](checks.json) · [工件](artifacts.json) · [完整性审计](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)

限制：SAM2输出是模型伪参照，不是人工像素GT，不能称为已证明教师上界。 SportsMOT采用CROSS_TRACKING_DETECTOR_TRANSFER。Dance val25及Sports val45均有历史暴露，零本轮val调参。 teacher GT prompts include full training-video chunks; student loss excludes calibration tails, but teacher prompt/image processing may cross those training-tail boundaries; calibration is not independent of teacher label generation. S27 reused Dance seed13 retains historical S26 non-strict calibration; new SAM2 and seeds37/73 use STRICT_HIGH_EMIT. fresh semantic reviews have been completed via read-only subagents (`EXPERIMENT_AUDIT`: `PASS` provisional; `CLAIMS_FROM_RESULTS`: `claim_supported: no` provisional); independent experiment reproduction remains `NOT_RUN`.

数据盘原始产物 `/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_20261210`。下一步：Review existing A1 failure (`projected_mask_stage_b_hours = 3.0189h > 3.000h`, 4/5 quality checks passed) and semantic audits (`EXPERIMENT_AUDIT.md` / `CLAIMS_FROM_RESULTS.md`) to decide whether to close the route or authorize an explicitly revised v2 protocol; no additional GPU work under v1, no automatic commit/push or upload to CodaBench.
