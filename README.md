# MOT 毕业设计研究

当前任务是 **S25（路线 A 第 1 轮：`DEIM-VDA-MOTIP` 端到端实时 SOTA 冲击 + Stage A0 二次备份，`DESIGN_READY_NOT_RUN`）**：在 **S24**（`4.435h / 17.544 GPUh`）完成 TbD 体系全面收官（`DanceTrack val25 STRICT_HIGH_EMIT` `B2=58.374 HOTA`、相对配对 `B1 +2.845 HOTA / +3.967 AssA`，9 份 `test35` ZIP 验毕，`SportsMOT` 迁移与域内复训 3/3 种子全正）后，先在 Stage A0 纯 CPU 只读打包 S21–S24 核心资产做二次备份，再启动 **路线 A**：以 COCO 预训练开源 `DEIM (D-FINE-L)` 在完整官方 `DanceTrack train40` 建立强实时检测骨干，将 `B2` 邻域空间可见性掩码直接注入单次前向 `DEIM` 编码特征 `RoIAlign` 与 `MOTIP` ID 解码器（免逐框 ViT 裁剪），在完整 `val25` 冲击 `70+` 实时端到端梯队。[当前交接](docs/a2a/LATEST.md) · [S25 任务书](docs/a2a/S25_DEIM_VDA_MOTIP_E2E_TASK.md) · [备份方案](docs/backup_archive_plan_20261208.md)

历史基建与 TbD 主线成果：[S24 报告](reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md) · [S23 报告](reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) · [S23 复核](docs/s23_research_review_20261208.md) · [S22b 报告](reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) · [S21 报告](reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)

## 科研目标与实验边界

- 完成具备硕士论文工作量的方法创新，在最强可比基线上取得可复现的 HOTA、AssA、IDF1 增益。开发门通过后用 seeds `13/37/73` 和 DanceTrack 完整 `val/test` 确认，结合消融和机制证据，按研究需要扩展至 SportsMOT 或 MOT17。
- 每条路线预先写明论文命题、闭环晋级门和最多 1–2 轮的止损点。开发阶段沿用 [AGENTS.md](AGENTS.md) 的校准基线与已证伪变体清单。
- 物理 GPU 0 保留给桌面，GPU 5 处于隔离状态。CUDA 作业按 [GPU 安全规则](AGENTS.md#gpu-safety-policy) 核对分配和 UUID 映射。[GPU5 事故记录](docs/incidents/GPU5_PCIE_LINK_LOSS_20261201.md)

## 执行、证据与备选

| 要找什么 | 入口 |
| --- | --- |
| 当前任务、执行状态和停止点 | [A2A 当前交接](docs/a2a/LATEST.md) |
| 怎样下发任务、怎样交付证据 | [任务规范](docs/experiment_task_contract.md) · [任务模板](docs/templates/server_experiment_task.md) · [报告规范](docs/experiment_reporting.md) · [报告包模板](docs/templates/report_bundle/README.md) |
| 已有结果、审计和逐阶段记录 | [报告索引](reports/README.md) · [进展日志](docs/progress_log.md) · [创新主张台账](docs/research_governance/innovation_registry.md) |
| 待研究端裁决的备选 | **已激活 S25（路线 A：`DEIM-VDA-MOTIP` 端到端实时 SOTA 冲击 + S21–S24 二次备份）** · 组合后手：**路线 B（`train40 YOLOX` + 共享特征提速）** · 机理增强：**`PersonPath22` 真实可见框验证** · 已收官归档 TbD 主线（S21–S24）与放弃 `X_OUR_FULL` 偏移头 · 原 [Route A](docs/research/route_a_history_conflict_handoff_20261201.md) 随 S19 止步 · [Route B](docs/research/route_b_identity_recovery_handoff_20261201.md) 保留为条件备选 |
| 服务器环境、数据和目录 | [服务器配置指南](服务器环境配置指南.md) · [项目目录约定](docs/project_structure.md) · [来源与划分清单](manifests/README.md) |

数据、权重和大型原始输出放在数据盘。Git 保留代码、配置、来源哈希和可核验的小型报告。

## 历史阅读入口

- [G1/G2 与 P1 阶段快照](docs/current_status_20261113.md) · [早期实验手册](docs/experiment_handbook/00_overview.md) · [P1 停止后的路线建议](docs/research_route_proposal_20261113.md)
- [R1/R2 与 E0–E5 复盘](docs/experiment_review_20261119.md) · [S01–S04 复盘](docs/research_status_review_20261123.md) · [S05–S07 收束](docs/research_status_review_20261125.md)
- [S08–S13 CAMELTrack 复核](docs/research_status_review_20261130.md) · [S14 恢复复盘](docs/s14_research_review_20261130.md) · [S15–S17 结果](reports/README.md#近期权威报告)
- [早期 Flow Matching 调研](调研/FlowMatching_深入调研_2026-11-03/FlowMatching_MOT_批判性调研报告.md) · [方向评估](调研/研究方向发散_2026-11-20/方向评估与最小验证方案.md) · [在线 MOT 文献、数据与指标调研](docs/research/mot_literature_datasets_methods_metrics_20261201.md) · [S22 架构级方案 X/Y/Z 调研](docs/research/s22_arch_e2e_vit_dit_survey_20261207.md)
