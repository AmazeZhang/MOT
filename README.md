# MOT 毕业设计研究

当前任务是 **S29（方向 A 过夜主战：全联合端到端 `MOTIP + 零初始化解耦遮挡可见性适配器 VDA-Adapter`，`DESIGN_READY_NOT_RUN`）**：在轻量实时主线封板后（`B2_PAFPN_RT` 官方 `test35 61.80` / `val25 59.61 @ 19.40 FPS`，且 S28 实证冻结 `PAFPN + MOTIP` 上限止于 `58.97`），**S29** 基于本机已验证的 `MOTIP@ffc0e905` 与官方 `train40`-only 权重（`val25 = 64.520`），将邻域条件空间可见性掩码以零初始化外观残差适配器（`VDA-Adapter`，`<=3%` 参数，零坐标缩放）接入 Deformable-DETR 多尺度编码器特征图，6 卡 `bf16` 全联合端到端对等微调 `E2E_MOTIP_BASE_FT` vs `E2E_MOTIP_VDA_FT`，冲击 `val25 66+` / 官方 `test35 70+` 第一梯队。[当前交接](docs/a2a/LATEST.md) · [S29 任务书](docs/a2a/S29_E2E_MOTIP_VDA_ADAPTER_TRAIN40_TASK.md) · [官方 test35 阶段成果](docs/milestones/dancetrack_test35_codabench_20261209.md) · [备份方案](docs/backup_archive_plan_20261208.md)
- **阶段一封板成果（轻量实时 TbD）**：同冻结 `train40 YOLOX-X 800×1440`（`DetA = 82.595`）下，仅 `356K` 关联参数的 **`B2_PAFPN_RT`** 在 `val25` 3 种子达 **`59.607 ± 0.583 HOTA / 44.345 AssA @ 19.40 FPS / 0.755 GiB`**（`+2.544` vs `B1_PAFPN_RT`、`+5.061` vs `B0_OCSORT`），在**官方 DanceTrack `test35` CodaBench 盲测（`seed 73`）达 `61.80` HOTA**（`B0 56.60 → B1 60.00 → B2 61.80`，`+5.20` vs `B0`、`+1.80` vs 等参 `B1`），且全面反超同底座 86M 外挂 `ViT-B/16`（`59.371 @ 16.62 FPS`）与 18.6M 冻结 `PAFPN MOTIP`（`58.969 @ 16.95 FPS`）。

历史基建与阶段成果：[S28 报告](reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md) · [S27 报告](reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md) · [S26 报告](reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md) · [S25 报告](reports/feasibility/s25_deim_vda_motip_e2e_20261208/README.md) · [S24 报告](reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md) · [S23 报告](reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) · [S22b 报告](reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) · [S21 报告](reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)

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
| 待研究端裁决的备选 | **已激活 S29（方向 A 过夜：全联合端到端 `MOTIP + VDA-Adapter` 冲击 `val25 66+` / `test35 70+`）** · 阶段一已封板（`B2_PAFPN_RT` `test35 61.80` / `val25 59.61 @ 19.40 FPS` + 四范式横评） · 方向 B 储备：**`SAM2` 像素级掩码抗遮挡 + 跨范式蒸馏反哺轻量版** · 机理增强储备：**`PersonPath22` 真实可见框验证** |
| 服务器环境、数据和目录 | [服务器配置指南](服务器环境配置指南.md) · [项目目录约定](docs/project_structure.md) · [来源与划分清单](manifests/README.md) |

数据、权重和大型原始输出放在数据盘。Git 保留代码、配置、来源哈希和可核验的小型报告。

## 历史阅读入口

- [G1/G2 与 P1 阶段快照](docs/current_status_20261113.md) · [早期实验手册](docs/experiment_handbook/00_overview.md) · [P1 停止后的路线建议](docs/research_route_proposal_20261113.md)
- [R1/R2 与 E0–E5 复盘](docs/experiment_review_20261119.md) · [S01–S04 复盘](docs/research_status_review_20261123.md) · [S05–S07 收束](docs/research_status_review_20261125.md)
- [S08–S13 CAMELTrack 复核](docs/research_status_review_20261130.md) · [S14 恢复复盘](docs/s14_research_review_20261130.md) · [S15–S17 结果](reports/README.md#近期权威报告)
- [早期 Flow Matching 调研](调研/FlowMatching_深入调研_2026-11-03/FlowMatching_MOT_批判性调研报告.md) · [方向评估](调研/研究方向发散_2026-11-20/方向评估与最小验证方案.md) · [在线 MOT 文献、数据与指标调研](docs/research/mot_literature_datasets_methods_metrics_20261201.md) · [S22 架构级方案 X/Y/Z 调研](docs/research/s22_arch_e2e_vit_dit_survey_20261207.md)
