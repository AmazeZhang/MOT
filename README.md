# MOT 毕业设计研究

当前任务是 **S26（路线 B + 端到端融合：`train40` 满血 `YOLOX-X 800×1440` + 实时共享特征 `B2` + `YOLOX-VDA-MOTIP`，`DESIGN_READY_NOT_RUN`）**：此前 **S25** 完成了 S21–S24 核心资产纯 CPU 二次备份（`685.7 MiB` 核心包 + `2.23 GiB` 扩展包全验通过），同时实证 `DEIM D-FINE-L 640×640` 在密集 `val25` 仅达 `DetA 78.582 < 79.5`（`FN 30,678`），按硬门及时止损。**S26** 将已验证的 `S21 YOLOX-X 800×1440` 升级至完整官方 `DanceTrack train40`（零 `val25/test35` 重叠），在同一强检测底座上并行评测 **实时共享 `PAFPN` 特征 `B2`**、**端到端 `YOLOX-VDA-MOTIP` ID 解码器** 与 **满血 `train40 ViT-B/16 B2`**，实测完整精度—FPS—显存前沿。[当前交接](docs/a2a/LATEST.md) · [S26 任务书](docs/a2a/S26_YOLOX_TRAIN40_REALTIME_AND_MOTIP_TASK.md) · [备份方案](docs/backup_archive_plan_20261208.md)

历史基建与阶段成果：[S25 报告](reports/feasibility/s25_deim_vda_motip_e2e_20261208/README.md) · [S24 报告](reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md) · [S23 报告](reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) · [S22b 报告](reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) · [S21 报告](reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)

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
| 待研究端裁决的备选 | **已激活 S26（路线 B + 端到端融合：`train40 YOLOX-X 800×1440` + 共享特征实时 `B2` + `YOLOX-VDA-MOTIP` + `train40 ViT` 上界）** · S25 `DEIM 640` 在检测门止损关闭 · 机理增强储备：**`PersonPath22` 真实可见框验证** · 已收官归档 TbD 主线（S21–S24，二次备份已验毕）与放弃 `X_OUR_FULL` 偏移头 |
| 服务器环境、数据和目录 | [服务器配置指南](服务器环境配置指南.md) · [项目目录约定](docs/project_structure.md) · [来源与划分清单](manifests/README.md) |

数据、权重和大型原始输出放在数据盘。Git 保留代码、配置、来源哈希和可核验的小型报告。

## 历史阅读入口

- [G1/G2 与 P1 阶段快照](docs/current_status_20261113.md) · [早期实验手册](docs/experiment_handbook/00_overview.md) · [P1 停止后的路线建议](docs/research_route_proposal_20261113.md)
- [R1/R2 与 E0–E5 复盘](docs/experiment_review_20261119.md) · [S01–S04 复盘](docs/research_status_review_20261123.md) · [S05–S07 收束](docs/research_status_review_20261125.md)
- [S08–S13 CAMELTrack 复核](docs/research_status_review_20261130.md) · [S14 恢复复盘](docs/s14_research_review_20261130.md) · [S15–S17 结果](reports/README.md#近期权威报告)
- [早期 Flow Matching 调研](调研/FlowMatching_深入调研_2026-11-03/FlowMatching_MOT_批判性调研报告.md) · [方向评估](调研/研究方向发散_2026-11-20/方向评估与最小验证方案.md) · [在线 MOT 文献、数据与指标调研](docs/research/mot_literature_datasets_methods_metrics_20261201.md) · [S22 架构级方案 X/Y/Z 调研](docs/research/s22_arch_e2e_vit_dit_survey_20261207.md)
