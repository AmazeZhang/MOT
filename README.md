# MOT 毕业设计研究

当前任务是 **S22（方案 X 第 1 轮）：`ViT-VDA` 邻居感知遮挡可见性解耦与时空关联协同**（依托 S21 冻结选定的 `YOLOX_MOT17CH_TRAIN32_CLEAN` 洁净检测底座，开展等参数 ViT 时序基线对照与遮挡解耦消融）。此前 **S21** 已顺利完成并获审计 `PASS`（`FOUNDATION_GATE_MET`：`MOT17CH` 底座 `dev8 DetA@0.30 = 76.493`，拥挤 `69.974`，`train32` 与 `dev8` 缓存已全面导出）。服务器执行状态与停止点见 [当前交接](docs/a2a/LATEST.md)，设计见 [S22 任务书](docs/a2a/S22_SCHEME_X_VIT_VDA_TASK.md)。

最近已回传的是 **S21 洁净 `YOLOX-X` 底座第二轮**（总墙钟 `6.962h / 34.032 GPUh`，审计 `PASS`）：开启原生 `Byte@0.60` 将 `newborn_after_gap` 降低 `32.3%`，但纯运动 `OC-SORT` 整体仍仅 `43.168 HOTA / 25.915 AssA`，`71.4%` 的 IDSW 伴随 `IoU>=0.30` 高交叠、直指方案 X 的特征/几何解耦切入点。[S21 权威报告](reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md) · [S20 报告](reports/baselines/s20_clean_yolox_foundation_20261207/README.md) · [S19 报告](reports/feasibility/s19_converged_warm_motip_20261205/README.md)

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
| 待研究端裁决的备选 | **已激活 S22 主线：方案 X（[调研](docs/research/s22_arch_e2e_vit_dit_survey_20261207.md) / `2B` 架构级升级，ViT 遮挡解耦 + 时空关联）** · 备选候补：**候补 1（强洁净关联基座 + `2B/2A` 轻量机制）**、**候补 2（方案 Y：`DEIMv2-DINOv3` 全端到端）**、**候补 3（方案 Z：`Consistency-DiT`）** · 原 [Route A](docs/research/route_a_history_conflict_handoff_20261201.md) 随 S19 止步 · [Route B](docs/research/route_b_identity_recovery_handoff_20261201.md) 保留为条件备选 |
| 服务器环境、数据和目录 | [服务器配置指南](服务器环境配置指南.md) · [项目目录约定](docs/project_structure.md) · [来源与划分清单](manifests/README.md) |

数据、权重和大型原始输出放在数据盘。Git 保留代码、配置、来源哈希和可核验的小型报告。

## 历史阅读入口

- [G1/G2 与 P1 阶段快照](docs/current_status_20261113.md) · [早期实验手册](docs/experiment_handbook/00_overview.md) · [P1 停止后的路线建议](docs/research_route_proposal_20261113.md)
- [R1/R2 与 E0–E5 复盘](docs/experiment_review_20261119.md) · [S01–S04 复盘](docs/research_status_review_20261123.md) · [S05–S07 收束](docs/research_status_review_20261125.md)
- [S08–S13 CAMELTrack 复核](docs/research_status_review_20261130.md) · [S14 恢复复盘](docs/s14_research_review_20261130.md) · [S15–S17 结果](reports/README.md#近期权威报告)
- [早期 Flow Matching 调研](调研/FlowMatching_深入调研_2026-11-03/FlowMatching_MOT_批判性调研报告.md) · [方向评估](调研/研究方向发散_2026-11-20/方向评估与最小验证方案.md) · [在线 MOT 文献、数据与指标调研](docs/research/mot_literature_datasets_methods_metrics_20261201.md) · [S22 架构级方案 X/Y/Z 调研](docs/research/s22_arch_e2e_vit_dit_survey_20261207.md)
