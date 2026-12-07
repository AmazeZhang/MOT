# MOT 毕业设计研究

当前任务是 **S22b（方案 X 第 2 轮收官修复）：`ImageNet-1K ViT-B/16` + 校准解耦 `VDA`**（修复 S22 暴露的四项代码与表征错配，验证方案 X 能否相对最强静态/等参数基线稳定打正并决定晋级 `S23` 还是止损转向）。此前 **S22**（`1.216h / 3.607 GPUh`，审计 `WARN`）因 `DINOv2` 遭拒退回单类 `PAFPN` 且未校准 `row_null` 打分与无条件偏移，完整组 `X=40.962` 未过门（`B1a=44.453`），但掩码组 `B2=43.281` 仍稳定赢过等参数学习对照 `B1=40.201`（`+3.080 HOTA / +3.328 AssA`，`7/8` 胜出）。服务器执行状态与停止点见 [当前交接](docs/a2a/LATEST.md)，设计见 [S22b 任务书](docs/a2a/S22B_SCHEME_X_VIT_VDA_V2_TASK.md)。

最新回传的 **S22b** 在复用 dev8 上只有 B2 通过晋级门，完整组 X 未通过。研究端待冻结以 B2 为候选的 S23 确认协议。两轮均使用 S21 的洁净 `YOLOX_MOT17CH_TRAIN32_CLEAN` 检测底座。[S22b 报告](reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) · [S22 报告](reports/feasibility/s22_scheme_x_vit_vda_20261207/README.md) · [S21 报告](reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)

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
| 待研究端裁决的备选 | **已激活 S22b 收官修复：方案 X v2（[调研](docs/research/s22_arch_e2e_vit_dit_survey_20261207.md) / `2012 ImageNet-1K ViT-B/16` + 校准 `VDA`）** · 若 S22b 未过门则立即止损并切换：**候补 1（强洁净关联基座 + `2B/2A` 轻量机制）**、**候补 2（方案 Y：`DEIM / FDTA / LA-MOTR`）**、**候补 3（方案 Z：`Consistency-DiT`）** · 原 [Route A](docs/research/route_a_history_conflict_handoff_20261201.md) 随 S19 止步 · [Route B](docs/research/route_b_identity_recovery_handoff_20261201.md) 保留为条件备选 |
| 服务器环境、数据和目录 | [服务器配置指南](服务器环境配置指南.md) · [项目目录约定](docs/project_structure.md) · [来源与划分清单](manifests/README.md) |

数据、权重和大型原始输出放在数据盘。Git 保留代码、配置、来源哈希和可核验的小型报告。

## 历史阅读入口

- [G1/G2 与 P1 阶段快照](docs/current_status_20261113.md) · [早期实验手册](docs/experiment_handbook/00_overview.md) · [P1 停止后的路线建议](docs/research_route_proposal_20261113.md)
- [R1/R2 与 E0–E5 复盘](docs/experiment_review_20261119.md) · [S01–S04 复盘](docs/research_status_review_20261123.md) · [S05–S07 收束](docs/research_status_review_20261125.md)
- [S08–S13 CAMELTrack 复核](docs/research_status_review_20261130.md) · [S14 恢复复盘](docs/s14_research_review_20261130.md) · [S15–S17 结果](reports/README.md#近期权威报告)
- [早期 Flow Matching 调研](调研/FlowMatching_深入调研_2026-11-03/FlowMatching_MOT_批判性调研报告.md) · [方向评估](调研/研究方向发散_2026-11-20/方向评估与最小验证方案.md) · [在线 MOT 文献、数据与指标调研](docs/research/mot_literature_datasets_methods_metrics_20261201.md) · [S22 架构级方案 X/Y/Z 调研](docs/research/s22_arch_e2e_vit_dit_survey_20261207.md)
