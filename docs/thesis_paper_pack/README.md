# 硕士论文与小论文核心成果收敛汇总包（`docs/thesis_paper_pack/`）

- **收敛日期**：2026-12-15（完整覆盖 **Phase 1 `S21–S34`** + **Phase 2A `S35–S38`** + **Phase 2B `S39 / S39-rev2`** 全部已审计实验）
- **定位目标**：将全课题已经完整闭环、零数据泄漏、100% Apache 2.0/MIT 开放可复现的双范式科研成果、核心数学公式、主实验/消融/跨范式/机理指标表、全套 10 张 300-DPI 高清论文图与双阶段冷备下载规范一次性冻结收拢，确保**优秀硕士学位论文 + 两篇互补小论文（轻量实时 TBD + 开放基础模型 `Amodal-ST-SAM`）**随时可以直接动笔成稿。
- **数据诚实承诺**：本目录所有数字均直接核对自仓库已归档原始 CSV / 官方 TrackEval 报告包与官方 CodaBench 回执截图，**零推测补填、零事后调参、所有边界与受控负结果透明披露**。

---

## 一、目录导航

| 文件 | 核心内容 | 写作/执行用途 |
|---|---|---|
| [01_method_and_architecture.md](01_method_and_architecture.md) | Phase 1 `B2_PAFPN_RT` 完整方法原理、精确网络层与维度、`+129` 参数对照证明与 `STRICT_HIGH_EMIT` 标定流程（Phase 2 `Amodal-ST-SAM` 架构与代码见 `scripts/s36_*.py`、`scripts/s37_*.py` 与 S36/S37 报告） | 直接用于**第 3 章方法节** / Phase 1 小论文 **Section III** |
| [02_master_metrics_and_tables.md](02_master_metrics_and_tables.md) | 全部 **12 张可发表级核心实验表格**（Phase 1 表 1–7 + Phase 2A 表 8–11 + Phase 2B 表 12：`SAM 3.1 Object Multiplex` 开放词稀疏 vs 密集边界与 `12K M3` 跨基础模型零样本 `24/24` 全胜迁移） | 直接用于**第 3–5 章实验节** / 小论文 **Experiments** |
| [03_figures_and_story_guide.md](03_figures_and_story_guide.md) | 论文插图蓝图 + **全部 10 张已落地 300-DPI 高清图清单与图注模板**（Phase 1 6 张 + Phase 2 4 张，含 `fig7_v2 / fig8_v2` 口径修正说明） | 直接插图与撰写图注 |
| [04_missing_gaps_and_server_supplement_list.md](04_missing_gaps_and_server_supplement_list.md) | 历史 Phase 1 缺口清单（P0/P1 项均已由 S34 与 Phase 2 S36–S38 闭环补齐，仅保留历史留档） | 溯源参考 |
| [05_server_backup_specification.md](05_server_backup_specification.md) | **Phase 1 (`S26–S34`) + Phase 2 (`S35–S38`) 双阶段服务器冷备包规范、SHA-256 与一键 `rsync` 下载校验命令** | 本地二次冷备份 |
| [tables_master.csv](tables_master.csv) | Phase 1 机读主表（Phase 2 全精度机读 CSV 位于 `reports/feasibility/s36_rev2_*/`, `s37_*/`, `s38_*/`） | 自动制图与 LaTeX 表格生成 |

---

## 二、论文核心叙事定位（双范式优硕完整架构）

### 1. 硕士学位论文 6 章蓝图（Phase 1 + Phase 2 双主线闭环）
- **第 1 章 绪论**：密集遮挡与同质外观场景（群舞、球类对抗、动态行人）下多目标跟踪的核心痛点——外挂 ReID 计算重、无区分全框特征在遮挡期发生表观污染、轻量框级跟踪存在关联天花板，而视觉基础模型（SAM 2.1）虽具强大像素级连续性，却面临模态掩码缩水致非模态框 `DetA` 塌缩与长遮挡断轨两大瓶颈。
- **第 2 章 相关工作**：Tracking-by-Detection（SORT/ByteTrack/OC-SORT/Deep-OC-SORT/Hybrid-SORT）、端到端 Transformer 跟踪（MOTR/MOTRv2/MeMOTR/MOTIP/FDTA CVPR 2026）与视觉基础模型跟踪（SAM 2.1 / SAM2MOT / LiAM-SAM），详见 [mot_2022_2026_survey_and_novelty_audit_20261209.md](../research/mot_2022_2026_survey_and_novelty_audit_20261209.md)。
- **第 3 章 面向边缘实时部署的单通轻量显式空间可见性路由（Phase 1 · S21–S27, S32 Part 1, S34）**：
  - 提出 **`B2_PAFPN_RT`**（`356,482` 参数、`145 MFLOPs`、`19.40 FPS`、`0.755 GiB` 显存）：复用单次前向 `PAFPN 7×7×256` RoI 特征，以仅 `+129` 参数的显式空间可见性头 + 质量加权时序记忆全方位 Pareto 反超 `86M` 外挂 `ViT-B/16`；
  - 在 **DanceTrack（`val25 59.61 ± 0.58` / 官方盲测 `test35 61.80`）**、**SportsMOT（`val45 59.58 ± 0.50`）**、**MOT17-val-half（`62.71 ± 0.14`）** 实现三基准全正增益且呈单调物理梯度；同时诚实揭示其在 SportsMOT 排球俯拍场景下因 `y2` 透视假设导致的负增益边界（`-0.84`）。
- **第 4 章 轻量路由的机理边界与跨范式受控证伪分析（S28–S31, S33）**：
  - 系统实证五类扩展路线（冻结特征接 18.6M MOTIP 过拟合、联合端到端无条件残差膨胀、SAM 2.1 像素剪影蒸馏导致“离线 `AUROC 0.668→0.961` 但闭环反跌”的指标解离、事后局部 SAM 2.1 外挂边际阈值漂移 `2–4×`），从第一性原理引出第 5 章“原生分割记忆 + 非模态框精修 + 有界时空身份纠错”的范式跃迁。
- **第 5 章 面向高上限密集遮挡的原生非模态分割跟踪与有界时空纠错（Phase 2 · `Amodal-ST-SAM` · S35–S38）**：
  - **100% Apache 2.0/MIT 开放技术栈**（零 Meta 受限权重、零启发式 DINOv2）：以持久传播 `SAM 2.1 Large`（`A0`）为像素级时空骨架，提出两项核心创新：① **仅 `12,292` 参数的零透视假设遮挡感知模态-非模态框精修头 `M3`（`A2`，严格 `0` 帧在线）**；② **`478,338` 参数有界滑窗（`W <= 60f`、`0` 误差因果截断）时空身份纠错网络 `ST-IDC`（`A4/A5`）**；
  - **DanceTrack（同冻结 `train40 YOLOX-X` 跨范式实证）**：3 种子 `val25` 从 `A0 (64.06)` → `A2 (66.97 ± 0.01, 25/25 胜)` → `A3/A4/A5 (68.37–68.52, A4 最优 IDF1 72.29)`；**官方盲测 `test35`** 达 **`A2 在线 72.8 (DetA 83.8 / AssA 63.4 / MOTA 91.7)`** 与 **`A5 73.5 (DetA 83.6 / AssA 64.7 / MOTA 91.7 / IDF1 76.7)`**，同底座净超 Phase 1 **`+11.7` HOTA**、四项指标超越 CVPR 2026 `FDTA (train-only 71.7)`；
  - **SportsMOT `val45`（100% 竞赛规范干净 `Objects365+COCO -> SportsMOT train45` `D-FINE-X`）**：3 种子从 `SP_A0 (72.20)` → **零样本直接套用 DanceTrack `YOLOX-X` 训出的 `12K M3` 暴涨 `+4.88` 至 `77.08`（`45/45` 全胜，同时证明跨检测器 + 跨领域普适性）** → 域内 `SP_A2 (77.32 ± 0.01)` **排球暴涨 `+5.62` 至 `80.18` 彻底治愈第 3 章短板** → **`SP_A4 ST-IDC` 达 `78.63 ± 0.04`（`DetA 85.10 / AssA 72.69 / IDF1 82.98 / MOTA 92.93`，3/3 种子全三类稳定击败运动学对照 `SP_A3 +0.56 HOTA / +1.03 AssA / +1.12 IDF1`）**；
  - **受控边界消融（S35 / S37 A1 / S38 B）与 Phase 2B 基础模型跨代扩展（S39 / S39-rev2）**：清晰交代启发式 `DINOv2` 失效、短预算 `D-FINE-X` DanceTrack 对决负门与 `S38` 6 档 `TMS+CoI` 记忆/重提示消融边界；进一步引入 Meta `SAM 3.1 Object Multiplex`（独立标注 Meta 许可与 `hotstart_delay=15`）完成基础模型代际扩展验证：通过无损旧帧 CPU 状态卸载将 40 人密集场景压至 `12.285 GiB`，实证开放词 `"person"` 虽在稀疏段 `dt0024` 达 `86.77 -> 91.42`，但在密集 `motion_dev8` 上因缺乏检测器耦合出生控制产生 `43K–54K FP` 而塌缩至 `31.99`（反证 Phase 2A 检测耦合架构高出 `+24.83` 分的结构优势），同时证明冻结 `SAM 2.1` `12K M3` 跨基础模型零样本迁移在 `8` 段 × `3` 阈值（**`24/24` = 100%**）全胜（`+3.07 ~ +3.53 HOTA / +5.40 ~ +6.26 DetA`）。
- **第 6 章 总结与展望**：总结“边缘轻量实时（`19.4 FPS / 0.75G`）”与“云端高上限非模态分割（`11.8 FPS / 2.17G`, `73.5 test35 / 78.63 SportsMOT`）”双档互补范式及后续展望。

### 2. 小论文投稿定位（可拆两篇高把握独立论文）
- **小论文 A（轻量实时线 · Phase 1）**：*Single-Pass Real-Time Multi-Object Tracking via Neighborhood-Conditioned Structural Visibility Routing* — 推荐 `IEEE TCSVT` / `WACV` / `Pattern Recognition` / `IEEE SPL`。
- **小论文 B（高上限基础模型线 · Phase 2）**：*Amodal-ST-SAM: Occlusion-Aware Modal-to-Amodal Box Refinement and Bounded Spatio-Temporal Identity Correction for Open-Access SAM 2.1 Multi-Object Tracking* — 突出 **12K `M3` 跨检测器/跨领域零样本 `+4.88` 普适性 + DanceTrack 盲测 `73.5`（超 `FDTA`）+ SportsMOT `78.63` + 严格 `0` 误差有界因果 + `TMS+CoI` 记忆机理边界**，可冲刺 `ACM MM` / `AAAI` / `ECCV` / `CVPR` / `IEEE TIP` / `IEEE TCSVT`。

---

## 三、学术诚信与必须保留的透明披露清单

撰写论文时必须主动声明以下事实边界（极大提升审稿人信任度）：
1. **DanceTrack `test35` 口径**：Phase 1 `B0/B1/B2` 已获官方 CodaBench `HOTA`（`56.60 / 60.00 / 61.80`，分项为 `PENDING_USER_DETAILS`）；Phase 2 `S36-rev2` `A0/A2/A5` 已获全部五项官方盲测分（`69.6 / 72.8 / 73.5`）；`A3_KIN_LINK_CTRL` 未单独提交 CodaBench，且 `val25` 上 `A3` 解释了 `A2→A5` HOTA 增益主体（`ST-IDC` 在 DanceTrack 上主要提升 `IDF1/IDSW`，在 SportsMOT 上则全项稳定击败 `A3`）。
2. **`SportsMOT` 两阶段检测器差异**：Phase 1 (`S30 v2`) 使用 DanceTrack/MOT17 迁移检测器（`CROSS_TRACKING_DETECTOR_TRANSFER`）；Phase 2 (`S37`) 使用纯 `Objects365+COCO -> SportsMOT train45` 精调 `D-FINE-X`（100% 符合 SportsMOT 规则、零外部 MOT 数据），两者跨阶段对比需显式注明检测底座差异。
3. **`MOT17` 切分与权重边界**：S32 Part 1 评测范围为标准 `MOT17-val-half`（7 段 FRCNN / `2,659` 帧），主结论严格以零泄漏 `bytetrack_ablation.pth.tar` 域内 3 种子为准。
4. **S34 `seed 13` 标定已统一**：S34 Part 1B 已完成零重训统一 `STRICT_HIGH_EMIT` 口径（`59.607 ± 0.583` vs `57.064 ± 0.115`），历史脚注已彻底消除。
5. **Phase 2B `SAM 3.1` 许可、因果与范围边界**：`S39 / S39-rev2` 使用受限 Meta 许可权重（`Meta_SAM_License_User_Approved_Gated_Weights`），且原生 `SAM 3.1 Object Multiplex` 含 `15` 帧确认缓冲（`hotstart_delay=15, recondition_every_nth_frame=16`），与 100% Apache 2.0/MIT 的 Phase 2A 主线严格隔离；`S39-rev2` 仅在 `motion_dev8` 完成了开放词 `text_prompt="person"` 校准并按门控干净止损（未触碰 `val25/test35`），结论不外推至检测框条件提示的 `SAM 3.1`。
6. **非独立重跑声明**：全部报告（S21–S39-rev2）审计均已完成原始 TrackEval CSV 逐单元格 `0.0` 误差核对与 SHA-256 验签，但 `independent_reproduction` 均为 `NOT_RUN`。
