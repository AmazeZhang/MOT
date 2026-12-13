<!-- S35_REV2B_RUNTIME_HANDOFF -->
S35-rev2b `STOPPED_AT_STAGE_B_GATE`（`2026-12-13` · 审计 `PASS` · 主张 `NEGATIVE_STAGE_B_GATE_CLOSE_SAM21_YOLOX_ROUTE / PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET` · `Round 2 / 2 终局`）：Stage A0（`t_pos` 297 步 `0.0` mask/ptr 误差 + `M2` 闭合双射 3 组单测）与 Stage A1（`dancetrack0020` GPU 1：`S0 = 52.025`, `S1 = 53.459 >= 52.0`, `S1_M3_ONLINE = 61.195 >= 58.0`, `S2 = 53.793` [2 swap + 2 stitch, `m2_deleted=0`], `8.275 <= 18.0 GiB`, 投影 `0.731h <= 1.5h`）全过并解锁 Stage B；Stage B 在零重叠 `cal6` 锁定 `S0_td050_tn030 / S1_nu055_r055 / S2_ds005_st045`、在互斥 `motion_train32` 重训 `12,292` 参数 M3（`occ_giou_loss 0.2254 -> 0.1460`），在 `motion_dev8`（8 段 / `7,565` 帧）完成 6 臂消融：**`S0_SAM2_NATIVE_BASE = 56.443 (+6.602 vs v1 S0, 45.098 AssA, 618 IDSW)`**、**`S1_CA_MEM_ONLINE = 54.743 (-1.700 vs S0, 1822 IDSW)`**、**`S1_M3_ONLINE = 60.206 (+3.763 vs S0 / +2.634 vs T2_TH040, 78.982 DetA / 46.048 AssA / 85.775 MOTA / 2515 IDSW)`**、**`S2_CA_BI_ISLAND = 53.794 (860 岛, 11 swap + 30 stitch = 41, m2_deleted=0, -0.948 vs S1)`**、**`S3_RULE_CTRL = 54.746`**、**`S3_CA_BI_AMODAL = 59.094 (-1.112 vs S1_M3)`**。因最佳臂 `60.206 < 66.0` 硬门槛，严守 `on_fail: STOP_BEFORE_VAL25_AND_CLOSE_SAM21_YOLOX_ROUTE` 在 Stage B 停机并正式关闭 `SAM 2.1 + YOLOX-X` 支线，盲测 `val25` 与 `test35`、`S35 v1/rev2` 及 `mot-det` 310 包 100% 未触碰；`155/155` 次受保护执行严格使用物理 GPU `{1,2,3,4,6,7}`（`0/5` 排除），总耗 `2.599h / 9.188 GPUh / 0.121 GiB`，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/README.md) · [实验审计](feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/CLAIMS_FROM_RESULTS.md)

<!-- S35_REV2_RUNTIME_HANDOFF -->
S35-rev2 `STOPPED_AT_STAGE_A1_GATE`（`2026-12-12` · 审计 `PASS` · 主张 `PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET` · `Round 2 / 2`）：Stage A0 与 `_batched_propagate_tracks` vs `sam.track_step` 数值等价单测全过（`297` 步 `max_pred_masks_abs_diff = 0.0`, logit diff `<= 9.09e-7`）；Stage A1 在物理 GPU 1 上对 `dancetrack0020` 验证核心修复 1–3 起效：**`S0_SAM2_NATIVE_BASE = 52.025 HOTA (+3.436 vs v1 A1, 44.403 AssA, 76 次持久 SAM2 重锁)`**、**`S1_CA_MEM_ONLINE = 53.459 HOTA (+1.742 vs v1 A1, 47.318 AssA, 62.012 IDF1, IDSW 910->357)`**、**`S2_CA_BI_ISLAND = 53.334 HOTA (89 评估岛, 1 swap + 2 stitch, IDSW 357->317)`**，显存 `<= 8.267 GiB`、投影 6 卡 `val25` `<= 0.683h`；但无 M3 模态框物理上限（`DetA ~ 60.8–61.6`）致 `max(S0, S1) = 53.459 < 56.0`，严守 `on_fail: STOP_AND_REPORT_DIAGNOSTIC` 在 Stage B/C/D 前止损停机，`val25/test35` 与 S35 v1 全量未触碰；`0.855h / 0.789 GPUh / 0.005 GiB`，GPU `0/5` 零触碰，`mot-det` `310` 包零改动，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/README.md) · [实验审计](feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/CLAIMS_FROM_RESULTS.md)

<!-- S35_RUNTIME_HANDOFF -->
S35 `STOPPED_AT_STAGE_B_GATE`（`2026-12-12` · 审计 `PASS` · 主张 `PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET`）：Stage A0/A1 通过（`dancetrack0020`: `S1 = 51.717 >= 50.0`, `VRAM = 4.421 GiB <= 18.0`, 投影 `val25 = 0.433h/arm <= 1.5h`）；Stage B 严格在 `train40[::8]` 标定、在互斥 `motion_train32` 拟合 `12,292` 参数 M3 MLP，并在 `motion_dev8`（8 段 / `7,565` 帧）完成 5 臂消融：**`S0_SAM2_NATIVE_BASE = 49.841 HOTA (69.802 DetA / 35.866 AssA / 627 IDSW)` → `S1_CA_MEM_ONLINE = 52.222 (+2.381 HOTA / +3.161 AssA / 9.05% 隔离 / 340 LOST 召回)` → `S2_CA_BI_ISLAND = 52.222 (0/761 置换，无条件对角偏置 F_ii=1.0 与 LOST 新生号 miss 致未生效)` → `S3_RULE_CTRL = 52.908 (+0.686 / 72.040 DetA)` → `S3_CA_BI_AMODAL = 57.066 (+7.225 vs S0 / +4.844 vs S1 / +4.158 vs Rule, 79.084 DetA / 86.293 MOTA / 1236 IDSW)`**。因未达 `>= 66.0 HOTA` 硬门槛，依协议 `on_fail: STOP_BEFORE_VAL25_AND_EXPORT_REPORT` 立即停机，未触碰盲测 `val25` 与 `test35`；`2.002h / 5.967 GPUh / 0.410 GiB`，GPU `0/5` 零触碰，`mot-det` `310` 包零改动，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s35_ca_bisam_native_sam21_mot_20261212/README.md) · [实验审计](feasibility/s35_ca_bisam_native_sam21_mot_20261212/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s35_ca_bisam_native_sam21_mot_20261212/CLAIMS_FROM_RESULTS.md)

<!-- S34_RUNTIME_HANDOFF -->
S34 `COMPLETED`（`2026-12-12` · 审计 `PASS` · 主张 `SUPPORTED_WITH_EXPLICIT_SCOPE_BOUNDARIES`）：论文收官证据补齐与 S26–S34 二次冷备全流程收官——① **Part 1A（`PAFPN_RT train40, val25, seed 73` `2×2` 与 $K\in\{1,3,5\}$ 消融）**：`B1 = 57.090533` → `QMEM_ONLY_K0 = 57.483345 (+0.393)` → `MASK_ONLY_K3 = 59.127724 (+2.037)` → `B2_K3 = 60.246217 (+3.156, DoD +0.726 HOTA)`，且 `K=1 (58.182) < K=3 (60.246) > K=5 (58.899)` 呈单峰；② **Part 1B（零重训 `seed 13 STRICT_HIGH_EMIT` 统一）**：`B1 = 56.937432`、`B2 = 59.472531` 与 S26/S27 完全一致，统一 3 种子均值仍为 `59.607 ± 0.583` vs `57.064 ± 0.115`；③ **Part 1C（精确 FLOPs/MACs 与 GPU 1 实测）**：`YOLOX-X = 790.27 GFLOPs`、`B2` 头仅 `145.07 MFLOPs`（端到端 `0.0184%`，较 `ViT 225.63 GFLOPs` 低 `1,555×`）、`FDTA = 907.99 GFLOPs`；`MOT17-11 = 17.657 FPS (0.756 GiB)`、`SportsMOT_c011 = 4.533 FPS (1.656 GiB, 94.6 框/帧迁移检测)`；④ **Part 1D（6 张 300-DPI 论文插图）**：总计 `6.40 MB <= 8.0 MB` 导出至 `docs/thesis_paper_pack/figures/`；⑤ **Part 2（二次冷备）**：`/media/imc/data/mot-data/backups/thesis_convergence_20261212/` 生成并校验核心包 `1.121 GiB`（1,508 文件）+ 辅助大权重包 `2.291 GiB`（5 文件），`tar -tzf / sha256sum -c` 全过；`1.542h / 4.827 GPUh / 3.560 GiB`，GPU `0/5` 零触碰，`mot-det` `310` 包零变更，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s34_thesis_paper_supplement_and_backup_20261212/README.md) · [实验审计](feasibility/s34_thesis_paper_supplement_and_backup_20261212/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s34_thesis_paper_supplement_and_backup_20261212/CLAIMS_FROM_RESULTS.md)

<!-- S33_RUNTIME_HANDOFF -->
S33 `COMPLETED_NEGATIVE_PRIMARY_GATES_NOT_MET / NO_PROMOTION`（`2026-12-12` · 审计 `WARN` · 主张 `PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`）：DanceTrack `val25`（25 段 / `25,508` 帧）双支线全部完成官方评分——**Part A（`B2_PAFPN_RT seed73`）**：`A0 = 60.246217 @ 19.124 FPS` vs `A1 = 60.120159`（`24.224%` SAM2）vs `A2_B2_VG_FSCA_SAM2L = 60.145807 @ 13.060 FPS / 4.463 GiB`（`22.754%` SAM2，净 `-0.100410 HOTA`，未过门）；**Part B1（`FDTA` 零泄漏审计=`CASE_1_CLEAN_DANCETRACK_VAL25`）**：`B0_FDTA_ORIG = 64.638019 @ 10.433 FPS`、`B1_FDTA_HUNGARIAN_CTRL = 64.918709 (+0.280690, -163 IDSW) @ 10.510 FPS`、`B2_FDTA_VG_HYGIENE = 63.094282`（`-1.543737`, `3244 IDSW`）、`B3_FDTA_VG_FSCA_SAM2L = 63.012350 @ 6.818 FPS`（`48.518%` SAM2），全部插件均未过门，条件 Pareto / `B3_CTRL` / `test35` `NOT_TRIGGERED`；`6.815h / 8.481 GPUh / 7.257 GiB`，GPU `0/5` 排除，`1,872` 单元格零误差，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/README.md) · [实验审计](feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/CLAIMS_FROM_RESULTS.md)

<!-- S32_RUNTIME_HANDOFF -->
S32 `PARTIAL_PART1_COMPLETED_PART2_BLOCKED`（`2026-12-11` · 审计 `WARN`：Part 1 `PASS` · Part 2 `BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）：Part 1 `MOT17-val-half`（7 段 FRCNN / `2,659` 帧，纯 `PolicyTracker STRICT_HIGH_EMIT`）全部 `14/14` 组官方评分完成——域内 3 种子 `B2_PAFPN_RT_INDOMAIN = 62.713 ± 0.143 HOTA / 65.929 AssA` 胜 `B1 = 62.322 ± 0.065`（**`3/3` 种子全正 `+0.391 HOTA / +0.735 AssA`**）并胜 `B0_OCSORT = 61.798`；迁移组 `B2_TRANSFER = 62.683` 胜 `B1 = 62.497`（`+0.185`），完成第 3 章 `DanceTrack (+2.544) + SportsMOT (+1.404) + MOT17 (+0.391)` 三基准满贯。Part 2 克隆 `TripleJoy/SAM2MOT`（`7bdae12`）与下载 `sam2.1_hiera_large.pt`（`2647878d...`）后确认上游 `0` 个 Python 文件（`Incoming`），按协议记 `BLOCKED_NOT_RUN`、`test35` `NOT_TRIGGERED`；`0.266h / 1.028 GPUh / 1.731 GiB`，GPU `0/5` 排除，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/README.md) · [实验审计](feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/CLAIMS_FROM_RESULTS.md)

<!-- S31_RUNTIME_HANDOFF -->
S31 `STOPPED_PARTIAL / NO_PROMOTION`（`2026-12-11` · 审计 `WARN` · 主张 `PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION` · **用户决定不补跑 MOT17，正式归档**）：Track1/2主门失败，Dance Hybrid `60.270590`（vs Y2 `+0.663263`），Sports Hybrid `−0.820730`；OCC两域机理共同门失败。MOT17在非有限Hybrid预测处停机，`0/26`官方评分（CPU取证定位帧298负面积/299 NaN，候选未安装未跑GPU）；原执行 `3.853813h / 14.168567 GPUh / 14.537 GiB`，GPU `0/5` 排除，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md) · [实验审计](feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/CLAIMS_FROM_RESULTS.md)

<!-- S30_V2_RUNTIME_HANDOFF -->
S30 v2 `COMPLETED_STAGE_E`（`2026-12-10` · 审计 `PASS` 暂定 · 决定 **`NO_PROMOTION / STOP_ROUTE`**）：SportsMOT `val45`（`CROSS_TRACKING_DETECTOR_TRANSFER`）主张 1 `FAIL`（`B2_SAM2_DISTILL` `58.944 ± 0.293` vs `B2_Y2` `59.575 ± 0.500`、排球 `66.735` vs `67.389 / B1 68.225`，`Δ vs Y2=[-0.155, -0.709, -1.098]`）；DanceTrack `val25` 主张 2 `NOT_MET`（`59.121 ± 0.141` vs `B2_Y2 59.607 ± 0.583`、`AssA 43.737 vs 44.345`，GPU 1 `19.261 FPS / 0.755 GiB`）；11 段离线可见性对齐 `PASS`（`L1 0.4626 -> 0.1142`、`AUROC 0.6676 -> 0.9605`），证明“高像素对齐与闭环关联解离”；零 GT `TEACHER_YOLOX_SAM2_REF` `30.346 HOTA @ 1.642 FPS / 5.114 GiB`；`test35` 未触发；`7.191h / 33.776 GPUh / ~0.64 GiB`，GPU `0/5` 排除，`independent_reproduction: NOT_RUN`。[权威报告](feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/README.md) · [实验审计](feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/CLAIMS_FROM_RESULTS.md)

<!-- S30_RUNTIME_HANDOFF -->
S30 STOPPED_PARTIAL（2026-12-10）：A0 与 A1 5 段掩码质量门（`unocc=0.4722`, `high=0.3102`, `contrast=-0.1620`, `y2_L1=0.5164`, `VRAM<=1.156 GiB`）通过，因 Stage B 掩码 6 卡推算 `3.0189h > 3.000h` 止损于 `A1_TEACHER_MASK_GATE_NOT_MET`（Stage B–D 均 `NOT_RUN`）；独立只读审计 `PASS`（暂定）、主张 `no`（`0.8489h / 0.7367 GPUh`，GPU `0/5` 排除）。[部分报告](feasibility/s30_sam2_pixel_visibility_distillation_20261210/README.md) · [审阅](feasibility/s30_sam2_pixel_visibility_distillation_20261210/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s30_sam2_pixel_visibility_distillation_20261210/CLAIMS_FROM_RESULTS.md)

<!-- S29_REVIEWED_HANDOFF -->
S29已完成并停止（2026-12-10）：数值门NOT_MET，主协议VDA仅+0.298 HOTA/+0.304 AssA，副协议反向；完整性WARN、主张no（同家族暂定）。9.174h/45.822GPUh。[权威报告](feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md) · [审阅](feasibility/s29_e2e_motip_vda_adapter_train40_20261209/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s29_e2e_motip_vda_adapter_train40_20261209/CLAIMS_FROM_RESULTS.md)

<!-- S29_FINAL_HANDOFF -->
S29 final：Stage E已完成并停止，数值晋级门=False；主协议VDA相对BASE ΔHOTA=+0.297773、ΔAssA=+0.303870。语义完整性与结论审阅待补。 [报告](feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)

<!-- S29_RUNNING_HANDOFF -->
S29 running：Stage A已通过，锁定4轮/6788步每臂，正在依次执行六卡BASE与VDA联合微调，之后自动双协议val25/画像/导出后停止。 [报告](feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)

<!-- S29_STAGE_A_HANDOFF -->
S29 Stage A工程子门通过，用户已确认按S29的0.50/0.50执行（2026-12-09）。官方同阈值基线评测进行中，随后自动衔接预算锁、双臂长训与Stage E导出。[工程报告](feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)

<!-- S28_RUNTIME_HANDOFF -->
## S28 运行交接（2026-12-09 · `COMPLETED` · 决定 `CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`）

S28 完成冻结 `PAFPN` + 轨迹列对齐 `MOTIP v2`（`use_aux_loss=True`, `G=4`, `24` 轮，`seed 13`）全流程：**`YOLOX_VDA_MOTIP_OUR_V2` 取得 `56.106 HOTA / 39.546 AssA / 55.627 IDF1 / 89.168 MOTA / 4104 IDSW @ 16.53 FPS (0.825 GiB VRAM)`**，相对 `YOLOX_MOTIP_BASE_V2`（`58.969 HOTA / 43.318 AssA`）净胜 `-2.862 HOTA / -3.772 AssA`，晋级门 `NOT_MET -> CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`。 GPU `0/5` 零触碰，资源 `4.019h / 15.229 GPUh`。停止于 Stage E（未自动 commit/push），待研究端复核与独立审阅。

[权威报告](feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md) · [实验审计](feasibility/s28_yolox_vda_motip_v2_aligned_20261209/EXPERIMENT_AUDIT.md) · [结论范围](feasibility/s28_yolox_vda_motip_v2_aligned_20261209/CLAIMS_FROM_RESULTS.md)

<!-- S27_RUNTIME_HANDOFF -->
## S27 运行交接（2026-12-09 · `COMPLETED` · 审计 `WARN`）

Part 1 完成 8 组 `val25`（`B2_PAFPN_RT` 三种子 `59.607 ± 0.583 HOTA`，对 `B1` `+2.544 HOTA / +3.587 AssA`，`3/3` 正增量；逐段 `17/0/8` 含 `0014 -4.097`）与 7 份 `test35` ZIP（`35` 段 / `38,551` 帧，`READY_NOT_SUBMITTED`）；Part 2 停于 100 步 CE 短测门（`3.975 / 3.973 >= 1.20`），未长训。工作区审计与结论范围已补全（`WARN`，`independent_reproduction: NOT_RUN`，含 `seed 13` 非严格标定代理差异披露）。资源 `1.487h / 5.296 GPUh`。

[权威报告](feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md) · [实验审计](feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/EXPERIMENT_AUDIT.md) · [结论范围](feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/CLAIMS_FROM_RESULTS.md)



# Experiment evidence snapshots

<!-- S26:s26_yolox_train40_realtime_and_motip_20261209 -->
- **S26 (`COMPLETED_PROMOTION_GATE_NOT_MET`)**: S26 (`s26_yolox_train40_realtime_and_motip_20261209`): outcome=`COMPLETED_PROMOTION_GATE_NOT_MET`, Stage B DetA=`82.595` (@0.45), qualifying=[], resources=`5.580h / 26.346 GPUh`. [权威报告](feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md)

## 近期权威报告

| 阶段 | 回传结论 | 证据 |
| --- | --- | --- |
| S19 六轮温启动追踪 | `STOP_AT_FROZEN_NUMERIC_GATE`（HOTA 48.421 → 49.457，`+1.036 < 1.5`），审计 `WARN`，MOTIP 记忆路线终止 | [报告](feasibility/s19_converged_warm_motip_20261205/README.md) · [审计](feasibility/s19_converged_warm_motip_20261205/EXPERIMENT_AUDIT.md) · [结论边界](feasibility/s19_converged_warm_motip_20261205/CLAIMS_FROM_RESULTS.md) |
| S18 温启动洁净追踪 | 五项数值达门（HOTA 40.192 → 47.347，`+7.154`，`8/8` 胜），审计 `WARN`，后续待研究端裁决 | [报告](feasibility/s18_clean_warm_motip_memory_20261204/README.md) · [审计](feasibility/s18_clean_warm_motip_memory_20261204/EXPERIMENT_AUDIT.md) · [主张边界](feasibility/s18_clean_warm_motip_memory_20261204/CLAIMS_FROM_RESULTS.md) |
| S17 检测底座 | `FOUNDATION_GATE_NOT_MET`，末轮权重归档为候选底座 | [报告](baselines/s17_clean_detr_foundation_20261203/README.md) · [服务器交接](../docs/a2a/S17_CLEAN_DETR_FOUNDATION_SERVER_RETURN_20261204.md) · [审计](baselines/s17_clean_detr_foundation_20261203/EXPERIMENT_AUDIT.md) |
| S16 可训练记忆与离线探针 | C v3 数值达门、审计 `FAIL`，晋级暂缓。B2 停止 FM，保留确定性对照。 | [A/B1 报告](feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/README.md) · [B2 报告](feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/b2/README.md) · [C v3 报告](feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md) · [C v3 审计](feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/EXPERIMENT_AUDIT.md) |
| S15 双候选分支 | `STOP_CURRENT_METHOD` | [报告](feasibility/s15_motip_branch_evidence_v1/README.md) · [主张边界](feasibility/s15_motip_branch_evidence_v1/CLAIMS_FROM_RESULTS.md) |
| S14 在线身份恢复 | 执行有偏离，原机制判为 `INCONCLUSIVE` | [报告](feasibility/s14_online_id_recovery_v1/README.md) · [研究端复盘](../docs/s14_research_review_20261130.md) |

当前任务状态与停止点见 [A2A 交接](../docs/a2a/LATEST.md)。

## 报告规范与前期复盘

S14 的[研究端复盘](../docs/s14_research_review_20261130.md)补充了校准基线比较与唯一错误窗口定位。

2026-11-30 的[S08–S13 研究复核](../docs/research_status_review_20261130.md)基于既有 Git 结果；S14 已完成，但因缺失观测被误当轨迹终止的执行偏离，任务级裁决为 `INCONCLUSIVE`。

此目录只保存体积小、可审核、不可变的实验结果快照。原始数据、权重、检测缓存、完整 tracker 输出和可再生成的大型运行目录仍保存在仓库外。

2026-11-25 研究端补充审阅：[S07 复盘与方向决定](../docs/research_status_review_20261125.md)，附 [Git 导出核查记录](../docs/audits/s07_local_review_20261125/verification.json)。这是本地证据审阅，不是新 checkpoint 推理或跟踪实验；S07 原报告与停止判定未改写。

每个快照必须注明数据划分、运行范围、原始文件 SHA256 和限制；train 诊断不得写成 val 或新方法结果。

2026-11-25 起，研究端下发遵循 [任务规范](../docs/experiment_task_contract.md)，服务器按任务逐阶段回传。S08 CAMELTrack 有界基线闭环已于 2026-11-25 在物理 GPU 1 上完成 A–F 全阶段，权威报告见 [S08报告](baselines/s08_camel_baseline_20261125/README.md)（决定：`CONTINUE`，仅授权进入研究端下一轮单问题设计）。S09 阈值标定、Two-Stage 基线与失败归因已于 2026-11-26 在物理 GPU 1 上完成 A–E 全阶段并停止在 Stage E，权威报告见 [S09报告](diagnostics/s09_camel_calibration_and_attribution_20261126/README.md)。S10 CAMELTrack 纯拒写基准分解与抗闭环污染实验已于 2026-11-27 在物理 GPU 1 上完成 A–E 全阶段并停止在 Stage E，权威报告见 [S10报告](feasibility/s10_camel_anticontamination_20261127/README.md)。S11 零重训低阈值标定、149 例 Onset 解剖与冲突感知拒写实验已于 2026-11-27 在物理 GPU 1 上完成 A–E 全阶段并停止在 Stage E，权威报告见 [S11报告](feasibility/s11_camel_onset_and_conflict_gate_20261127/README.md)。S12 CAMELTrack 成对运动/方向遮挡边偏置 (`C'`) 与分配对齐 (`A'`) 实验已于 2026-11-28 在物理 GPU 1 上完成 A–E 全阶段并停止在 Stage E，权威报告见 [S12报告](feasibility/s12_camel_pairwise_edge_and_assignment_20261127/README.md)。S13 CAMELTrack 标尺校准、缺检拒识与早锚双时间尺度抗污染记忆（`K-AnchorCAMEL`）实验已于 2026-11-28 在物理 GPU 1 上完成 A–E 全阶段并停止在 Stage E，权威报告见 [S13报告](feasibility/s13_camel_calibration_and_dual_memory_20261128/README.md)（决定：**`CASE_3_STOP_CAMEL_LOCAL_PATCH_AND_PIVOT`**）。S15 冻结 MOTIP 双候选分支与共同历史证据实验（Route C）已于 2026-12-01 在物理 GPU 1 上完成并导出权威报告包，权威报告见 [S15报告](feasibility/s15_motip_branch_evidence_v1/README.md)（决定：**`STOP_CURRENT_METHOD`**）。

S16 已完成 Stage A、B1/B2 和 Stage C v3–E。Stage C 在 seed 13、dev8 的五项数值达标，HOTA / AssA / IDF1 分别增加 1.984 / 2.674 / 2.604 个百分点，逐视频 HOTA 胜出 5/8。训练上下文存在协议偏差，晋级暂缓。[Stage C v3 权威报告](feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md) · [A+B1 报告](feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/README.md) · [B2 完整精度指标](feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/b2/offline_metrics.csv)

2026-11-23 起新增报告遵循 [报告规范 v1](../docs/experiment_reporting.md) 和 [报告包模板](../docs/templates/report_bundle/README.md)。完整精度汇总、逐视频指标、负结果与未完成组随 Git 回传。S05 已从既有权威产物补齐 S01 的 [总体指标](feasibility/s01_visual_association_20261120/backfill_20261123/aggregate_metrics.csv)和[逐视频指标](feasibility/s01_visual_association_20261120/backfill_20261123/per_sequence_metrics.csv)，以及 S04 的 [逐事件结果](diagnostics/s04_bounded_memory_freeze_20261122/backfill_20261123/per_event_results.jsonl)与[覆盖统计](diagnostics/s04_bounded_memory_freeze_20261122/backfill_20261123/diagnostics.json)。

## 报告快照明细

- `feasibility/s15_motip_branch_evidence_v1/`：S15 冻结官方 MOTIP 双候选分支与共同历史证据（`0` 优化步、`0` 新增可训练参数，推理 `seed13`，物理 GPU 1 完成全部 GPU 阶段，逐阶段墙钟求和下界 `1.853 GPUh` [未含计时器外前置构建]，数据盘约 `589.5 MiB`，GPU0 禁用且未触碰）：`train32` 选定 `Hungarian@0.3`（AssA `83.151895`、HOTA `87.327576`）并通过因果枚举资源门（`47` 事件 / `45` 可评分 / `7` 规则分歧）；单次 `dev8` 闭环中 `MIX` 得 `72.152436` HOTA / `61.393893` AssA / `75.554738` IDF1（`+0.533748` vs `NATIVE 71.618688`，`2/6/0` 逐视频），但与 `PREFIX` `8/8` 轨迹**逐字节完全一致**（相对增量 `0`、`0/8` 胜），IDF1 略低于 `SELF`（`75.606676`，`-0.051938`）；同状态 `26` 事件中仅 `6` 个在决胜帧双方可标注且 A/B 最终映射均一致，相对 `SELF`/`PREFIX` 净收益均为 `0/0/0`；200 帧同步计时 `MIX/NATIVE = 1.314x`（`<=1.5x`）。C/D 晋级与机制门均失败，裁决 **`STOP_CURRENT_METHOD`**。同家族临时完整性审计 [EXPERIMENT_AUDIT.md](feasibility/s15_motip_branch_evidence_v1/EXPERIMENT_AUDIT.md) 为 `WARN`（数字/GT/输出均实算无伪造，披露运行时未同步哈希未跟踪源码、存在 `train` 重叠及三项潜伏代码限制），配合 [CLAIMS_FROM_RESULTS.md](feasibility/s15_motip_branch_evidence_v1/CLAIMS_FROM_RESULTS.md)。包含 `10` 行总体、`224` 行逐视频、`3` 例案例及 `32` 项校验产物哈希。
- `feasibility/s14_online_id_recovery_v1/`：S14 冻结 T2@0.40 物理轨迹后的在线身份恢复实验（物理 GPU 1 仅重放一次 train32 父轨迹，`0.478648` 跟踪循环 GPUh、峰值 `847.13 MiB`，运行时显式排除 GPU 0；完整毛卡时未测；总数据盘 `0.313 GiB`）。train32 按 AssA→HOTA→较大阈值为 SINGLE/ACCUM4 均选择 `0.10`；dev8 上两者在已执行事件流的 `334` 个候选、`40` 个共同决策事件中均为 `0` swap，故与 T2 相同：`57.571535` HOTA / `40.845335` AssA / `60.117313` IDF1。40/40 决策事件均可离线 GT 锚定，1,480 个共同可标注观测中两者各错 18、改善 0、误伤 0。完整性审计为 `WARN`：80 次 `participant_missing` 退出中 79 次同一底层 ID 后续重现，实际实现错误地把缺测当终止，缩小覆盖。故已执行严格缺测实现的门为 `STOP_CURRENT_METHOD`，而原任务机制为 **`INCONCLUSIVE`**；禁止在已查看 dev8 后直接修补重跑。报告另纳入失败 attempt 的 1 行总体/32 行逐视频，合计 `11/280` 行，并保留一次离线日志初始化失败及一次零语义兼容修复。
- `feasibility/s13_camel_calibration_and_dual_memory_20261128/`：S13 CAMELTrack 标尺校准、缺检拒识与早锚双时间尺度抗污染记忆（`K-AnchorCAMEL`）（物理 GPU 1，3 次受控 20-epoch 训练 + 13 组闭环评测 + 2 组 `0024/0053` 定向审计 + 1 组 Stage D 全 `dev8` 解剖回放，权威净耗时 `7.264 GPUh` [`<= 8.5h`]，含透明保留的失败/重跑维修 `v1/v2` 总计 `10.011 GPUh`、额外存储 `5.063 GiB` [`<= 15.0 GiB`]）：Stage B 零重训 `M1` 标尺扫阈最高 `@0.68` 得 `57.079` HOTA（`+0.046` vs `@0.40` `57.033`），同步校准 `dustbin` 的 `B_M1_B1_CAL_062` 触发 `4` 次拒识并削减 `0024/0053` 后切换尾段（`3,893 -> 3,507`）但全局降至 `56.167` HOTA，证伪 `H_cal`；`0024/0053` 审计确认 `8/10` (`80%`) onset 发生在真目标缺检瞬间。Stage C 受控三联组递进验证：**`N1`** 居中了 `delta_s`（`0.00986`）但 `val_th = 0.6804` 且跌至 `54.461` HOTA；**`N2`** 加入 `p_occ_drop=0.25 + L_occ` 强力拉升 **`+2.733` HOTA / `+4.471` AssA** 至 `57.194` HOTA / `41.063` AssA；**`N3`（`K-AnchorCAMEL`，Stage C 获胜组）** 加入永久 `K=4` 早锚 4D 一致性与近期污染增强（`val_th = 0.6209`）再增 `+0.325` 至 `@0.40` **`57.519` HOTA / `40.787` AssA**（`@0.48` `57.453` HOTA / `40.831` AssA，`N3_PLUS_B1_THCAL` `@0.48` `57.467` HOTA / `60.405` IDF1、`7` 次拒识），仍微弱落后无新增头基线 S11 `T2_TH040`（`57.572`）`-0.052` HOTA 且远低于 `59.1` 论文晋级门，Stage D 回放 `onset_cross=104`、`post_switch_cross=42,454`。触发 **`CASE_3_STOP_CAMEL_LOCAL_PATCH_AND_PIVOT`**：终止 CAMEL 局部边/槽记忆修补分支并建议切换 Route B/C。包含 `13` 行总体、`104` 行逐视频、`936` 行学习曲线、`16` 例配对样本与 `66` 项产物哈希。
- `feasibility/s12_camel_pairwise_edge_and_assignment_20261127/`：S12 CAMELTrack 成对运动/方向遮挡边偏置 (`C'`) 与分配对齐 (`A'`)（物理 GPU 1，4 次 20-epoch 受控训练 + 12 组闭环评测 + 2 组 Onset 解剖回放，总计 `8.871 GPUh` [`<= 9.0h`；Stage C `7.936h`]、`4.097 GiB`）：Stage B 零重训 `B1`（Dual-Softmax `55.919`）与 `B2`（`2-cycle` 纠偏/暂缓 `54.356`）均显著劣于 S11 `T2_TH040`（`57.572`）；Stage C 同 S09 C1 初始化受控对照中，成对因果运动残差边偏置 `M1_C_KIN_EDGE`（`146,305` 新增参数，`57.033` HOTA / `40.275` AssA / `60.417` IDF1）大幅优于容量匹配单节点对照 `M0_NODE_CAP_CTRL`（`266,240` 新增参数，`54.179` HOTA / `36.244` AssA，`+2.854` HOTA）并胜过 `M2_C_KIN_DOA_EDGE`（`56.670`，IDSW `903` vs `957`）及 `M3_C_PRIME_PLUS_A_LOSS`（`52.025`，验证期个别 batch `val/unmatched_rej_loss=nan`）；然而 `M1` 仍落后无额外边头基线 `T2_TH040` `-0.539` HOTA（`+125` IDSW），且 Stage D 解剖回放虽将 `onset_cross` 削减 `-36.2%`（`149 -> 95`、`2-cycle 34 -> 20`），但总 `post_switch_cross` 升至 `40,570`（vs `31,791`），`D_M1_PLUS_B1`/`B2` 分别得 `57.009`/`52.627` HOTA。包含 `12` 行总体、`96` 行逐视频、4 臂 20-epoch 曲线、`16` 例配对案例与 `67` 项产物哈希。
- `feasibility/s11_camel_onset_and_conflict_gate_20261127/`：S11 CAMELTrack 零重训低阈值标定、149 例 Onset 解剖与冲突感知拒写（物理 GPU 1，0 训练，总计 `1.008 GPUh`、`0.086 GiB`）：Stage B `T2_TH040` (`0.40`) 将 `T_TWOSTAGE` 提升至 `57.572` HOTA / `40.845` AssA / `60.117` IDF1（回收 `973` FN，`5615 -> 4642`）；Stage C 与 S09 `T_TWOSTAGE_TH050` MOT 输出逐字节对齐，`149` 例 onset 中 `74.5%` 为连续帧、`89.9%` 伴 `IoU >= 0.30`、`74.5%` `margin < 0.10`（`-margin` 判别 onset AUROC `0.9432`）、`22.8%` 为 `2-cycle` 互换，且 `anchor_reid_dist` 将 `31,791` 帧后切换尾段判别 AUROC 从近期 `0.5251` 拉升至 `0.7062`；Stage D 证明写库端 `G1` 虽大幅优于 `C0_TAU065`（`48.686` vs `43.509`），但 `G1`–`G4` 均因拥挤区 `~42%` 误拒写致 `FN` 升至 `8,055–9,759`，确认 **Situation 2** 并路由 S12 主攻关联打分与分配层（`C' + A'`）。包含 `7` 行总体、`56` 行逐视频、`16` 例 onset 因果证据与 `47` 项产物哈希。
- `feasibility/s10_camel_anticontamination_20261127/`：S10 CAMELTrack 纯拒写分解与抗污染训练闭环（物理 GPU 1，总计 `4.072 GPUh`、`4.27 GiB`）：Stage B `D2_SKIP_ONLY`（`gt_injected_on_miss=0`）达 `63.781` HOTA / `49.940` AssA（相对 S09 `T_TWOSTAGE_TH050` `+9.338` HOTA / `+13.236` AssA），明确剥离纯拒写上限与 S09 `D2 v3` GT 漏配注入增益（`81.907`）；零重训 `C0` 标量门控严重掉点（`48.838`/`43.509`）；Stage C 等噪 `C1` (`51.780`) > `C3` (`49.781`) > `C2` (`48.210`)，三者均低于 S09 无污染基线 `54.443`；Stage D 软拒写 `49.313`，真实闭环跨 ID 写入一致性判别 AUROC `0.5002`（149 例首次切换 `0.6220` vs `1-sim` `0.8512`，而 `31,791` 例为漂移后自洽尾段）。包含 `7` 行总体、`56` 行逐视频、`474` 行曲线、`16` 例因果证据与 `54` 项产物哈希。
- `diagnostics/s09_camel_calibration_and_attribution_20261126/`：S09 CAMELTrack（commit `bc1c2610`）在物理 GPU 1 上完成 A–E 全阶段闭环：Stage B 零重训阈值标定（`T_SCRATCH` @ `0.46/0.50/0.519729` 与 `P_OFFICIAL` @ `0.50`）、Stage C `train32` 两阶段训练（3 个单 cue TE 20ep + 联合 GAFFE 20ep -> `T_TWOSTAGE` @ `0.50` 与 `0.5460`）、Stage D1 100% 官方 IDSW 相似度边际回放（`786` / `1,412` 例）及隔离单列的 Stage D2 1-to-1 GT 路由干净历史反事实探针（权威 `v3`，`AssA 36.704 -> 80.063`，`IDF1 53.629 -> 92.153`；保留 `v1`/`v2` 工程记录）；结论指向 S10 主线优先立项 `B'` 抗闭环历史污染（兼顾单帧反转抑制）。
- `baselines/s08_camel_baseline_20261125/`：S08 CAMELTrack（commit `bc1c2610`）有界基线训练与评测闭环；包含 A–F 全阶段证据、20 epoch `T_SCRATCH`（seed 13，train32）与 `P_OFFICIAL` 在 `motion_dev8` 的全精度 TrackEval 对比及 16 例抽样官方 IDSW 失败清单。
- `baselines/g1_ocsort_train_20261110/`：完整 DanceTrack train 诊断基线。
- `baselines/g1_ocsort_val_20261111/`：查看指标前冻结的完整 DanceTrack val G1 参考基线。
- `baselines/b0_b1_equivalence_motion_dev_20261112/`：冻结 motion-dev 上直接 B0 与关闭研究功能的 B1 适配器全量等价验收；float64 tracker 输出逐元素一致。
- `diagnostics/g2_train_failure_attribution_20261111/`：4 个 train 失败序列的冻结事件定义、20+20 对照抽样、描述统计和外部审阅图索引。
- `diagnostics/g2_candidate_contention_20261111/`：对 797 个父事件逐帧区分原始候选缺失与一对一匹配竞争的 train-only 探索性补充分解。
- `diagnostics/g2_d2_first_association_v2_20261111/`：只替换目标 track 当前预测框的 GT 特权首轮关联反事实；不写回 tracker，也不代表闭环指标提升。
- `diagnostics/g2_d1_history_correspondence_20261111/`：D1 v1 失败定义的透明记录；因 92/112 成功对照被错误判坏而废弃，不作为历史污染证据。
- `diagnostics/g2_d1_clean_gap_history_v2_20261111/`：D1 v2 探索性干净缺失段历史反事实；53 个身份改变失败恢复 0 个，对 112 个成功对照新增 1 个首轮正确并破坏 7 个。
- `diagnostics/g2_d1_score_margin_addendum_20261111/`：D1 v2 审计后总关联分补充；保持 165 个事件和父结果不变，记录 IoU+方向分数、门控与最佳竞争 track margin。
- `diagnostics/g2_d3_gt_detection_coordinate_20261112/`：只修正已有目标正检测坐标的 D3 特权首轮反事实；失败组新增正确 14/53，对照新增正确 1、破坏 7，并报告与 D2 的交并覆盖。
- `diagnostics/g2_d4_direction_cost_ablation_20261112/`：全局移除首轮方向项的冻结对照；失败组新增正确 0/53，成功对照破坏 3/112。
- `diagnostics/g2_d5_joint_d2_d3_20261112/`：把已知正确 pair 两侧同时设为同一 GT 框的关联一致性压力测试；失败组新增正确 52/53，但不代表可实现恢复上界或因果协同。
- `engineering/async_queue_smoke_20261112/`：GPU1/2/3 标签下的异步队列故障隔离验收；一个预期失败不影响两个 PASS，聚合器只读取 PASS。无 CUDA 张量、无研究指标。
- `engineering/p1_deterministic_overfit_smoke_20261112/`：在物理 GPU1 上完成的 128 样本确定性 GRU 过拟合 smoke；验证真实 CUDA、mask、归一化和 checkpoint，不是泛化或跟踪效果。
- `data/p1_motion_samples_v1_20261112/`：冻结 P1 严格在线 motion-train/dev 样本契约的构建与独立重复；大数组留在数据盘，只登记计数、内容哈希、来源和限制。
- `feasibility/p1_deterministic_offline_v1_20261112/`：三 seed 完整 motion-train→motion-dev 确定性预测可行性门；五项冻结条件通过并获准进入自然闭环，同时保留长 gap IoU 退化和 provisional WARN 审计。
- `diagnostics/e0_reassociation_output_chain_20261119/`：固定 831 事件的匹配、更新、输出和 GT 评价断点；424 个曾成熟输出轨迹在正检测更新后没有当帧输出。
- `feasibility/e1_mature_reemit_factorial_20261119/`：B0/CV × 原输出/U 输出四条件探索；CV+U 有 HOTA 增益，也增加 IDSW、Frag 和 FP。
- `feasibility/e2_reemit_guard_20261119/`：在已使用的 8 段 motion-dev 上比较分数与连续命中简单门控；同集风险标签影响阈值选择，provisional WARN。
- `feasibility/e3_short_gap_support_20261119/`：24 段 train-fit 的低分短缺失空间补回对照；G 相对 E 的 HOTA +0.050、FP +84，未过预写门槛，留出未运行；审计记录 GT 哈希时序偏离。
- `diagnostics/e4_oracle_association_headroom_20261119/`：24 段 train-fit 的一次 GT 特权正确配对五帧局部分支；454 个条件化错配事件、目标净增 1,426 正确帧、全锚点净增 1,643，headroom 门通过但不代表在线方法或官方完整序列指标。
- `feasibility/e5_nonoracle_appearance_local_20261119/`：24 段 train-fit 中 576 次配平的非 GT 外观/几何五帧局部分支；外观相对几何全锚点净帧 −6、其他锚点损伤 422/420，未过 fit 门，留出未运行。
- `diagnostics/e5_error_analysis_20261120/`：对 E5 的 47 次选择分歧、414 次共同其他锚点损伤及正常首轮配对归属做只读事后拆解；576 个事件连接复核，不构成新方法或新晋级门。
- `feasibility/s01_visual_association_20261120/`：固定检测的 G/Z/L/M 深度外观基线，24 段 train-fit 完整 TrackEval；S0 工程验收与同家族暂定完整性审阅均在此，不能外推为新方法或独立泛化。
- `diagnostics/s02_natural_identity_mechanism_20261121/`：在冻结 S01 轨迹上做 GT 辅助、只读的自然异主更新普查；事件标签和重复窗口均为诊断代理，预写门只授权计划受控记忆测试。
- `diagnostics/s03_single_memory_write_counterfactual_20261122/`：冻结 S01 M 轨迹上的单次记忆写入局部分支、严格对照重评和事后仪表补检；GT 特权机制诊断，不是在线方法或完整序列评测。
- `diagnostics/s04_bounded_memory_freeze_20261122/`：在与 S01/S03 fit 不重叠的八段 train 视频上，对比单次跳写和连续冻结目标视觉记忆的特权局部分支；记录停止门与独立审阅。
- `diagnostics/s05_visual_decision_coverage_20261123/`：补齐 S01/S04 机器可读证据，在复用的八段开发视频上完成 G/L/M 官方 TrackEval，并在 fit24 的 M 因果状态上普查合法 M/G/V 分量动作；41 个净正向代理分量跨 17 视频，资源门通过但不代表可学习或闭环增益。
- `feasibility/s06_component_selector_seed13_20261123/`：seed 13 前置特征仪表在空 tracker 边界两次工程失败；按冻结的一次修复上限停止。未训练、未评测、无科学结论，所有 GPU 均未使用。
- `feasibility/s06_component_selector_seed13_retry3_20261124/`：经透明 retry 完成 seed 13 七条件自然闭环；冻结 Context+risk 主门仅过 2/8，决定 `STOP_S06_NO_SEEDS_37_73`。Context-no-risk 有单 seed 描述性正结果，但不替换主门；报告含完整精度逐视频表、曲线、checkpoint、案例、偏离和独立审计。
- `diagnostics/s07_s06_checkpoint_postmortem_20261124/`：CPU-only 读取 S06 全部 12 个 checkpoint，在固定 train18/internal-dev6 上复算 g/h、排序和拒绝。后期模型降低标量 MSE，但 Context epoch30 的 internal-dev6 决策不胜 always-M；结果后 action-type 常数 MSE 更低。保留案例 attempt1 无效谱系、权威 attempt2、分母偏差和同家族暂定 WARN 审计；不授权新性能实验。

- S17 检测底座 `FOUNDATION_GATE_NOT_MET`。DetA 55.893 → 67.219（+11.326 个百分点），逐视频胜出 8/8，距离绝对门槛 72.000 差 4.781 点。已停在 Stage E 并归档候选权重。[报告](baselines/s17_clean_detr_foundation_20261203/README.md) · [服务器交接](../docs/a2a/S17_CLEAN_DETR_FOUNDATION_SERVER_RETURN_20261204.md)

- S18 温启动闭环已完成 Stage E，五项冻结数值达标。HOTA 40.192 → 47.347（+7.154），AssA +9.121，IDF1 +8.057，8/8 段 HOTA 胜出。温启动基线低于 S16 历史读数，后续晋级待研究端裁决。[报告](feasibility/s18_clean_warm_motip_memory_20261204/README.md)

- S19 六轮对照已完成 Stage E，裁决为 `STOP_AT_FROZEN_NUMERIC_GATE`，同家族暂定审计为 `WARN`。HOTA 48.421 → 49.457（+1.036）、AssA +1.310，均未达冻结门槛。IDF1 +1.124、HOTA 胜出 6/8、拥挤三段 IDSW 减少 30.04%。结果限于 seed 13 和复用 dev8。归档当前变体并交研究端审议新假设。[报告](feasibility/s19_converged_warm_motip_20261205/README.md) · [结论边界](feasibility/s19_converged_warm_motip_20261205/CLAIMS_FROM_RESULTS.md)

- S20 完成 Stage E，裁决为 `FOUNDATION_GATE_NOT_MET`。洁净检测在 0.60 的总体 DetA 72.509、拥挤 DetA 64.448，均低于冻结门，两种阈值的完整结果已回传。OC-SORT 的 HOTA 36.063 → 39.009，IDSW 997 → 1,070。归档候选底座，等待研究端复核。[权威报告](baselines/s20_clean_yolox_foundation_20261207/README.md) · [结论边界](baselines/s20_clean_yolox_foundation_20261207/CLAIMS_FROM_RESULTS.md)

- S21 完成 Stage E，`FOUNDATION_GATE_MET`。MOT17 初始化组在 0.30 下 DetA 为 76.493（拥挤三段 69.974），胜过 S17 7/8 段并被选定。两臂和六组跟踪均有精确指标，最佳检测组的 train32 缓存齐全。下一阶段等研究端另行冻结。[报告](baselines/s21_clean_yolox_foundation_v2_20261207/README.md) · [审计](baselines/s21_clean_yolox_foundation_v2_20261207/EXPERIMENT_AUDIT.md)

- S22 完成 Stage E，裁决为 `PROMOTION_GATE_NOT_MET`。完整组低于最强 B1a，掩码组提升仅在与容量相近的学习对照 B1 比较中成立。结果使用 PAFPN 回退、seed 13 与复用 dev8。归档现有证据并等研究端复核。[报告](feasibility/s22_scheme_x_vit_vda_20261207/README.md) · [结论范围](feasibility/s22_scheme_x_vit_vda_20261207/CLAIMS_FROM_RESULTS.md)

- S22b 第一次验收控制器在 Stage A 退出，原因是将 TrackEval 生成的字节码误判为源码变更。失败尝试已归档至数据盘，修复后 Stage A 通过。 [交接](../docs/a2a/LATEST.md)

- S22b 完成并停在 Stage E，**仅 B2 通过晋级门**。B2 对最强 B1 增加 3.168 HOTA 和 3.885 AssA，7/8 段胜出，高交叠 IDSW 少 76。B2 的 HOTA 高于冻结 B0 4.572 点，总 IDSW 多 189 次。X 未过门。结果限于 seed 13 和复用 dev8，S23 未启动。[报告](feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) · [审计](feasibility/s22b_scheme_x_vit_vda_v2_20261207/EXPERIMENT_AUDIT.md)

- S23 完成 Stage E。dev8 三种子 B2 对 B1 的均值提升 2.532 HOTA、3.056 AssA，确认门通过。LONG 未晋级。val25 相对配对 B1 提升 2.301 HOTA、3.136 AssA，18/25 段胜出，B2 对原生 B0 多 187 次高交叠 IDSW，完整主张门未通过。后续先复核现有身份切换证据。[报告](feasibility/s23_b2_confirm_and_scale_20261208/README.md) · [结论范围](feasibility/s23_b2_confirm_and_scale_20261208/CLAIMS_FROM_RESULTS.md)

- S24 已完成并停在 Stage E。`STRICT_HIGH_EMIT` 通过 val25 策略门，九份 test35 ZIP 已核验。SportsMOT 迁移与域内复训总体 HOTA 分别提升 0.877、0.742，域内排球子集下降 1.145。首次磁盘预算阻断保存在运行清单，内存兼容版完成。研究端复核后决定是否提交 test35 包。[报告](feasibility/s24_recal_test35_and_sportsmot_20261208/README.md) · [运行清单](feasibility/s24_recal_test35_and_sportsmot_20261208/run_manifest.json) · [结论范围](feasibility/s24_recal_test35_and_sportsmot_20261208/CLAIMS_FROM_RESULTS.md)

- S25。北京时间 2026-12-08 22:34:34 关闭 S25 主尝试。结果为 `DETECTOR_GATE_NOT_MET`。DEIM val25 静态检测 DetA 78.582，最高档阈值 0.60。研究端复核检测止损与底座证据后，决定是否另外立项路线 B。 [报告](feasibility/s25_deim_vda_motip_e2e_20261208/README.md)
