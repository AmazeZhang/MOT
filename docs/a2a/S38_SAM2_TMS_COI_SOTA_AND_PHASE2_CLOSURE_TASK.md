# 服务器实验任务书 · S38：SAM 2.1 原生 `TMS+CoI` 破局冲顶（同 `YOLOX-X` 冲 `76–78+ test35` & `SportsMOT 80+`）+ Phase 2 论文总装图集与冷备收官

- **协议 ID**：`s38_sam2_tms_coi_sota_and_phase2_closure_20261214`（`version: 1`，`Round 2 of 2` Phase 2 终局轮）
- **冻结协议**：[`manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml`](../../manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml)
- **状态**：`DESIGN_READY_NOT_RUN`（待用户推送后由服务器端整夜全自动执行）
- **报告出口**：`reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`
- **数据盘运行目录**：`/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214`
- **盲测提交目录（条件触发，绝不自动上传）**：`/media/imc/data/mot-data/submissions/s38/`
- **Phase 2 冷备目录**：`/media/imc/data/mot-data/backups/phase2_closure_20261214/`

---

## 1. 第一性原理诊断：为什么 S38 不用重训检测器，却能直接冲击 `SAM2MOT (75.5–75.8)`？

1. **盲测 `test35` 五项对照揭示的决定性真相**：
   - S36-rev2 在冻结 `train40 YOLOX-X` 上的官方盲测 `test35` 成绩为 `A2_ONLINE = 72.8 (DetA 83.8 / AssA 63.4 / MOTA 91.7)`、`A5 = 73.5 (DetA 83.6 / AssA 64.7 / MOTA 91.7 / IDF1 76.7)`；
   - 而 `SAM2MOT`（AAAI 2026, Co-DINO-L / Grounding-DINO-L）在 DanceTrack `test35` 的论文表 1 为 `HOTA 75.5–75.8`（`DetA 79.7–80.3 / AssA 71.3–72.2 / MOTA 88.5–89.2 / IDF1 83.4–83.9`）。
   - **惊人事实**：我们的 `DetA (83.8)` 和 `MOTA (91.7)` **已经分别高于 `SAM2MOT` `+3.5` 和 `+2.5` 分**！全部 `2.0` 分差距 100% 集中在 **`AssA`（`64.7` vs `71.3`）**，且双方用的是完全相同的 `sam2.1_hiera_large.pt` 权重！
2. **逐行源码取证锁定 `scripts/s36_engine.py (L770–857)` 四大 `AssA` 瓶颈**：
   - **瓶颈 1（`L810` 过早静音自跟踪）**：只要检测漏检 `> 2` 帧，即便 SAM 2.1 自身仍以高置信度（`cur_ell >= 2.0`）清晰分割着舞者，`L810` 仍强行打入 `LOST` 并清空输出框，直接丢失 Tracking-by-Segmentation 的核心优势，制造大量人工 FN 与断轨；
   - **瓶颈 2（`L774` 短记忆寿命 `t_lost = 25`）**：遮挡超过 25 帧（~1.25 秒）即永久 `TERMINATED` 删除 `cond_anchor`，而 DanceTrack 常见遮挡达 30–60 帧；
   - **瓶颈 3（`L825` 无 `CoI` 记忆污染防护）**：`tau_mem = 0.0` 且无跨目标遮挡抑制——两舞者重度交叠时，被遮挡舞者照常把前景遮挡者的像素写入自身 FIFO 记忆槽，导致身份永久劫持；
   - **瓶颈 4（无非遮挡质量重构与 `LOST` 占位防重生）**：未在无遮挡漂移时用高分检测框纠偏，且 `LOST` 轨迹在 `L640` 退出 `valid_occ` 导致重现边缘重复出生新号。
3. **本轮核心创新（`S0_V2_TMS_COI` · 100% SAM 2.1 原生机理，零 `DINOv2`、零启发式 Re-ID、零检测重训）**：
   - 将上述四项全部用 **SAM 2.1 原生信号**（`object_score_logits`, `mIoU`, `exclusive_vis_ratio nu`）干净落地，先在未见 `motion_dev8` 上做 6 档加性消融验证每一项净贡献，再推进至 **`DanceTrack val25` 3 种子 + 条件 `test35` 打包** 与 **`SportsMOT val45` 3 种子冲击 `80+`**，最后顺手产出 **4 张 300-DPI Phase 2 论文总装图** 与 **S35–S38 二次冷备校验包**，一次整夜跑透收官！

---

## 2. 硬件安全、环境零改动与不可变红线

1. **物理 GPU 绝对禁区**：永久禁用物理 **GPU 0** 与 **GPU 5**；严格仅用固定 UUID `{1, 2, 3, 4, 6, 7}`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`），每次 GPU 启动保留 preflight/postflight 守卫日志。
2. **三环境零改动**：`mot-det (310 包)`、`sam2 (38 包)`、`dfine (59 包)` **100% 禁止修改**；本轮**禁止重训任何检测器**，全部只读复用 S26/S27（DanceTrack）与 S37（SportsMOT `dfine_det`）冻结检测缓存（`gt_read=false`）。
3. **绝对禁区**：严禁 Meta 受限权重（`SAM 3 / 3.1 / DINOv3`）；严禁重新引入已证伪的启发式 `DINOv2 M1/M2`；严禁覆写 `S21–S37` 任何目录、报告或冷备包；严禁在 `val25 / val45` 上调参；严禁读取 `test35` GT；严禁自动上传 CodaBench 或自动 `git commit/push`。
4. **资源硬顶**：总墙钟 **`<= 9.0h`**、总卡时 **`<= 42.0 GPUh`**、新增磁盘 **`<= 25.0 GiB`**、单卡峰值显存 **`<= 22.0 GiB`**、单阶段修复上限 `2` 次。

---

## 3. 代码实现归属（服务器端新建隔离 `scripts/s38_*.py`，零改 `s36/s37`）

服务器端新建隔离脚本 `scripts/s38_*.py`（保留 `scripts/s36_*.py` 与 `scripts/s37_*.py` 100% 只读）：

1. **`scripts/s38_engine.py`（核心 `S0_V2_TMS_COI` 引擎）**：
   - 在 `s36_engine.py` 经 297 步 `0.0` 误差校验的 `_batched_propagate_tracks` 之上，参数化扩展 `S0V2Config`：
     - **A. `t_lost`（25 → 60）与 `lost_occ_protect`**：延长 `LOST` 持久传播窗至 60 帧；高置信度恢复（`cur_ell >= 2.0`）的 `LOST` 轨迹在匹配未匹配检测时优先恢复，并将其掩码纳入 `valid_occ` 防止同位置重复出生新号；
     - **B. 原生 `CoI` + 高 Logit 记忆写入守卫（零 DINOv2）**：仅当 `unmatched_det_frames == 0`（或高置信自跟踪）且 `cur_ell >= tau_mem` 且 `cur_nu >= tau_nu_mem` 时才允许写 FIFO 记忆；若存在另一活跃轨迹 `j` 与 `i` 的掩码交并比 `miou(i, j) >= tau_coi` 且 `ell_j > ell_i`（说明 `i` 被前景 `j` 严重遮挡），**强制抑制 `i` 的记忆编码**（保留其遮挡前干净 FIFO 与 `cond_anchor`）；
     - **C. Logit 驱动自跟踪（`max_self_track` & `tau_self`）**：当检测漏检（`0 < unmatched_det_frames <= max_self_track`）但 SAM 2.1 自身仍输出高置信度有效掩码（`cur_ell >= tau_self` 且 `cur_nu >= 0.35` 且面积 `>= min_box_area`）时，保持 `CONTESTED_OCCLUDED` 继续输出并更新运动状态，不再于第 3 帧强制静音；
     - **D. 无遮挡质量重构（`qr_enable`）**：当轨迹匹配到高分检测（`conf >= tau_det`）、但 SAM 2.1 掩码与检测框 `mb_iou < qr_mb_iou (0.35)` 且目标清晰无遮挡（`cur_nu >= 0.70`, `cur_miou < 0.20`）时，用该检测框触发一次 `is_init_cond_frame=True` 重提示纠正掩码漂移。
   - **严格数值等价回归**：当 `S0V2Config` 设为 `V2_C0_REF` 时，必须在 Stage A0 通过 GPU 1 上 297 步 `0.0` mask/ptr 误差单测，且在 `motion_dev8` 上复现 S36 `S0` 锚点！
   - **防 AppleDouble**：继续保留 `not p.name.startswith("._")` 过滤以兼容 SportsMOT `img1/`。
2. **`scripts/s38_st_idc.py`**：直接复用 S37 已修复同批 2-cycle 死循环守卫（`resolve_root(ii) == resolve_root(jj)`）的 `link_tracklets_bounded` 与 `478,338` 参数 `STIDCNet`。
3. **`scripts/s38_figures_and_backup.py`**：严格从已验证 CSV/JSON 生成 4 张 300-DPI 论文高清图（`docs/thesis_paper_pack/figures/fig7..fig10.png`，总大小 `<= 8.0 MB`），并构建校验 `/media/imc/data/mot-data/backups/phase2_closure_20261214/` 二次冷备包。
4. **`scripts/s38_report.py`**：导出全部全精度 CSV/JSON/SHA-256 账本至 `reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`。

---

## 4. 分阶段执行顺序与自动推进闸门

| 阶段 | 执行内容 | 门限与 `on_fail` 规则 |
| :--- | :--- | :--- |
| **Stage A0** | 6 卡 UUID 锁；三环境不变性校验；S26/S27/S36/S37 复用哈希锁；GPU 1 `S0_V2` 297 步等价单测 + `ST-IDC` 2-cycle 单测；本地只读探测 `SportsMOT test` 是否存在（零下载）。 | `PASS` 自动进入 B。 |
| **Stage B**<br>*(加性消融 · `~25m`)* | **严格未见 `motion_dev8` 6 档加性消融（零碰 `val25`）**：跑 `V2_C0_REF` → `V2_C1_PERSIST60` → `V2_C2_COI_MEM` → `V2_C3_SELF_COI` → `V2_C4_FULL_QR` → `V2_C5_STRICT_COI`，同时评原始 `S0_V2` 与套用冻结 `m3_train32.pt`（与 `dev8` 互斥）的 `M3 HOTA/AssA`，锁定 `dev8 M3 HOTA` 最优档。 | **门限**：最优 `V2` 在 `dev8` 上 `M3 HOTA >= V2_C0_REF + 0.50` 且 `AssA > V2_C0_REF`。<br>**`on_fail`**：干净跳过 `C1/D/C2`，**直接执行 Stage P（论文图+冷备）与 Stage E（审计停机）**！ |
| **Stage C1**<br>*(DanceTrack · `~65m`)* | **`DanceTrack val25` `S0_V2` 6 臂 3 种子 `{13, 37, 73}`**：缓存 `train40/val25` `S0_V2` 遥测；每种子在 `motion_dev8` 独立标定 `A3/A4/A5` 并在全 `train40` 终训 `12K M3 (16 ep)` 与 `478K ST-IDC (24 ep)`；评 `V2_A0..V2_A5` + `dt0004` GPU 1 FPS/VRAM + `200f / 260f→200f` 因果截断 `0` 误差。 | **晋级门**：`V2_A2 > V2_A0 + 1.50` 且（`max(V2_A2..A5) >= 69.50` 或 `V2_A2_ONLINE >= 68.00`）且因果误差 `== 0`。通过自动进 D；未过跳过 D 进 C2。 |
| **Stage D**<br>*(盲测打包 · `~35m`)* | **盲测 `DanceTrack test35`（`35` 段 / `38,551` 帧，`gt_read=false`）**：按锁定 `seed=73` 打包 4 份 ZIP 至 `/media/imc/data/mot-data/submissions/s38/`：`V2_A0`, `V2_A2_ONLINE`, `V2_A3_KIN`, 及 `val25` 3 种子最优 `ST-IDC`（`V2_A4` 或 `V2_A5`）；验 `dt0003` `200f / 260f→200f` 因果 `0` 误差。**绝不自动上传！** | 4/4 ZIP 校验全过自动进 C2。 |
| **Stage C2**<br>*(SportsMOT · `~65m`)* | **`SportsMOT val45` `S0_V2` 7 臂 3 种子 `{13, 37, 73}`**：只读复用 S37 `dfine_det`（`tau_det=0.55`），缓存 `train45/val45` `S0_V2`，在 45 段（Overall + 篮球/足球/排球）评 `SP_V2_A0..A5`（含零样本 DanceTrack `V2 M3`），验 `v_00HRwkvvjtQ_c011` FPS/VRAM 与 `0` 误差因果截断。若本地存在 `SportsMOT test`，同步打包至 `/media/imc/data/mot-data/submissions/s38_sportsmot/`（绝不自动上传）。 | 45/45 完备后自动进 P。 |
| **Stage P**<br>*(总装+冷备 · `~20m`)* | **无论 `B/C1` 过门与否必执行**：① 产出 4 张 300-DPI Phase 2 论文高清图（`docs/thesis_paper_pack/figures/fig7..fig10.png`，总 `<= 8.0 MB`）；② 打包校验 `/media/imc/data/mot-data/backups/phase2_closure_20261214/mot_thesis_s35_s38_phase2_core_20261214.tar.gz` + `SHA256SUMS.txt` + `backup_manifest.json`（含 `tar -tzf` 与 `sha256sum -c` 验收，零原图/环境/缓存/密钥）。 | 4 图齐全且 `sha256sum -c` 通过后进 E。 |
| **Stage E** | 导出完整报告包至 `reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`，执行双独立只读审阅（`EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md`），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 后**停机等待审阅**（严禁自动 `commit/push` 或启 S39）。 | 全账本 SHA-256 零误差、`max_abs_diff = 0.0`。 |

---

## 5. 必须交付的轻量报告文件清单

`reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/` 必须齐全：
- `README.md`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`
- `dev8_tms_coi_ablation.csv` & `dev8_tms_coi_ablation.json`（6 档加性消融完整表）
- `dancetrack_v2_val25_aggregate.csv`、`dancetrack_v2_val25_per_sequence.csv`、`dancetrack_v2_val25_seed_summary.csv`
- `sportsmot_v2_val45_aggregate.csv`、`sportsmot_v2_val45_per_sequence.csv`、`sportsmot_v2_val45_seed_summary.csv`
- `test35_packaging_verification.json`、`backup_verification.json`、`figures_manifest.json`
- `learning_curves.csv`、`calibration_lock.json`、`causality_checks.json`、`diagnostics.json`、`cases.jsonl`、`runtime_lock.json`、`environment_summary.json`、`dirty_source_record.json`、`run_manifest.json`、`checks.json`、`artifacts.json`
