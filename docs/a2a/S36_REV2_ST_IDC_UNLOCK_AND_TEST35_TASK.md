# S36-rev2 服务器实验任务书：零重复 `SAM 2.1` 算力解锁 `ST-IDC`（Stage B → C 未见 `val25` 六臂收口 + Stage D 盲测 `test35` 成对打包）

> 状态：**`DESIGN_READY_NOT_RUN`**（经用户批准，只读复用 S36 v1 已核验缓存解锁 `ST-IDC` 与 `test35` 打包，尚未在服务器执行）
> 轮次纪律：**`ROUND_2_OF_2_AMODAL_SAM2_AND_LEARNED_ST_IDC_COMPLETION`**
> 冻结协议：[s36_rev2_st_idc_unlock_and_test35_20261213.yaml](../../manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml)（`version: 2`）
> 前置权威报告：[S36 v1 报告](../../reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/README.md)（审计 `PASS`）

---

## 一、任务背景与零浪费只读复用契约

S36 v1（`0.686h / 2.429 GPUh`，`EXPERIMENT_AUDIT = PASS`）已在未见 `DanceTrack val25`（25 段 / `25,508` 帧）上确立全新严格在线新高：**`A2_S0_M3_ONLINE = 66.972 HOTA / 79.447 DetA / 56.616 AssA / 87.504 MOTA`**（`11.93 FPS / 2.170 GiB`、`200f` 截断 `0` 误差、`25/25` 全胜 `A0 = 64.057 (+2.914)` 与 `A1 = 64.310 (+2.661)`、大幅领先 CVPR 2026 **`FDTA Hungarian = 64.919 (+2.053)`** 及 Phase 1 **`B2 = 59.607 (+7.365)`**），且 CLEAR 诊断显示 `A2` 有 **`821 / 1,413`（58.1%）** 为 `after-gap` 断轨切换。因 Stage A1 门槛原设 `68.0`，Stage B/C/D 未执行，但 `train40`（40 段）与 `val25`（25 段）全量 `S0` 遥测与 `256`-dim `obj_ptr` 缓存及 `m3_train32.pt / m3_train40.pt` 均已完整落盘。

本轮 **S36-rev2** 新建独立脚本 **`scripts/s36r2_*.py`** 与独立运行/报告目录（**严禁覆写 `S36 v1` 及 `S21–S35`**），**只读复用 S36 v1 全部已核验缓存（`train40` 与 `val25` 零额外 `SAM 2.1` 前向！）**，直接执行 **Stage A0 → B → C → D → E**。

---

## 二、执行矩阵、突破门与硬件红线（预计总墙钟 `1.5–2.5h`）

- **硬件与安全红线**：**永久禁用物理 GPU `0` 与 `5`**，仅用允许 UUID `{1, 2, 3, 4, 6, 7}`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；零修改 `mot-det`（310 包）；零覆写 `S21–S36 v1`；严禁使用 Meta 受限权重或已证伪启发式 `DINOv2`；硬顶 **`<= 4.5h` 墙钟 / `<= 20.0 GPUh` / `<= 15.0 GiB`**、单阶段修复上限 `2` 次。

| Stage | 范围与核心动作 | 必须回传 | 判定与下一步动作 |
| :--- | :--- | :--- | :--- |
| **A0 预检与只读缓存锁** | GPU `0/5` 排除 + `mot-det` 310 包 + S36 v1 `cache/{train40,val25}`、`m3_train32/40.pt`、`stage_a1/tracks/{A0,A1,A2}` SHA-256 校验 | `preflight.json`, `runtime_lock.json` | 全过 → 自动进入 B |
| **B `ST-IDC` 训练与零泄漏内部标定** | 只读复用 S36 v1 `cache/train40` 与 `m3_train32/40.pt`（**零碰 `val25`**）：① `motion_train32` 训内部 `STIDCNet`（`478,338` 参数，`24 ep`, `seed=73`）；② 在 `motion_dev8` 标定 `A3/A4/A5` 离散阈值并导出内部对照 CSV；③ 用全 `train40` 训最终 `STIDCNet` (`seed=73`) | `calibration_lock.json`, `dev8_internal_metrics.csv`, `learning_curves.csv` | 零 NaN → 自动进入 C |
| **C 未见 `val25` 六臂完整闭环** | 只读复用 S36 v1 `cache/val25`、`m3_train40.pt` 与未改动的 `A0/A1/A2` 轨迹：跑 `A3_KIN_LINK_CTRL`、`A4_ST_IDC_LINK`、`A5_ST_IDC_SPLIT_LINK`；统一 CPU TrackEval + CLEAR 6 臂总评；GPU 1 `dt0004` 端到端 FPS/VRAM 与 `260f→200f` 真实视频有界因果截断校验（`exact_diffs==0`, `max_lookahead<=60`）；导出可复现成功/失败/未改写案例 | `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `diagnostics.json`, `cases.jsonl`, `causality_checks.json` | **`ST-IDC` 突破门**：`max(A4, A5) >= 68.0`（冲 `70+`）且超 `A2 >= +0.80 HOTA`（或 `+1.50 AssA`）且胜 `A3`；无论 C 过门与否均自动进入 D（按打包规则打包 `test35`） |
| **D 盲测 `test35` CodaBench ZIP 打包** | 6 卡跑 `test35`（35 段 / `38,551` 帧，`gt_read=false`，单次缓存 `test35` `S0` 遥测），打包至 `/media/imc/data/mot-data/submissions/s36_rev2/`：<br>① **必打包**：`A0_S0_PERSISTENT_SAM2_test35.zip` 与 `A2_S0_M3_ONLINE_test35.zip`；<br>② **条件打包**：若 `A4` 或 `A5` 在未见 `val25` 上严格同时击败 `A2` 与 `A3`，同步打包胜出 `ST-IDC` 的 `test35.zip`！<br>全部 ZIP 通过 `35/35` 段、`38,551` 帧、零 GT 与 `dt0003` `200f`（或 `260f→200f`）截断校验。**严禁自动上传 CodaBench！** | `test35_packaging_verification.json`, `/media/imc/data/mot-data/submissions/s36_rev2/*.zip` | 校验全过 → 自动进入 E |
| **E 报告导出、双只读审阅与停机** | 导出完整报告包 `reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/` + `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md` + 更新 `reports/README.md`, `docs/progress_log.md`, `docs/a2a/LATEST.md` | 全套 `report_bundle` | 误差 `0.0`、SHA-256 全过 → **立即停机**（严禁自动 `commit/push` 或启动 S37） |
