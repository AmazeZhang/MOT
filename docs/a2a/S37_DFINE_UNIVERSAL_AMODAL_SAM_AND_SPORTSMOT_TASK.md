# 服务器实验任务书 · S37：`Amodal-ST-SAM` 跨检测器普适性冲顶（Apache 2.0 `D-FINE-X`）+ 3 种子确认 + `SportsMOT val45` 跨基准闭环

- **协议 ID**：`s37_dfine_universal_amodal_sam_and_sportsmot_20261213`（`version: 1`，`Round 1 of 2`）
- **冻结协议**：[`manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml`](../../manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml)
- **状态**：`DESIGN_READY_NOT_RUN`（待用户推送后由服务器端执行）
- **报告出口**：`reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`
- **数据盘运行目录**：`/media/imc/data/mot-data/runs/s37_dfine_universal_amodal_sam_and_sportsmot_20261213`
- **盲测提交目录（条件触发，绝不自动上传）**：`/media/imc/data/mot-data/submissions/s37/`

---

## 1. 研究问题、立项依据与允许主张

### 1.1 前序里程碑实证（为什么开 S37）
- **S36-rev2** 已在官方 CodaBench 盲测 `DanceTrack test35`（`35` 段 / `38,551` 帧，零 GT，回执见 [dancetrack_test35_s36_rev2_codabench_20261213.md](../milestones/dancetrack_test35_s36_rev2_codabench_20261213.md)）取得完整五项突破：
  - `A0_S0_PERSISTENT_SAM2`（ID `1108782`）：`69.6 HOTA / 79.4 DetA / 61.2 AssA / 88.6 MOTA / 73.5 IDF1`
  - `A2_S0_M3_ONLINE`（ID `1108785`，严格在线 `0f`，仅 `+12,292` 参数 `M3`）：**`72.8 HOTA (+3.2) / 83.8 DetA (+4.4) / 63.4 AssA (+2.2) / 91.7 MOTA (+3.1) / 74.3 IDF1`**
  - `A5_ST_IDC_SPLIT_LINK`（ID `1108786`，近在线 `<=60f`）：**`73.5 HOTA (+3.9) / 83.6 DetA / 64.7 AssA (+3.5) / 91.7 MOTA / 76.7 IDF1 (+3.2)`**
- 五项拆解暴露出两个极其清晰的发表级收官机会：
  1. **检测底座瓶颈**：`A5` 的 `AssA = 64.7` 已追平 `SAM2MOT (~64.5)`，剩余 `~2.0` 分差距几乎完全来自冻结 `YOLOX-X` 检测器上限（`test35 DetA 83.6–83.8` vs `SAM2MOT Co-DINO-L ~88.5`，且 `val25` 单段 `dancetrack0063` 贡献 `42%` FP）。换装 **100% Apache 2.0、零 `mmcv` 编译风险**的 ICLR 2025 Spotlight **`D-FINE-X-obj2coco`（`ustc-community/dfine-xlarge-obj2coco`, `59.3 COCO AP`, `62.9M` 参数，原生 HuggingFace `transformers`）**，既可验证 `12K M3` 的**跨检测器普适机理**，又有望直接冲破 `SAM2MOT (75.5–75.8)` 迈向 **`77–80+ test35`**。
  2. **多随机种子与跨基准装甲**：目前 S36-rev2 为单种子（`seed=73`）与单一 `DanceTrack` 基准；需补齐 `seeds = {13, 37, 73}` 确认，并在 **SportsMOT `val45`**（篮球 / 足球 / 排球三层）检验 `Amodal-ST-SAM`（含零样本迁移 DanceTrack `M3` 与域内 `SportsMOT train45` 拟合 `M3`）能否在**零 `y2` 透视假设**下彻底攻克 Phase 1 排球俯拍负增益（`-0.836 / -1.145`）。

### 1.2 允许主张与硬边界
- **支柱 1（`YOLOX-X` `val25` 3 种子）**：只读复用 S36 v1 `147` 项缓存（零重复 `SAM 2.1` 前向），报告 `A0..A5` 完整 `mean ± std` 及 `3/3` 种子胜负；诚实保留 `A3` vs `A4/A5` 对比边界。
- **支柱 2（Apache 2.0 `D-FINE-X` 跨检测器普适性与冲顶）**：严格在未见 `motion_dev8` 上完成零样本 `D1` vs `motion_train32` 精调 `D2` 检测器选型（**严禁在 `val25` 上早停或挑超参**）；过门后在 `DanceTrack val25` 跑完整 6 臂 3 种子并条件打包 `test35` 4 份 ZIP（含 `A3_KIN_LINK_CTRL` 以彻底厘清盲测 `A3` vs `ST-IDC`）。
- **支柱 3（`SportsMOT val45` 跨基准）**：`D-FINE-X` 仅从纯 `Objects365+COCO` 权重于 `SportsMOT train45` 精调（**100% 符合 SportsMOT 竞赛数据规范，零外部 MOT 数据**），在 `val45` 分 Overall / Basketball / Football / Volleyball 评估 7 臂。

---

## 2. 硬件安全、环境隔离与不可变红线

1. **物理 GPU 绝对禁区**：永久禁用物理 **GPU 0** 与 **GPU 5**；仅允许使用固定 UUID `{1, 2, 3, 4, 6, 7}`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`），每次 GPU 启动保留 preflight/postflight 守卫记录。
2. **双历史环境零改动**：
   - 原主环境 `/home/imc/anaconda3/envs/mot-det`（`310` 包）**禁止任何安装/升级/卸载**；
   - 已验证分割环境 `/media/imc/data/mot-data/envs/sam2`（`38` 包）**禁止任何修改**；
   - **新建独立检测环境** `/media/imc/data/mot-data/envs/dfine`（Python 3.11 + PyTorch CUDA + `transformers>=4.49` + `accelerate` + `safetensors` + `huggingface_hub` + `pillow` + `numpy` + `scipy` + `pyyaml`），专门用于 `D-FINE-X` 推理与 6 卡 DDP 精调。
3. **100% 开放许可与数据卫生**：严禁 `SAM 3 / 3.1`、`DINOv3` 等 Meta 受限权重；严禁重新引入已证伪的启发式 `DINOv2 M1/M2`；严禁覆写 `S21–S36-rev2` 任何目录、报告或冷备包；严禁读取 `DanceTrack test35` GT；严禁自动上传 CodaBench 或自动 `git commit/push`。
4. **资源硬顶**：总墙钟 **`<= 9.5h`**、总卡时 **`<= 45.0 GPUh`**、新增数据盘 **`<= 30.0 GiB`**、单卡峰值显存 **`<= 22.0 GiB`**、单阶段工程修复上限 `2` 次（保留失败尝试目录）。

---

## 3. 代码实现归属与接口契约（由服务器端新建 `scripts/s37_*.py`）

> 现有 `scripts/s36_*.py` 与 `scripts/s36r2_*.py` 保持**完全只读不修改**。服务器端新建隔离脚本 `scripts/s37_*.py`：

1. **`scripts/s37_common.py` / `scripts/s37_preflight.py`**：
   - GPU `0/5` 排除与 6 卡 UUID 守卫；验证 `mot-det (310)` 与 `sam2 (38)` 不变性；验证 S36 v1 `147` 项复用文件与 `sam2.1_hiera_large.pt` SHA-256；从 `/media/imc/data/mot-data/runs/s24_recal_test35_and_sportsmot_20261208/acquisition/sportsmot/result.json` 解析并锁定 `SportsMOT` 根目录；记录新环境 `/media/imc/data/mot-data/envs/dfine` 包清单与 `ustc-community/dfine-xlarge-obj2coco` 权重 SHA-256。
2. **`scripts/s37_dfine_train.py` & `scripts/s37_dfine_infer.py`**（运行在 `/media/imc/data/mot-data/envs/dfine`）：
   - **精调契约（关键细节，避免随机初始化掉点）**：加载 `DFineForObjectDetection.from_pretrained(LOCAL_DFINE_DIR)` 时**保留完整 80 类预训练分类头**（不调用 `ignore_mismatched_sizes=True` 覆盖 `person` 权重），将所有舞者/运动员 GT 框标注为 `class_labels = 0 ("person")`、归一化 `[cx, cy, w, h]`（过滤宽/高 `<= 2px` 非法框）；6 卡 `torchrun` DDP，`bf16`，`AdamW(wd=1e-4)`，backbone LR `1e-5`、其余层 LR `1e-4`，cosine 调度，`warmup 5%`，`grad_clip=1.0`，`stride=2`，`6` 轮，**绝不在 `val25 / val45` 上早停**。
   - **推理缓存契约**：严格输出与 `s36_engine.py:SeqDetections` **完全同构的二进制缓存**（每序列目录含 `summary.json` 置 `"gt_read": false`、`index.npz` 的 `offsets`、以及 `boxes.bin` `float32 (M, 5)` `[x1, y1, x2, y2, score]`，仅保留 `label == 0 ("person")` 且 `score >= 0.15`），确保下游 `s37_engine.py` 零重写直接接入！
3. **`scripts/s37_engine.py` / `scripts/s37_stage_*.py`**：
   - 继承 `s36_engine.py` 经 `t_pos` 297 步 `0.0` 误差校验的持久 `SAM 2.1 Large` 核心，支持参数化传入 `dataset_root` 与 `det_cache_root`（同时兼容 DanceTrack `train/val/test` 与 SportsMOT `train/val`）；
   - 复用 `s36_amodal.py`（`12,292` 参数 `AmodalRefinerMLP`）与 `s36_st_idc.py`（`478,338` 参数 `STIDCNet`，`W <= 60f` 严格有界滑窗因果）。
4. **`scripts/s37_report.py`**：导出全部全精度 CSV/JSON/哈希账本至 `reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`。

---

## 4. 分阶段执行顺序与自动推进闸门

> 下表阶段若门限通过，**自动顺序推进**，无需中途停机询问；任一门限失败则严格按 `on_fail` 动作处理并保留全部尝试产物。

| 阶段 | 执行内容与范围 | 核心门限与 `on_fail` 规则 |
| :--- | :--- | :--- |
| **Stage A0** | 6 卡 UUID 与环境锁；建 `/media/imc/data/mot-data/envs/dfine`；拉取 `ustc-community/dfine-xlarge-obj2coco`（Apache 2.0）并做 GPU 1 单图前向+反向有限 loss 冒烟测试。 | `PASS` 自动进入 B0；任一硬红线失败即止。 |
| **Stage B0**<br>*(支柱 1 · `~15m`)* | **DanceTrack `val25` `YOLOX-X` 3 种子确认 `{13, 37, 73}`**：只读复用 S36 v1 `cache/{train40,val25}`（零新 SAM2 前向）；每种子独立在 `motion_train32 -> motion_dev8` 标定 `A4/A5` 并在全 `train40` 终训 `M3 + ST-IDC`，统一 CPU TrackEval 评 `A0..A5`。 | `seed=73` `A0/A1/A2` 对齐 S36 v1（`0.0` 差）；输出 3 种子 `mean ± std`，自动进入 A1。 |
| **Stage A1**<br>*(支柱 2 选型 · `~30m`)* | **严格未见 `motion_dev8` 检测器对决（零碰 `val25`）**：① 跑零样本 `D1_DFINE_X_ZEROSHOT` 缓存 `train40` 并测 `motion_dev8` 静态 `DetA`；② 在 `motion_train32` 精调 `D2_DFINE_X_M32_FT`（`640×640`, 6 ep）并测 `motion_dev8` 静态 `DetA`；③ 若 `max(D1, D2_m32_640) < D0_YOLOX_dev8 + 0.50`，则授权**最多 1 次** `960×960` 精调回退 `D2_DFINE_X_M32_FT_960`；④ 若 `D2` 胜出，用同锁定 6-ep 配方在全 `train40` 终训 `D2_DFINE_X_TRAIN40_FT` 并缓存 `train40/val25` 检测（`gt_read=false`）。 | **门限**：胜出 `D-FINE-X` 在 `motion_dev8` 静态 `DetA >= D0_YOLOX + 0.50`。<br>**`on_fail`**：标记 Pillar 2 `NEGATIVE_GATE`，跳过 C1 & D，**继续执行 Stage C2 (`SportsMOT`) 与 Stage E**！ |
| **Stage C1**<br>*(支柱 2 主评 · `~60m`)* | **`DanceTrack val25` 强检测 6 臂 3 种子 `{13, 37, 73}`**：用胜出 `D-FINE-X` 跑 `train40` & `val25` `SAM 2.1 Large` 缓存；在 `motion_dev8`（用 `D1` 或 `D2_m32` 缓存，零泄漏）标定 `tau_det` 与 `A3/A4/A5`；全 `train40` 训 3 种子 `M3 + ST-IDC`；评 `val25` `A0..A5` + `dt0004` GPU 1 FPS/VRAM + `200f / 260f->200f` 因果截断校验。 | **晋级门**：① `D-FINE A2 (3-seed) - A0 >= +1.50` 且 `> A1`；② `max(A2..A5) >= 70.50`（较 S36-rev2 `68.55` 净增 `>= +2.0`）；③ 因果截断误差 `== 0`。通过自动进 D；未过则跳过 D 继续 C2 & E。 |
| **Stage D**<br>*(盲测打包 · `~30m`)* | **盲测 `DanceTrack test35`（`35` 段 / `38,551` 帧，`gt_read=false`）**：缓存胜出 `D-FINE-X` 检测与 `SAM 2.1 Large` 遥测，按锁定 `seed=73` 打包 4 份 ZIP 至 `/media/imc/data/mot-data/submissions/s37/`：`A0`, `A2`, `A3`, 及 `val25` 3 种子均值最高之 `ST-IDC`（`A4` 或 `A5`）；验 `dt0003` `200f / 260f->200f` 截断 `0` 误差。**严禁自动上传！** | 4/4 ZIP 校验全过自动进 C2。 |
| **Stage C2**<br>*(支柱 3 跨库 · `~75m`)* | **`SportsMOT val45` 7 臂跨基准收官（Overall + Basketball 15 / Football 15 / Volleyball 15）**：① 从纯 `Objects365+COCO` `D-FINE-X` 在 SportsMOT `40`-seq 内部训（用于 5-seq every-9th 标定）及全 `train45` 精调（6 ep, `stride=2`, 零外部 MOT 数据，零碰 `val45`）；② 缓存 `train45` & `val45` `SAM 2.1 Large`；③ 评 `SP_A0`, `SP_A1`, **`SP_A2_M3_ZERO_SHOT_DANCE`**（零样本直接套用 DanceTrack `m3_train40_s73.pt`）, `SP_A2_M3_INDOMAIN (3-seed)`, `SP_A3`, `SP_A4 (3-seed)`, `SP_A5 (3-seed)`；④ 测 GPU 1 `v_00HRwkvvjtQ_c011` FPS/VRAM 及 `200f / 260f->200f` 因果截断 `0` 误差。 | 完整 45/45 序列 + 3 运动分层 TrackEval 通过后自动进 E。 |
| **Stage E** | 导出完整报告包至 `reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`，执行两路独立只读审阅（`EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md`），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 后**停机等待审阅**（严禁自动 `commit/push` 或启 S38）。 | 全账本 SHA-256 零误差、`max_abs_diff = 0.0`。 |

---

## 5. 必须交付的轻量报告文件清单

`reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/` 内必须齐全：
- `README.md`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`
- `yolox_val25_3seed_summary.csv` & `yolox_val25_3seed_aggregate.csv`（支柱 1）
- `dfine_detector_shootout_dev8.json`（支柱 2 检测器选型全记录）
- `dancetrack_dfine_val25_aggregate.csv`、`dancetrack_dfine_val25_per_sequence.csv`、`dancetrack_dfine_val25_seed_summary.csv`（支柱 2）
- `sportsmot_val45_aggregate.csv`、`sportsmot_val45_per_sequence.csv`、`sportsmot_val45_seed_summary.csv`（含 Overall / Basketball / Football / Volleyball 四口径，支柱 3）
- `learning_curves.csv`、`calibration_lock.json`、`causality_checks.json`、`diagnostics.json`、`cases.jsonl`、`test35_packaging_verification.json`、`runtime_lock.json`、`environment_summary.json`、`dirty_source_record.json`、`run_manifest.json`、`checks.json`、`artifacts.json`
