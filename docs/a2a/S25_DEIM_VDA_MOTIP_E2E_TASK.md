# S25（路线 A 第 1 轮 · 端到端实时 SOTA 冲击：`DEIM-VDA-MOTIP` + 先做 S21–S24 二次备份）：多卡任务书

> 当前状态为 **`DETECTOR_GATE_NOT_MET`**。 [权威报告](../../reports/feasibility/s25_deim_vda_motip_e2e_20261208/README.md)
> 冻结协议：[s25_deim_vda_motip_e2e_20261208.yaml](../../manifests/protocols/s25_deim_vda_motip_e2e_20261208.yaml)。
> 二次备份规范：[backup_archive_plan_20261208.md](../backup_archive_plan_20261208.md)（Stage A0 纯 CPU 只读先执行）。
> 前置依据：[S24 权威报告](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md) · [S23 报告](../../reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) · [S22 架构调研](../research/s22_arch_e2e_vit_dit_survey_20261207.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 科研命题、与 S21–S24 的承接及止损边界

- **Task ID / 版本 / 日期：** `S25`（`s25_deim_vda_motip_e2e_20261208`） / v1 / 2026-12-08。
- **为什么开启路线 A（`DEIM-VDA-MOTIP`）：**
  - S21–S24 已在冻结 `train32 YOLOX-X + 2012 ViT-B/16` 上充分验证了 **`B2` 邻域空间可见性掩码** 机制（`val25` 3 种子 `58.374 HOTA`，对等参 `B1` `+2.845 HOTA / +3.967 AssA`，对同管线纯运动 `+5.025 HOTA`；`SportsMOT` 篮球 `+2.048 HOTA`）。但受限于 `train32` 局部检测底座（`DetA 78.9`）、线性 Kalman 匹配和逐框裁切 `ViT` 的推理开销，绝对分与实时速度尚不能与 `66–74 HOTA` 的现代端到端实时方法正面交锋。
  - **S25 检验的核心命题：** 将我们已证实的 **`B2` 邻域条件空间可见性掩码** 直接搬到**单次前向端到端检测-跟踪架构**中——用开源 **`DEIM (D-FINE-L, 640×640)`**（CVPR 2025，官方 COCO 预训练、0 DanceTrack 暴露）在完整官方 **`DanceTrack train40`**（40 段 / 41,796 帧，对 `val25` 与 `test35` 仍 100% 零泄漏！）建立高召回、高速度检测骨干，直接在其单次前向编码器特征图上做 `7×7 RoIAlign`，再接入 `MOTIP` In-Context ID 解码器（服务器已有 `/media/imc/data/mot-data/third_party/MOTIP`）。
  - **本轮预期解决两件事：** ① 摆脱逐框 `ViT` 裁剪，实测端到端实时 FPS 与显存；② 在严格锁死同 `DEIM` 检测器的前提下，检验 `E2E_BASE (DEIM-MOTIP)` 能否站上 `>= 65.0 HOTA` 且 `E2E_OUR (DEIM-VDA-MOTIP)` 相对等参 `E2E_BASE` 继续稳定赢出 **`>= +1.5 HOTA / >= +2.0 AssA`**（冲击 `68–72+ HOTA`，过门后在 **S26** 解冻端到端联合微调冲 `72–75+`、补多种子与 `test35 / SportsMOT`）。
- **严格 1–2 轮止损边界：** 本轮若 `DEIM` 检测器在 `val25` 未达 `DetA >= 79.5` 硬门槛，直接停在 Stage B；若 Stage C `E2E_OUR` 未相对 `E2E_BASE` 打正，全路线最多再允许 1 轮基于诊断的 `S25b`，否则果断止损切换 **路线 B**（`train40 YOLOX + 共享特征提速`）。**本轮严禁触碰 `test35` 与 `SportsMOT`。**

---

## 2. 脚本职责与逐阶段执行规范（Stages A0 → E）

`scripts/s25_*.py` 由服务器独立实现并记录完整哈希至 `runtime_lock.json`（**严禁改动或覆盖任何 S21–S24 既有目录与结果**）。全部 GPU 作业严格限定物理 GPU **`1,2,3,4,6,7`**（按协议锁定 UUID 顺序并设 `CUDA_DEVICE_ORDER=PCI_BUS_ID`），**永久禁用 GPU 0 与 GPU 5**。

### 2.1 Stage A0：先执行 S21–S24 纯 CPU 只读二次备份
- 按 [backup_archive_plan_20261208.md](../backup_archive_plan_20261208.md) 执行纯 CPU 只读拷贝、SHA-256 前缀核验与压缩打包，产出 `/media/imc/data/mot-data/backups/mot_thesis_archive_20261208/mot_core_thesis_bundle_20261208.tar.gz`（必打；若剩盘充裕 `>= 60 GiB` 可一并打可选扩展包）与 `SHA256SUMS.txt`，并在 Stage E 报告中记录精确路径、字节数与 SHA-256。

### 2.2 Stage A：克隆 `DEIM`、核验 COCO 权重与门前验收
1. 克隆 `https://github.com/Intellindust-AI-Lab/DEIM` 至 `/media/imc/data/mot-data/third_party/DEIM`（记录精确 commit SHA 与环境依赖）。
2. 从 DEIM 官方 Model Zoo 拉取 **COCO 预训练权重**（首选 `D-FINE-L 640×640`，如 `deim_dfine_l_obj2coco.pth` / `deim_dfine_l_coco.pth`；若不可用或依赖不兼容，依序回退 `deim_dfine_m` 或 `deim_rtdetrv2_r50vd`），核验 **0 DanceTrack / 0 MOT 跟踪预训练**并记录 URL 与 SHA-256。
3. 核验完整官方 `DanceTrack train40`（40 段 / 41,796 帧）与 `val25`（25 段 / 25,508 帧）序列零交集、GT SHA-256 一致。
4. 完成 `DEIM` 检测器 `100-step` finite smoke、`E2E_BASE` vs `E2E_OUR` 关联+ID 解码器可训练参数量对账（差值 `<= ±5%`）及 `dancetrack0004`（`sorted(val25)[0]`）的 `1..200` 物理截断前缀校验，锁定 `runtime_lock.json`。

### 2.3 Stage B：`DEIM` 检测器在完整 `train40` 上 6 卡 DDP 精调与 `DetA` 门控
1. 用 **6 张允许卡（`1,2,3,4,6,7`）同步 DDP（`bf16`, `seed 13`）** 在完整 `DanceTrack train40` 上精调单类行人 `DEIM`（`640×640`，`12–16` 轮，AdamW + 余弦退火），仅保存权重与学习曲线。
2. 在 `val25` 上用 CPU/GPU 跑 `0.30 / 0.45 / 0.60` 静态检测 `DetA` 评测（零 GT 推理），同检测流顺手跑一次 `DEIM_OCSORT_BYTE` 作为纯运动参照，并在 **物理 GPU 1** 上实测单图（`batch=1`）纯检测延迟 `ms/frame`、FPS 与峰值显存。
3. **Stage B 硬门控：** 目标 `val25 DetA >= 80.5`；**若最佳阈值 `DetA < 79.5`，直接停机止损在 Stage B（`DETECTOR_GATE_NOT_MET`）并走 Stage E 导出**，不浪费 Stage C 算力；`79.5 <= DetA < 80.5` 记录 `WARN` 后继续进 Stage C。

### 2.4 Stage C：冻结 `DEIM` 检测器，等参配对训练与评测 `E2E_BASE` vs `E2E_OUR`
为做到 **100% 公平锁死同检测框、零方差干扰、快速收敛验证**：
1. **冻结 Stage B 选定的最优 `DEIM` 权重**，两臂共享完全相同的单次前向检测框、Decoder Query 嵌入 $q_i$ 与多尺度编码器特征图 $F_{\text{enc}}$（可在训练阶段做特征缓存或在线 `bf16` 单次前向，**禁止逐框裁切外部 `ViT`**）。
2. **两臂结构精确对齐（`seed 13`，等参数 `±5%`，同 `train40` 轨迹片段采样器与步数，排除每第 8 段 `::8` 末尾 128 帧共 5 段作为标定留出）：**
   - **`E2E_BASE`（`DEIM-MOTIP` 基线）：** 从 $F_{\text{enc}}$ 做 `7×7 RoIAlign` → 均匀平均池化 + 投影残差融合 $q_i$ → 复用 `MOTIP` In-Context ID 解码器（无邻域交叉注意、无可见性掩码、均匀时序质量）；
   - **`E2E_OUR`（`DEIM-VDA-MOTIP` 我们的方法）：** 同 `7×7 RoIAlign` → **我们的 `B2` 邻域相对几何交叉注意（Top-3 重叠候选）+ `7×7` 空间可见性掩码（`L_vis + L_sep` + 邻居 cut-paste 遮挡增强）** → 可见性加权池化残差融合 $q_i$ + 预测质量分调制时序历史上下文 → 完全相同的 `MOTIP` In-Context ID 解码器。
3. **训练调度：** 可在 6 张允许卡上以 **两组 `3-GPU DDP` 并发** 或 **顺序 `6-GPU DDP`** 训练 `12` 轮（确保两臂有效 batch、优化步数与样本暴露完全一致），末轮 CPU 零差重载核对后，**严格仅在留出的 5 段 `train40` 尾部（640 帧）** 标定在线分配阈值。
4. **完整 `val25` 闭环评测 + 端到端实时速度实测：**
   - 在 `DanceTrack val25`（25 段 / 25,508 帧，零调参、零 GT）运行 `DEIM_OCSORT_BYTE`、`E2E_BASE`、`E2E_OUR`，输出官方 `TrackEval` 全精度聚合与逐段指标、`CLEAR` 错因剖析，并验证 `dancetrack0004` `1..200` 物理截断前缀一致；
   - 在 **物理 GPU 1** 上对 `E2E_BASE` 与 `E2E_OUR` 执行在线逐帧（`batch=1`）端到端推理测速（跳过前 20 帧热身），分别汇报：**总耗时（`ms/frame` & `FPS`）、`DEIM` 检测耗时、`RoI+VDA+ID 解码` 耗时与峰值显存（`GiB`）**。

### 2.5 Stage D/E：晋级门裁决、报告导出与干净停机
- **自动核对 S26 晋级门：** `E2E_BASE >= 65.0 HOTA`、`E2E_OUR - E2E_BASE >= +1.5 HOTA / >= +2.0 AssA`、逐段胜出 `>= 17/25`、高交叠 `IDSW` 净降、`DetA` 降幅 `<= 0.5`、单卡端到端 `>= 15.0 FPS`。
- 将完整报告包（含 Stage A0 二次备份校验摘要、Stage B 检测与 FPS 门、Stage C `val25` 全精度聚合/逐段/CLEAR/速度表、`checks.json`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`）导出至 `reports/feasibility/s25_deim_vda_motip_e2e_20261208/`，更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md`，**停在 Stage E，不自动 commit/push**。

- **资源上限：** 物理 GPU `1,2,3,4,6,7`（永久禁用 0 与 5）；目标 `<= 10.0h` 墙钟 / `<= 55.0 GPUh`（硬上限 `14.0h / 80.0 GPUh`）；新增运行缓存 `<= 40.0 GiB` 且任何时刻保持数据盘剩余空闲 `>= 50.0 GiB`；兼容修复上限 `2` 次。
