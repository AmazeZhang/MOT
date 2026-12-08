# S26（路线 B + 端到端融合：`train40` 满血 `YOLOX-X 800×1440` + 实时共享特征 `B2` + `YOLOX-VDA-MOTIP`）：多卡任务书

> 当前状态：**`DESIGN_READY_NOT_RUN`**（待用户确认并推送后，由服务器按 Stage A→E 自主推进并停在 Stage E）。
> 冻结协议：[s26_yolox_train40_realtime_and_motip_20261209.yaml](../../manifests/protocols/s26_yolox_train40_realtime_and_motip_20261209.yaml)。
> 前置依据：[S25 权威报告](../../reports/feasibility/s25_deim_vda_motip_e2e_20261208/README.md) · [S24 报告](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md) · [S21 报告](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 科研命题与从 S25 转向 S26 的精准逻辑

- **Task ID / 版本 / 日期：** `S26`（`s26_yolox_train40_realtime_and_motip_20261209`） / v1 / 2026-12-08。
- **为什么在 S25 后立刻转向 S26（一底座解三题）：**
  - S25 实证 `DEIM D-FINE-L (640×640)` 因正方形压缩分辨率与缺密集人群预训练，在 `train40 → val25` 静态 `DetA` 仅 `78.582`（`DEIM_OCSORT_BYTE` 漏检高达 `FN = 30,678`），按硬门及时止损；反观我们已验证成熟的 **`S21 YOLOX-X (800×1440, MOT17+CrowdHuman 初始化)`**，仅用 `train32` 就把 `val25` 漏检压到 `16,259`、支撑 `B2` 达到 `58.374 HOTA`。
  - **S26 直接把已验证的 `S21 YOLOX-X (800×1440)` 升级到完整官方 `DanceTrack train40`（40 段 / 41,796 帧，补回此前切出的 8 段最难密集视频，对 `val25` 与 `test35` 仍 100% 零泄漏）**，然后在**完全相同的冻结 `train40 YOLOX-X` 检测底座上，一轮跑清“精度—实时速度前沿”三条配对分支**：
    1. **分支 1（实时共享特征轻量线：`B1_PAFPN_RT` vs `B2_PAFPN_RT`）：** 彻底去掉逐框裁切 `ViT`，直接从 `YOLOX-X` 单次前向的 `PAFPN` 特征图抽 `7×7×256 RoIAlign` 跑我们的 `B2` 邻域空间可见性掩码 + `STRICT_HIGH_EMIT`，直接对标 `FastTrackTr / ARC-SORT` 实时档并实测端到端 FPS；
    2. **分支 2（强检测 + 端到端 ID 解码：`YOLOX_MOTIP_BASE` vs `YOLOX_VDA_MOTIP_OUR`）：** 直接复用 S25 Stage A 已通过参数与前缀验收的 [s25_association.py](../../scripts/s25_association.py)（`MOTIP` 6 层 `IDDecoder` + `B2` RoI 掩码），把端到端 ID 解码接到 `81+ DetA` 的 `train40 YOLOX-X` 单次前向 `PAFPN` 特征上，低成本验证实时端到端能否冲击 **`65–70+ HOTA`**；
    3. **分支 3（满血 `train40` `ViT-B/16` 上界参照：`B1_VIT_T40` vs `B2_VIT_T40`）：** 精确测量 `train32 → train40` 对 S24（`58.374 HOTA`）的纯数据量提升，并与分支 1/2 并列给出完整的 **HOTA—AssA—FPS—显存前沿表**。
- **严格边界：** 本轮仅 `seed 13`、仅评测 `DanceTrack val25`（零 `val25` 调参）；**严禁触碰 `DanceTrack test35` 与 `SportsMOT`**（过门分支留待 **S27** 做 `13/37/73` 多种子与官方 `test35` 提交）。

---

## 2. 脚本职责与逐阶段执行规范（Stages A → E）

`scripts/s26_*.py` 由服务器参照 `scripts/run_s21.py`、`scripts/s24_track.py`、`scripts/s24_storage_retry.py` 和 `scripts/s25_association.py` 独立实现，**严禁改写或覆盖任何 S21–S25 原始目录**。所有 GPU 作业严格限定物理 GPU **`1,2,3,4,6,7`**（UUID 顺序绑定 + `CUDA_DEVICE_ORDER=PCI_BUS_ID`），**永久禁用 GPU 0 与 GPU 5**。

### 2.1 Stage A：硬件/权重核验与门前验收
1. 核验 `bytetrack_x_mot17.pth.tar`（SHA256 前缀 `e3945f3523fd`，0 DanceTrack 帧）、`ViT_B_16_Weights.IMAGENET1K_V1`（SHA256 `c867db91d3e1...`）、`train40`（40 段 / 41,796 帧）与 `val25`（25 段 / 25,508 帧）零交集及磁盘剩余 `>= 50 GiB`。
2. 完成 `YOLOX-X` `100-step` finite smoke，三个分支内部（`B1/B2_PAFPN_RT`、`YOLOX_MOTIP_BASE/OUR`、`B1/B2_VIT_T40`）各自成对可训练参数量差 `<= ±5%` 核验，及 `dancetrack0004`（`sorted(val25)[0]`）`1..200` 物理截断前缀校验，锁定 `runtime_lock.json`。

### 2.2 Stage B：完整 `train40` `YOLOX-X 800×1440` 6 卡 DDP 训练与检测门
1. 沿用 S21 实测跑通的超参配方（`MOT17+CrowdHuman` 初始化、`800×1440`、`bf16`、`total_batch=24`、6 卡 DDP、`16` 轮、`no_aug_epochs=4`、`min_lr_ratio=0.10`、`seed 13`）在完整 `DanceTrack train40` 上训练。
2. 抽取 `train40` 与 `val25` 洁净检测缓存（`conf>=0.10, nms=0.70`, 零 GT）及单次前向多尺度 **`PAFPN 7×7×256` RoIAlign** 特征（fp16 约 `~14 GiB`）；评测 `val25` `0.30 / 0.45 / 0.60` 静态 `DetA`、同流原生 `B0_OCSORT_USEBYTE`，并在 **物理 GPU 1** 实测 `batch=1` 纯检测 `ms/frame`、FPS 与峰值显存。
3. **Stage B 硬门控：** 目标 `val25 DetA >= 80.5`；**若 `< 79.5` 直接停机止损（`DETECTOR_GATE_NOT_MET`）**。

### 2.3 Stage C：三分支同检测流训练、标定、闭环评测与端到端测速
1. **严格零泄漏留出标定集：** 所有分支训练均排除 `train40` 每第 8 段（`sorted(train40)[::8]`，共 5 段）末尾 128 帧（640 帧），所有在线阈值严格只在这 640 帧上按 S24 带惩罚标定规则确定（**禁止触碰 `val25`**），统一采用 **`STRICT_HIGH_EMIT`** 写出策略（或对 `MOTIP` 走其自带在线 ID 分配规则 + `train40` 留出尾部标定阈值）。
2. **6 卡并发训练调度与存储保护：**
   - **Wave 1（4 卡并行，各 6 轮，`~0.8h`）：** `B1_PAFPN_RT`、`B2_PAFPN_RT`（直读 `PAFPN 7×7×256` 特征）与 `B1_VIT_T40`、`B2_VIT_T40`（`ViT-B/16` 特征可沿用 S24 的匿名内存 `memfd_create` 保持至少 `64 GiB` 可用内存，或在验证复现后及时回收释放，确保数据盘新增 `<= 40 GiB`）；
   - **Wave 2（2×3 卡 DDP 或 2 卡并发，各 12 轮，`~1.5–2.5h`）：** `YOLOX_MOTIP_BASE` vs `YOLOX_VDA_MOTIP_OUR`（复用 [s25_association.py](../../scripts/s25_association.py) 在相同冻结 `PAFPN 7×7×256` RoI + 池化 256 维 Query 特征上配对训练，严格同步数与同轨迹片段采样）。
3. **完整 `val25` 闭环与真实端到端测速（物理 GPU 1）：**
   - 7 组（`B0_OCSORT_USEBYTE` + 3 对学习组）全部完成 `val25`（25 段 / 25,508 帧）官方 `TrackEval`、`CLEAR` 错因剖析及 `dancetrack0004` `1..200` 物理截断前缀一致核验；
   - 在 **物理 GPU 1** 对 `B0`、`B1/B2_PAFPN_RT`、`YOLOX_MOTIP_BASE/OUR`、`B1/B2_VIT_T40` 执行在线逐帧（`batch=1`，跳过前 20 帧热身）真机测速，分列 **`YOLOX-X` 检测耗时、特征提取耗时（PAFPN RoI vs ViT 裁切）、关联/ID 解码耗时、总 FPS 与峰值显存（GiB）**。

### 2.4 Stage D/E：精度-效率前沿汇总、晋级门裁决与干净停机
- 自动核对各分支进 **S27**（多种子 + `test35` 提交）的晋级门：分支 1 `HOTA >= 60.0 & FPS >= 15`、分支 2 `HOTA >= 64.0 & FPS >= 15`、分支 3 `HOTA >= 60.5`（均要求各自配对 `B2/OUR` 净胜 `>= +1.5 HOTA / >= +2.0 AssA`）。
- 导出完整报告包至 `reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/`，更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md`，**停在 Stage E，不自动 commit/push**。

- **资源上限：** 物理 GPU `1,2,3,4,6,7`（永久禁用 0 与 5）；目标 `<= 10.0h` 墙钟 / `<= 55.0 GPUh`（硬上限 `14.0h / 80.0 GPUh`）；新增数据盘 `<= 40.0 GiB` 且任何时刻保留 `>= 50.0 GiB` 空闲；兼容修复上限 `2` 次。
