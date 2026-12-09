# S28（零检测重训：轨迹列对齐 + 辅助监督收官探针 `YOLOX-VDA-MOTIP v2`）：多卡任务书

> 当前状态：**`DESIGN_READY_NOT_RUN`**（待用户确认并推送后，由服务器按 Stage A→E 自主推进并停在 Stage E）。
> 冻结协议：[s28_yolox_vda_motip_v2_aligned_20261209.yaml](../../manifests/protocols/s28_yolox_vda_motip_v2_aligned_20261209.yaml)。
> 前置依据：[S27 权威报告](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md) · [S26 权威报告](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 科研命题与 S27 → S28 精准修复逻辑

- **Task ID / 版本 / 日期：** `S28`（`s28_yolox_vda_motip_v2_aligned_20261209`） / v1 / 2026-12-09。
- **为什么立刻立项 S28（低成本验证能否跨入 `64–69+` 实时端到端档）：**
  - S27 Part 1 已正式封板确认轻量实时 TbD 主线：**`B2_PAFPN_RT` `val25` 3 种子 `59.607 ± 0.583 HOTA / 44.345 AssA @ 19.40 FPS / 0.755 GiB`**（`+2.544` vs `B1_PAFPN_RT`、`+5.337` vs `B0_KALMAN_MATCHED`、`+5.061` vs `B0_OCSORT_USEBYTE`，7 份官方 `test35` ZIP 全部核验就绪）。
  - S26 冻结的 `train40 YOLOX-X 800×1440` 检测底座静态 **`DetA = 82.595`**（`22.51 FPS`），已高于原版 `R50-DETR MOTIP`（`~80–81`）；若长时序 `TrajectoryModeling + IDDecoder` 能将 `AssA` 从短窗卡尔曼的 `44.3` 拉至 `54–58`，理论 `HOTA` 将跃升至 **`66–69 @ ~18 FPS`**。
  - S27 Part 2 在仅跑 `10` 秒（`100` 步、`CE 4.92 -> 3.97`）时按门拦截，研究端代码复核 [s27_v2_train.py](../../scripts/s27_v2_train.py#L89-L136) 定位出四项精确缺陷，本轮对 `YOLOX_MOTIP_BASE_V2` 与 `YOLOX_VDA_MOTIP_OUR_V2` **完全对等修复**：
    1. **Fix 1（核心 Bug：历史轨迹严格按轨迹槽位列对齐 + 查询帧随机乱序防作弊）：** `trajectory_features[t, j]`、`trajectory_boxes[t, j]`、`trajectory_id_labels[t, j]`、`trajectory_masks[t, j]` 的每一列 `j ∈ [0, M-1]` 必须跨 `t = 0..L-2` 严格对应同一条真值轨迹 `j`（100% 匹配上游 `TrajectoryModeling` 与 `OnlineV2` 推理）；同时每帧 `unknown_features / unknown_boxes`（`t = 1..L-1`）保持随机打乱的检测顺序，彻底杜绝列索引捷径。
    2. **Fix 2（开启上游 6 层解码器辅助监督 `use_aux_loss=True`）：** 按原版 MOTIP 默认开启 `use_aux_loss=True, use_shared_aux_head=True`，对全部 6 层解码输出同步计算身份交叉熵，打破从零训练 6 层 Transformer 的对称性停滞。
    3. **Fix 3（并行 `G=4` 词槽重排 + 梯度累积 + Warmup 优化）：** 启用原生 MOTIP `(B=1, G=4, T, N, C)` 的 `G=4` 独立随机词槽重排，单卡累积 `4` clips/步（3 卡 DDP 有效 `12 clips × 4 groups = 48` 组/步），`AdamW (lr=1.5e-4, wd=1e-4, grad_clip=1.0)` + 前 `5%` 线性 warmup + 余弦衰减至 `0.1×`，训练 **`24` 轮**（`L=20, stride∈{1,2}, anchor_stride=16`）。
    4. **Fix 4（合理的 Stage A 1-epoch 收敛与在线一致门 + `(id_thresh, newborn_thresh)` 联合标定）：** 用 `1` 整轮（~3–5 分钟、恒定预热后学习率）替代 10 秒 100 步冒烟，强制校验 `CE < 1.00`、`top-1 >= 75%` 及 `OnlineV2` 640 留出尾帧 `matched_idf1_proxy >= 40.0` 后再开 24 轮长训。
- **严格边界：** 零检测重训（锁定复用 S26 `train40 YOLOX-X` 与 `PAFPN` 缓存）；仅 `seed 13`、仅 `val25` 零调参评测；**严禁触碰 `test35` 与 `SportsMOT`**；这是**冻结 `PAFPN` + `MOTIP v2` 的最后一轮验证**（不达门即停，禁止二次微调）。

---

## 2. 脚本职责与逐阶段执行规范（Stages A → E）

`scripts/s28_*.py` 由服务器参照 `scripts/s27_motip.py`、`scripts/s27_v2_train.py`、`scripts/s15_motip_core.py` 与 `/media/imc/data/mot-data/third_party/MOTIP/models/motip/{trajectory_modeling,id_decoder}.py` 实现，**严禁改写或覆盖任何 S21–S27 原始目录**。所有 GPU 作业严格限定物理 GPU **`1,2,3,4,6,7`**（UUID 顺序绑定 + `CUDA_DEVICE_ORDER=PCI_BUS_ID`），**永久禁用 GPU 0 与 GPU 5**。

### 2.1 Stage A：复用锁、轨迹列对齐单测与 `1-epoch` 收敛/在线一致硬门（`~10 min`）
1. 核验物理 GPU `1,2,3,4,6,7` UUID、磁盘剩余 `>= 50 GiB`，及 S26 `stage_b_detector_gate.json`（`0e4bcd45...`）、`train40 YOLOX-X` 权重与 65 段 `PAFPN` 缓存校验和。
2. 单元测试确认：① 任意采样片段内 `trajectory_id_labels[:, j]` 在所有非 mask 帧上严格为单一轨迹槽位（列对齐）；② `unknown_features` 帧内检测顺序与历史列索引独立打乱（无列索引作弊）；③ 两臂可训练参数差 `<= ±5%`、共享张量初始化逐位一致、全模块梯度有限非零。
3. 在 2 张允许 GPU（GPU 1 & 2）并行跑 **1 整轮** `train40`（排除 `train40[::8]` 640 留出帧，预热后恒定 `lr=1.5e-4`，不提前衰减）并验收 **Stage A 五项硬门**：
   - 两臂末 `20%` 步的末层 `identity CE < 1.00` **且** 训练 `top-1 ID` 准确率 `>= 75%`；
   - 用 Epoch-1 权重在 `train40[::8]` 640 留出尾帧执行真实 `OnlineV2` 推理，`matched_idf1_proxy >= 40.0`（在开 24 轮前实证训练与在线推理 100% 对齐）；
   - `dancetrack0004` `1..200` 物理截断前缀逐字节一致；锁定 `runtime_lock.json`。
   - **若 Stage A 任一硬门未过，立刻停机导出诊断（不空跑 Stage B）**。

### 2.2 Stage B：`2×3` 卡 DDP `24` 轮配对训练（`~1.5–2.2h`）
- GPU `1,2,3` 跑 `YOLOX_MOTIP_BASE_V2`、GPU `4,6,7` 跑 `YOLOX_VDA_MOTIP_OUR_V2`（严格同 `seed 13`、同片段顺序、同 `G=4` 随机词槽重排、同步数、`use_aux_loss=True`、`24` 轮固定末轮权重），逐轮记录末层 CE、总 aux loss、`top-1` 准确率、梯度范数与耗时，并完成 CPU 逐位重载核验。

### 2.3 Stage C：严格 `train40` 留出标定、`val25` 闭环评测与 GPU 1 真机测速（`~0.5h`）
1. 在 `train40[::8]` 640 留出尾帧（零 `val25` 访问）上用 15 点网格标定 **`(id_thresh ∈ {0.10, 0.20, 0.30, 0.40, 0.50} × newborn_thresh ∈ {0.45, 0.55, 0.65})`**（`det_cutoff = 0.45`, `window = 30`）。
2. 在完整 `val25`（25 段 / 25,508 帧）运行官方 `TrackEval`、`CLEAR` 错因剖析（含高交叠与缺口后 IDSW）及 `dancetrack0004` `1..200` 物理截断前缀校验。
3. 在 **物理 GPU 1** 对两臂执行在线逐帧 `batch=1` 真机测速（跳过前 20 帧热身），分列 `YOLOX-X` 检测、`PAFPN RoI` 特征、`MOTIP v2` 关联耗时、总 FPS 与峰值显存（GiB）。

### 2.4 Stage D/E：晋级门裁决、报告导出与干净停机
- **晋级门（进 S29 多种子 + `test35`）：** `YOLOX_VDA_MOTIP_OUR_V2` 须达 **`val25 HOTA >= 64.0`**、相对 `YOLOX_MOTIP_BASE_V2` 净胜 **`>= +1.5 HOTA / >= +2.0 AssA`**、且 GPU 1 **`FPS >= 15.0`**。
- 无论过门与否均严格只跑 1 轮，导出完整报告包至 `reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/`，更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md`，**停在 Stage E，不自动 commit/push**。

- **资源上限：** 物理 GPU `1,2,3,4,6,7`（永久禁用 0 与 5）；目标 `<= 3.5h` 墙钟 / `<= 20.0 GPUh`（硬上限 `5.5h / 32.0 GPUh`）；新增数据盘 `<= 5.0 GiB` 且保留 `>= 50.0 GiB` 空闲；兼容修复上限 `2` 次。
