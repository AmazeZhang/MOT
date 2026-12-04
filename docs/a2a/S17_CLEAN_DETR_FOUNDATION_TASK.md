# S17：无泄漏 `motion_train32` 洁净 Deformable-DETR 检测底座预训练与质量验收

> 状态 **Stage E 已完成，`FOUNDATION_GATE_NOT_MET`**。末轮权重作为候选检测基线归档。[服务器交接](S17_CLEAN_DETR_FOUNDATION_SERVER_RETURN_20261204.md) · [LATEST](LATEST.md)
> 冻结协议：[s17_clean_detr_foundation_20261203.yaml](../../manifests/protocols/s17_clean_detr_foundation_20261203.yaml)。
> 前置关联：[S16 C v3 报告](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md) · [S16 C v3 审计](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/EXPERIMENT_AUDIT.md) · [S16 C v3 交接](S16_STAGE_C_V3_SERVER_RETURN_20261203.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

## 身份与决策

- **Task ID / 版本 / 日期：** `S17`（`s17_clean_detr_foundation_20261203`） / v1 / 2026-12-03。
- **工程与科研定位（基建前置，非创新主张）：**
  - S16 C v3 在 6 卡上以 `COCO-only Deformable-DETR` 起步仅跑 3 epochs 端到端 MOTIP，且沿用上游每 30 帧 clip 只对 4 帧反传 DETR 梯度的配置（`DETR_NUM_TRAIN_FRAMES = 4`），导致两臂检测底盘均严重欠拟合（`M_BASE_CLEAN` `DetA = 63.938`、`FN = 13,386`、`AssA = 27.381`、`HOTA = 41.553`），同时因协议上下文边界与未申报查询融合在审计中被判 `FAIL`（晋级暂缓）。
  - 本轮 **`S17` 不做任何追踪方法主张或消融**，专门遵循上游 `MOTIP` 两阶段合法流程，严格仅在 **`motion_train32`（32 段、34,231 帧）** 上把 **`r50_deformable_detr_coco.pth`** 训练成一个**干净、无 `dev8`/`val25` 泄漏的 DanceTrack 共享检测底座（`DETR_TRAIN32_CLEAN`）**，并在 `motion_dev8` 上单次核验检测质量是否足以支撑下一轮 `S18` 洁净追踪对比与 `Route A` 归因。
- **允许主张与不允许主张：**
  - 允许主张：在零 `dev8` 重叠条件下，仅使用 `train32` 单帧微调后 `DETR_TRAIN32_CLEAN` 相对 `COCO-only` 初始权重及历史 `S16 c_v3`（`DetA = 63.938`）在 `dev8` 上的检测质量（`DetA / DetRe / DetPr / LocA / AP`）与推理耗时基线。
  - 不允许主张：**本轮不包含任何新追踪方法创新主张**；不得因 `DetA` 达标自动启动 `S18` 追踪训练、多 seed 或 `val`/`test`；严禁加载任何在完整 DanceTrack `train` 预训练过的权重（`r50_deformable_detr_coco_dancetrack.pth`、`r50_deformable_detr_motip_dancetrack.pth`）。
- **明确决策出口（Stage E 后停在何处）：**
  - **通过底座门槛（`DETR_TRAIN32_CLEAN` 在 `dev8` 上游默认 `DET_THRESH` 下 `DetA >= 72.0` 且较 `COCO` 初始 `>= +8.0`、至少 `7/8` 段胜出）：** 将权重 SHA256 与检测基线封存为后续 **`S18` 洁净追踪基准与 `Route A` 归因的唯一合法共用起点**，交回研究端撰写并冻结 `S18` 任务书。
  - **未达门槛：** 停在 Stage E，结合曲线、阈值敏感性诊断（不改权重）交回研究端决定是否调整单帧检测调度或继续微调 epoch，绝不自动进入追踪实验。

## 科学设计与执行细节

- **可否定验证问题：**
  - 在严禁接触 `dev8`（零图像重叠）的前提下，按上游 `MOTIP@ffc0e905` 的单帧检测预训练配方（`ONLY_DETR=True`，`configs/pretrain_r50_deformable_detr_dancetrack.yaml`）在 `motion_train32` 上对 COCO-only `Deformable-DETR` 进行单臂 6 卡微调，能否在 `<= 16h / 96 GPUh` 预算内把 `motion_dev8` 的检测底盘拉升至健康水平（`DetA >= 72.0`），从而消除“因检测极度欠收敛导致的假性密集切号”？
- **数据、GT 与防泄漏边界：**
  - 严格采用既有不可变划分 [dancetrack_motion_train_dev_v1_20261112.yaml](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml)（SHA256 `dd0b7fef...26ff`）：训练集仅 `motion_train`（`32` 段、`34,231` 帧），验证评估集为只读 `motion_dev`（`8` 段、`7,565` 帧）。
  - 训练输入严格核验 `set(train) ∩ set(dev8) = ∅`；评估时 GT 仅用于离线计算检测指标（TrackEval `DetA/DetRe/DetPr/LocA/TP/FP/FN` 及 COCO `AP/AP50` 若支持），零 GT 进入检测前向。需披露 `dev8` 已在 S10–S16 查看过，本轮只作固定末轮底座质量读数，不在 `dev8` 上选 epoch 或调阈值。
- **对照矩阵（2 组只读检测对照，仅 1 次 GPU 训练）：**
  1. **`DETR_COCO_INIT`（零训练起点对照）：** 直接评测官方 `r50_deformable_detr_coco.pth`（SHA256 `64865b1d...ba98`）在 `motion_dev8` 上的检测性能（0 训练步）。
  2. **`DETR_TRAIN32_CLEAN`（洁净 `train32` 单帧微调底座）：** 从完全同一 `r50_deformable_detr_coco.pth` 起步，`seed=13`，在 6 张允许物理卡（`1,2,3,4,6,7`，固定 UUID 白名单）按 Stage A 锁定的唯一 epoch 数跑单帧检测微调，固定保存最终末轮 checkpoint，在 `motion_dev8` 上做单次前向检测评估。
- **Stage A 算力自适应锁定规则（服务器实现并写入 `runtime_lock.json`）：**
  - 先读取 `/media/imc/data/mot-data/third_party/MOTIP/configs/pretrain_r50_deformable_detr_dancetrack.yaml` 与 `train.py`，核对 `ONLY_DETR` 入口与官方默认 `EPOCHS / LR / SCHEDULER_MILESTONES / BATCH_SIZE`（注意单帧 `ONLY_DETR` 通常显著快于 30 帧 clip MOTIP）。
  - 执行 6 卡 `10-step` 满载 smoke（记录逐 rank loss/grad 有限性 + 前后硬件健康）→ 执行 6 卡 `100-step` 测速并线性投影整轮耗时：
    - 从候选阶梯 **`[上游默认 epoch（如 20）, 15, 12, 10]`** 中，选择满足 **预期总墙钟 `<= 16.0h` 且预期总卡时 `<= 96.0 GPUh`** 的最大 epoch 数（若缩短 epoch，按 ~75%–80% 进度等比例调整 `SCHEDULER_MILESTONES`）；
    - 若连 `10 epochs` 投影都超过 `20.0h` 或 `120.0 GPUh`，**停止于 Stage A 并回传测速锁**，不得擅自降到欠拟合短训或修改批大小。

## 执行矩阵

| Stage | 输入与范围 | 服务器实现责任与指令 | 必须回传 | 通过条件 | 通过后 / 失败后 |
|---|---|---|---|---|---|
| **A：源码核查、6 卡 smoke 与周期锁定** | `MOTIP@ffc0e905` 预训练配置、`r50_deformable_detr_coco.pth`、`train32/dev8` | 读取上游 `pretrain_r50_deformable_detr_dancetrack.yaml` 与 `train.py`；验证 `COCO` SHA256 与 `train32∩dev8=∅`；执行 6 卡 `10-step` smoke 与 `100-step` 测速并从 `[默认, 15, 12, 10]` 锁定唯一 `epochs` 写入 `runtime_lock.json` | `source_audit.json`、`runtime_lock.json`、smoke 逐 rank 有限性记录、前后 GPU 检查 | GPU0/5 零暴露、新增内核错误为 `0`、预计耗时在硬上限内 | **自动进 B**；硬件报错或超预算立即停止 |
| **B：6 卡 `train32` 检测底座训练** | `motion_train32`（32 段，34,231 帧），`seed=13` | 使用 Stage A 锁定配方在物理 GPU `1,2,3,4,6,7` 运行完整 `ONLY_DETR` 训练，连续记录学习曲线、梯度范数与逐 rank 有限性；保存末轮权重及 SHA256 与 CPU 重载 `max_abs_diff=0` 核验 | 末轮 `epoch{N}.pth` 路径与 SHA256、`learning_curves.csv`、GPU 前后安全记录、完整步数覆盖 | 全步数 100% 有限、0 新硬件错误、重载 diff=`0` | **自动进 C** |
| **C：`dev8` 只读检测质量对照评测** | `DETR_COCO_INIT` vs `DETR_TRAIN32_CLEAN` 在 `dev8`（8 段，7,565 帧） | 单卡（物理 GPU1 UUID）用完全同一上游推理阈值与输入分辨率跑两次只读检测推理；导出 `DetA / DetRe / DetPr / LocA / TP / FP / FN`（及 COCO `AP/AP50` 若上游提供）与 `ms/frame` | 2 条总体行 + 16 条逐视频行、分层（拥挤 3 段 vs 其余 5 段）统计、GPU 前后检查 | 8/8 段与 7,565 帧 100% 覆盖、导出复算零误差 | **自动进 D/E** |
| **D/E：标准报告交付与停止交接** | A–C 全部产物 | 按 `report_bundle` 导出至 `reports/baselines/s17_clean_detr_foundation_20261203/`，运行完整校验与同家族自检；更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` | 完整报告包（`README.md`、`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`learning_curves.csv`、`checks.json`、`artifacts.json`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`） | `checks.json` 与 `artifacts.json` 全通过 | **严格停在 E，交回研究端锁 S18**；无授权不 commit/push |

- **预算与安全约束（物理 GPU0 与 GPU5 永久排除）：**
  - 唯一多卡白名单：`CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES` 固定为物理 **`1,2,3,4,6,7`** 的 UUID 列表；单卡评测仅用物理 **GPU1** UUID。每次 GPU 运行前后核对物理编号/PCI/UUID/占用与内核 Xid/PCIe 增量。
  - 目标预算：墙钟 `<= 16.0h` / 总卡时 `<= 96.0 GPUh`（硬上限 `20.0h / 120.0 GPUh`）；新增数据盘 `<= 25 GiB`（保留 `>= 50 GiB` 空闲）；每个工程阻断最多 `2` 次兼容性修复并保留失败目录。

## 回传和停止点

- **权威报告路径：** `reports/baselines/s17_clean_detr_foundation_20261203/`（权重、缓存与训练日志放 `/media/imc/data/mot-data/runs/s17_clean_detr_foundation_20261203/`）。
- **研究端凭 Git 要回答的两个问题：**
  1. 干净 `train32` 微调后的 `DETR_TRAIN32_CLEAN` 在未训练过的 `dev8` 上达到多少 `DetA / DetRe / DetPr`？是否明显越过 `DetA >= 72.0` 且克服了 `S16 c_v3` `DetA = 63.938` 欠收敛瓶颈？
  2. 拥挤三段（`0012 / 0020 / 0044`）与其余五段的检测召回/误检分布是否均衡健康，足以作为后续 **`S18` 洁净追踪对比（修正后 `DualScaleContext` + `Route A` 归因）** 的唯一共享初始权重？
- **最后允许自动执行步骤：** Stage E（报告导出与交接状态更新）。**明确禁止在本任务内运行**：任何 MOTIP 追踪训练、S16 代码重跑、multi-seed（`37/73`）、官方 `DanceTrack val/test`、`SportsMOT`、未授权的 `git commit / push`。
