# S21：路线一第 2 轮收官冲刺——洁净 `YOLOX-X` 底座强化与 `OC-SORT + Byte` 标定

> 当前执行状态为 **`NOT_RUN / DESIGN_READY_SERVER_IMPL_ASSIGNED`**（仅提交任务与冻结协议，S21 运行脚本由服务器端基于 S20 已验证源码实现并锁入 `runtime_lock.json`）。
> 冻结协议：[s21_clean_yolox_foundation_v2_20261207.yaml](../../manifests/protocols/s21_clean_yolox_foundation_v2_20261207.yaml)。
> 前置依据：[S20 权威报告](../../reports/baselines/s20_clean_yolox_foundation_20261207/README.md) · [S20 学习曲线](../../reports/baselines/s20_clean_yolox_foundation_20261207/learning_curves.csv) · [S20 错因诊断](../../reports/baselines/s20_clean_yolox_foundation_20261207/diagnostics.json) · [S17 报告](../../reports/baselines/s17_clean_detr_foundation_20261203/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 身份、问题与防陷入止损边界

- **Task ID / 版本 / 日期：** `S21`（`s21_clean_yolox_foundation_v2_20261207`） / v1 / 2026-12-07。
- **S20 复盘暴露的两个可修根因：**
  1. `S20` 从 80 类 COCO 权重重置单类分类头后在 `motion_train32` 仅训练 `12` 轮（训练耗时 `3.01h`、`18.666 GPUh`，远低于 `60 GPUh` 预算），且第 10 轮开启 `no_aug + L1` 时余弦 LR 已退化至 `1.6e-5 -> 9.375e-6` 谷底（`loss` 末步 `1.038` 仍在下行），却已经拿到 `DetA@0.30 = 72.953`（拥挤三段 `65.859`，仅差 `0.141` 过 `66.0` 门；相对 S17 `R50-DETR` `7/8` 胜出、`+5.734` 点）。
  2. `S20` 缺少密集遮挡行人预训练（标准 `OC_SORT/ByteTrack` 的 `8–12` 轮配方依托 `CrowdHuman + MOT17` 单类行人预训练），导致拥挤三段 `DetRe@0.60` 仅 `69.033%`；同时 `OC-SORT` 仅在 `det_thresh=0.60, use_byte=False` 下丢弃全部 `[0.10, 0.60)` 框，使拥挤三段 `AssA` 反跌 `-2.819`、全局 `1,070` 次 IDSW 中 `89.07%` 发生于断链后（`953`）且 `70.56%` 伴随 `IoU>=0.30` 竞争（`755`）。
- **本轮命题与硬止损规则（路线一 `YOLOX-X` 最后一轮）：**
  - 本轮直接检验通过 **(1) 干净 `CrowdHuman+MOT17` 行人预训练初始化（`bytetrack_x_mot17.pth.tar`，0 帧 DanceTrack）** 与/或 **(2) 充分微调日程（`24` 轮 COCO 起步、`no_aug=5`、`min_lr_ratio=0.10`、混合精度提速提 batch）**，能否把洁净 `train32 -> dev8` 检测底座稳定推过 **`DetA >= 75.0`、拥挤三段 `DetA >= 66.0`、`>= 6/8` 胜过 S17**；同时在同一干净检测流上量化原生 `OC_SORT (use_byte=False vs True)` 与 `0.45` 的零训练跟踪边界。
  - **严格止损（Round 2 Exit）：** 若 S21 仍未同时满足 `DetA >= 75.0` 与 `crowd_three >= 66.0`，**立刻永久终止 `YOLOX-X` 检测调优**（禁止再开 S22 检测微调），由研究端直接决定切向 `DEIM` 或冻结当前最优洁净检测底座进入路线二（`2A/2B`）。
- **允许主张 / 禁止事项：**
  - 允许：洁净初始化与充分日程对未见 `dev8` 检测质量及零训练 `OC-SORT/Byte` 基线的影响评估。
  - 禁止：加载任何包含 DanceTrack `train40` 的权重（`bytetrack_dance_model.pth.tar` / `ocsort_dance_model.pth.tar`, SHA256 `b8d1afba...`）；禁止加入任何新关联模块；禁止多种子、禁止接触 `val25`/`test35`。

---

## 2. 服务器端设计落实与 Stage A 分支锁规则

> **代码实现责任说明：** 本地仓库已有 S20 已验证源码 [run_s20.py](../../scripts/run_s20.py)、[s20_pipeline.py](../../scripts/s20_pipeline.py)、[run_s20_eval.py](../../scripts/run_s20_eval.py)、[export_s20.py](../../scripts/export_s20.py)。请服务器基于上述模块实现 S21 运行脚本并完成 Stage A 锁，不得修改既有 `S20` 运行日志与产物。

### 2.1 初始化权重与零泄漏校验

1. **复用已验证 `COCO` 权重与 `train32` 标注：**
   - `yolox_x_coco.pth`（SHA256 `6ad4cc404c047ba882042debe946928207dc3c10692c1c7817780ca921625161`）与 S20 生成的 `motion_train32.json`（`32` 段、`34,231` 帧、`dev8_images=0`）直接校验哈希复用。
2. **Stage A 获取 `bytetrack_x_mot17.pth.tar`（限时 15 分钟 CPU 检查）：**
   - 来自官方 `FoundationVision/ByteTrack`（Google Drive ID `1P4mY0Yyd3PPTybgZkjMYhFri88nTmJX5`，训练源为 `CrowdHuman + MOT17 + Cityperson + ETHZ`，**0 帧 DanceTrack**；保留“上游文档支持、权重自身不带数据清单”的诚实局限声明）。
   - 必须校验：**SHA256 严格不等于 `b8d1afba08f801f3fe2cb122faf3fc9af6c7856405a0da94cf91cdd5eb9b3321`**，且能 `strict=True` 完整加载进单类别 `num_classes=1` 的 `YOLOX-X`（`0` 个跳过层）。
   - 若 15 分钟内无法下载或校验不通过：忠实记录原因，不卡死等待，直接按预定分支转入 **单臂 `YOLOX_COCO_EXT24_CLEAN`**。

### 2.2 精度 / Batch 与日程自适应阶梯

1. **精度与 Batch 阶梯（Stage A `10-step` smoke + `100-step` 测速锁定）：**
   - 优先顺序：`bf16_autocast (batch=24, 4/GPU)` → 若 OOM 或非有限则降级 `fp16_grad_scaler (batch=24, 4/GPU)` → 再退化 `fp32_tf32_matmul_and_cudnn (batch=12, 2/GPU)`。
   - **LR 线性缩放与最小学习率修复：** `lr = basic_lr_per_img * batch_global`（保持与 YOLOX 一致），并将 **`exp.min_lr_ratio = 0.10`**（替代默认 `0.05`），保证末段 `no_aug + L1` 定位精修拥有实际梯度更新幅度。
2. **双臂 / 单臂预算锁（目标 `<= 10.0h / <= 60.0 GPUh`，硬上限 `14.0h / 84.0 GPUh`）：**
   - **Arm 2（`YOLOX_MOT17CH_TRAIN32_CLEAN`）**：`bytetrack_x_mot17.pth.tar` 起步，阶梯 `[16, 12]` epochs，`warmup=1`，`no_aug=4`；
   - **Arm 1（`YOLOX_COCO_EXT24_CLEAN`）**：`yolox_x_coco.pth` 起步，阶梯 `[24, 20, 18]` epochs，`warmup=2`，`no_aug=5`；
   - **分支抉择规则：**
     - 若 `mot17ch` 权重就位且 `Arm 2 (16ep) + Arm 1 (24ep) + 评测` 预估 `<= 10.0h / 60.0 GPUh` → **先跑 Arm 2 再跑 Arm 1（双臂对称对照，均用锁定同一精度/batch）**；
     - 若 `mot17ch` 就位但双臂超 10h 预算 → **单跑 Arm 2**（优先从 `[16, 12]` 选最大可容纳轮数）；
     - 若 `mot17ch` 获取失败 → **单跑 Arm 1**（从 `[24, 20, 18]` 选最大可容纳轮数）。

### 2.3 Stage C 多阈值检测与原生 `OC-SORT + Byte` 标定

- 对本轮产出的 `1` 个或 `2` 个末轮 EMA 模型，在 **物理 GPU 1** 上各做一次 `dev8`（`8` 段、`7,565` 帧）推理缓存（`input_size=[800, 1440], conf=0.10, nms=0.70`），严格零 GT 访问。
- 检测指标报告 **`conf in [0.30, 0.45, 0.60]`** 的 `DetA / DetRe / DetPr / LocA / TP / FP / FN`（总览 + `crowd_three` + `other_five` + 逐视频）。
- 跟踪闭环同一缓存跑 3 组未改动的原生 `OC_SORT@bb2f686`：
  1. **`OCSORT_060_NOBYTE`**：`det_thresh=0.60, iou_threshold=0.30, delta_t=3, inertia=0.20, use_byte=False`（与 S20 完全同口径对比 `39.009` HOTA）；
  2. **`OCSORT_060_USEBYTE`**：`det_thresh=0.60, iou_threshold=0.30, delta_t=3, inertia=0.20, use_byte=True`（原生二阶段利用 `[0.10, 0.60)` 低分框，零新增参数）；
  3. **`OCSORT_045_NOBYTE`**：`det_thresh=0.45, iou_threshold=0.30, delta_t=3, inertia=0.20, use_byte=False`。
- **条件性 `train32` 缓存导出：** 仅当最优洁净底座跨过冻结底座门（`DetA >= 75.0` 于 `0.30` 或 `0.60`、`crowd_three >= 66.0`、相对 S17 `>= 6/8` 胜出）且剩余墙钟充足时，顺带用 GPU1 导出该模型在 `motion_train32`（`32` 段、`34,231` 帧）的原始检测缓存，供 **S22 路线二**直接起步。

---

## 3. 执行矩阵与 GPU 安全

| Stage | 输入与范围 | 服务器实现要点 | 通过门槛 | 后续流向 |
|---|---|---|---|---|
| **A：权重核验、精度/速度探针与运行锁** | `OC_SORT@bb2f686`、`yolox_x_coco.pth`、可选 `bytetrack_x_mot17.pth.tar`、`motion_train32.json` | 验证 `COCO` 与 `train32` 哈希；15 分钟内尝试下载并严格核验 `bytetrack_x_mot17`；6 卡 `10-step` 测 `bf16 -> fp16 -> fp32`；`100-step` 测速锁定精度、batch、`min_lr_ratio=0.10`、手臂与 epoch 写入 `runtime_lock.json` | 零 dev8 重叠、GPU0/5 零暴露、零硬件错误、在 `<=10h/60 GPUh` 内 | **自动进 B** |
| **B：6 卡 `train32` 微调** | 锁定手臂（Arm 2 / Arm 1 或单臂），`seed=13` | 6 卡物理 GPU `1,2,3,4,6,7` 运行训练，全步数有限性检查，末轮 EMA CPU 零差重载核验 | 100% 步数有限、零 GPU 错误、末轮权重校验通过 | **自动进 C** |
| **C：`dev8` 缓存与多阈值 / `OC-SORT+Byte` 评测** | B 阶段末轮 EMA 权重，`dev8`（7,565 帧） | GPU1 缓存 `conf>=0.10`（后检利用率瞬时超限按 30s 同门重查并保留原失败记录）；CPU 跑 `0.30/0.45/0.60` 检测指标与 3 组原生 `OC_SORT` 闭环及 CLEAR 分解；达门且预算允许则加导 `train32` 缓存 | 8/8 段 7,565 帧完整、推理零 GT、导出与 TrackEval 对账一致 | **自动进 D/E** |
| **D/E：历史对照、报告包与停止** | A–C 全部产物、S20/S17 参照 | 生成 `reports/baselines/s21_clean_yolox_foundation_v2_20261207/` 完整报告、审计与结论边界；更新 `reports/README.md`、`progress_log.md`、`LATEST.md` | 全检验 `PASS` | **严格停在 E，等研究端裁决 `S22 路线二` 或停机转向；不自动 commit/push** |

- **GPU 安全：** 严禁使用物理 **GPU0 与 GPU5**，仅使用 `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e,GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d,GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b,GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05,GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d,GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`），单卡评测用 GPU1，每次作业前后做映射/空闲/内核检查（对仅利用率的 postflight 波动允许 30 秒同门重查并保留首次失败记录）。
- **硬性产物目录：** 小摘要/CSV/JSON 提交到 `reports/baselines/s21_clean_yolox_foundation_v2_20261207/`；大型权重与检测缓存放入 `/media/imc/data/mot-data/runs/s21_clean_yolox_foundation_v2_20261207/`。
