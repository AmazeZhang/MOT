# S20：无泄漏 `motion_train32` 洁净 `YOLOX-X` 检测底座预训练与零训练 `OC-SORT` 基准

> 当前执行状态为 `COMPLETED`。[当前交接](LATEST.md) · [S20 报告](../../reports/baselines/s20_clean_yolox_foundation_20261207/README.md)
> 冻结协议：[s20_clean_yolox_foundation_20261207.yaml](../../manifests/protocols/s20_clean_yolox_foundation_20261207.yaml)。
> 前置依据：[S19 收尾报告](../../reports/feasibility/s19_converged_warm_motip_20261205/README.md) · [S17 R50-DETR 底座](../../reports/baselines/s17_clean_detr_foundation_20261203/README.md) · [G1 OC-SORT 清单](../../manifests/detections/ocsort_yolox_dance_val.yaml) · [OC-SORT 上游锁](../../manifests/upstreams/oc_sort.yaml)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

## 身份与决策

- **Task ID / 版本 / 日期：** `S20`（`s20_clean_yolox_foundation_20261207`） / v1 / 2026-12-07。
- **硕士论文科研转向与路线定位：**
  - `S19` 已通过 6 轮充分收敛对照干净证伪“在原版 `R50-Deformable-DETR` 上叠加 `DualScaleContext + InfoNCE + Occlusion-Drop`”路线（差距从 `+7.154` 缩至 `+1.036 < 1.5` 门槛，`STOP_AT_FROZEN_NUMERIC_GATE`），核心瓶颈被明确锁定为 **`train32` 下的 `R50-DETR` 检测底盘严重偏弱（`DetA ~ 64`, `0020/0044` 仅 `45–49`）**，远低于 `T2_TH040` 的 `YOLOX` 检测底盘（`DetA = 81.394`）。
  - 本轮 **`S20` 执行路线一（建立严格零泄漏 `YOLOX-X` 强检测底座）**：利用服务器已固定签出的 `OC_SORT@bb2f686` 上游训练入口与官方 **COCO-only `yolox_x.pth`**，严格仅在 `motion_train32`（`32` 段、`34,231` 帧）微调一版 **`YOLOX_TRAIN32_CLEAN`**；随后零训练运行原版 `OC-SORT` 作为 `dev8` 底座标尺，并导出干净检测缓存与错因解剖，为下一跳 **路线二（`2A 失配断片时空重锚定` 或 `2B 局部遮挡可见性代理与中心漂移解耦`）** 奠定 `DetA >= 75+`、所有方法共享同一干净检测流的绝对公平研究平台。
- **允许主张与不允许主张：**
  - 允许主张：仅在 `train32` 微调后的洁净 `YOLOX-X` 在未见 `dev8` 上相对 `COCO` 起点与 `S17 R50-DETR` 的检测质量与耗时对比，以及在固定洁净 `YOLOX` 检测流上零训练 `OC-SORT` 的闭环基准与错因分布。
  - 不允许主张：**本轮不包含新关联方法创新主张**；严禁加载任何已在全量 `DanceTrack train` 预训过的权重（`bytetrack_dance_model.pth.tar` / `ocsort_dance_model.pth.tar`, SHA256 `b8d1afba...`）；禁止未审先启动 `S21` 关联训练或评估 `val25`/`test35`。
- **明确决策出口：**
  - **通过底座门（`YOLOX_TRAIN32_CLEAN` 在 `dev8` 达到 `DetA >= 75.0`、拥挤三段 `DetA >= 66.0` 且至少 `6/8` 段胜过 S17 `R50-DETR`）：** 正式归档干净检测底座与 `dev8` 缓存（可选同步缓存 `train32` 检测），立刻基于 `OC-SORT` 错因分布冻结并启动 **S21 路线二（2A 或 2B）**；
  - **未达底座门或超预算：** 停在 Stage E（或 Stage A），交回研究端审查 `YOLOX` 训法或评估路线 1 替代骨干（`DEIM`）。

## 科学设计与执行细节

- **数据源、防泄漏与初始化：**
  - 官方初始化权重：下载/校验 Megvii 官方 COCO-only **`yolox_x.pth`**（`https://github.com/Megvii-BaseDetection/storage/releases/download/0.0.1/yolox_x.pth`），保存至数据盘并冻结其 SHA256 至 `runtime_lock.json`（确认不含任何 DanceTrack 训练数据）。
  - 训练标注建设（零 `dev8` 泄漏硬铁律）：严格基于 [dancetrack_motion_train_dev_v1_20261112.yaml](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml) 的 `motion_train`（`32` 段、`34,231` 帧）生成仅含该 32 段图像的 COCO-person 训练标注 JSON，在程序化断言中强制校验证实 `dev8`（`8` 段、`7,565` 帧）图像数量为 **`0`**、序列交集为空。
- **Stage A 源码核查与预算自适应锁定规则（服务器落实）：**
  1. 定位并审计 `OC_SORT@bb2f686` 源码树中的 DanceTrack YOLOX-X 配置文件与训练入口（以及 `mot-det` 等可用环境依赖）；验证 `train32` JSON 与 `COCO` 权重 SHA256。
  2. 执行 6 卡（物理 GPU `1,2,3,4,6,7` 固定 UUID 白名单，严格排除 GPU0 与 GPU5）`10-step` smoke + `100-step` 测速，按阶梯 **`[上游默认 max_epoch, 12, 10, 8, 6]`** 选择满足 **总墙钟 `<= 10.0h` 且总卡时 `<= 60.0 GPUh`** 的最大 epoch（若缩短 epoch，等比例缩放 `no_aug_epochs` 与 `warmup_epochs`，并按 YOLOX 线性尺度规则记录全局 batch 与学习率）。若连 `6 epochs` 均超过 `14.0h / 84.0 GPUh` 则停在 Stage A。
- **Stage C `dev8` 评测口径（双阈值检测 + 零训练 `OC-SORT`）：**
  1. 用物理 GPU1 对 **`YOLOX_COCO_INIT`** 与 **`YOLOX_TRAIN32_CLEAN`（固定末轮权重）** 各做一次 `dev8` 推理（`input_size=[800, 1440]`, `conf=0.10, nms=0.70`），**把两份 `dev8` 原始检测缓存（`conf>=0.10`）持久化保存至数据盘**；
  2. 离线用 TrackEval 对检测分别统计 **`conf >= 0.30`（与 S17 同口径对照）** 与 **`conf >= 0.60`（与 OC-SORT 首轮关联口径对齐）** 下的 `DetA / DetRe / DetPr / LocA / TP / FP / FN`，分列拥挤 3 段与其余 5 段；
  3. 同一 `dev8` 缓存上直接运行未改动的 `OC_SORT@bb2f686`（`det_thresh=0.60`, `iou_threshold=0.30`, `delta_t=3`, `inertia=0.20`, `use_byte=False`），计算完整 `TrackEval` `HOTA / AssA / IDF1 / MOTA / IDSW / FP / FN / Frag` 与 CLEAR 错因分解（失配重获断片 `newborn` vs 重叠干扰互换比例）。
  4. （若训练加评测总耗时仍远低于预算，可顺带以 GPU1 导出 `YOLOX_TRAIN32_CLEAN` 在 `train32` 32 段上的检测缓存供后续 S21 直接复用，禁止污染训练！）

## 执行矩阵

| Stage | 输入与范围 | 服务器实现责任与指令 | 必须回传 | 通过条件 | 通过后 / 失败后 |
|---|---|---|---|---|---|
| **A：源码、`train32` JSON 与 6 卡测速锁** | `OC_SORT@bb2f686`、`yolox_x.pth` (COCO)、`train32/dev8` | 核实 `OC_SORT` 训练配置与环境依赖；下载校验 COCO-only `yolox_x.pth`；生成纯 `train32` COCO JSON 并断言 `dev8` 重叠为 `0`；执行 6 卡 `10-step` smoke + `100-step` 测速锁定 epoch 写入 `runtime_lock.json` | `source_audit.json`、`runtime_lock.json`、10 步/100 步记录、GPU 前后检查 | `train32∩dev8=∅`、GPU0/5 零暴露、零硬件报错、在预算内 | **自动进 B**；报错或超限即停 |
| **B：6 卡 `train32` `YOLOX-X` 训练** | `motion_train32`（`34,231` 帧，`seed=13`），物理 GPU `1,2,3,4,6,7` | 运行 Stage A 锁定配方完整训练 **`YOLOX_TRAIN32_CLEAN`**；记录学习率/损失曲线与全步数有限性，保存末轮权重 SHA256 与 CPU 零差重载核验 | `learning_curves.csv`、末轮权重路径与 SHA256、GPU 前后健康检查 | 100% 步数有限、零新硬件错误、重载 diff=`0` | **自动进 C** |
| **C：`dev8` 检测缓存、双阈值统计与 `OC-SORT` 闭环** | `YOLOX_COCO_INIT` vs `YOLOX_TRAIN32_CLEAN`，`dev8`（7,565 帧） | GPU1 导出 `conf>=0.10, nms=0.70` 检测缓存并计算 `0.30/0.60` 检测指标；运行原版 `OC-SORT@0.60` 跑通 `dev8` 闭环 TrackEval 与同期比较 | `aggregate_metrics.csv`、`per_sequence_metrics.csv`、检测缓存 SHA256 | 8/8 段与 7,565 帧完整、推理零 GT、导出零误差 | **自动进 D/E** |
| **D/E：错因剖解、导出与停止交接** | A–C 全部产物 | 导出与 `S17 (DetA=67.219)` / `S19 (HOTA=49.457)` 对比表、CLEAR 错因分布与 `2A/2B` 机会数统计至 `reports/baselines/s20_clean_yolox_foundation_20261207/`；更新 `README` / `progress_log` / `LATEST` | 完整报告包、`diagnostics.json`、`checks.json`、`artifacts.json`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md` | 全校验 PASS | **严格停在 E，交回研究端锁 `S21 路线二`**；不自动 commit/push |

- **预算与安全约束：** 严格禁用物理 **GPU0 与 GPU5**，仅用固定 UUID 白名单物理 GPU `1,2,3,4,6,7`（单卡评测 GPU1）；目标预算墙钟 `<= 10.0h` / 卡时 `<= 60.0 GPUh`（硬上限 `14.0h / 84.0 GPUh`），新增存储 `<= 30 GiB`（保留 `>= 50 GiB` 空闲），兼容性修复上限 `2` 次。

## 回传和停止点

- **权威报告路径：** `reports/baselines/s20_clean_yolox_foundation_20261207/`（权重、缓存与训练日志放 `/media/imc/data/mot-data/runs/s20_clean_yolox_foundation_20261207/`）。
- **研究端凭 Git 要回答的两个核心问题：**
  1. `YOLOX_TRAIN32_CLEAN` 是否跨越 `dev8 DetA >= 75.0`（及拥挤三段 `>= 66.0`），真正解放 `0020/0044` 漏误检限制？
  2. 在这份干净 `YOLOX` 检测底座上，零训练 `OC-SORT` 的 `HOTA / AssA / IDSW` 处于什么高度，剩余关联错误更指向 **2A（失配重获 `newborn` 分裂重锚定）** 还是 **2B（高交叠局部遮挡可见性/偏移）**？
- **最后允许自动步骤：** Stage E 报告交付；严禁自动开启 `S21` 关联训练、`val/test` 评测或 `commit/push`。
