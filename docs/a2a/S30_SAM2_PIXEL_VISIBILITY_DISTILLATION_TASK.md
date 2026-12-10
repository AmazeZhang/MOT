# S30 服务器实验任务书：跨范式 `SAM 2.1` 像素级可见性蒸馏与教师-学生闭环

> 服务器执行状态（2026-12-10）：**`STOPPED_PARTIAL`**（A0 与 A1 5 段诊断通过 4/5 项，`projected_mask_stage_b_hours = 3.0189h > 3.000h` 触发 `A1_TEACHER_MASK_GATE_NOT_MET` 按门止损停机；Stage B–D 全部 `NOT_RUN`；已完成 Stage E 报告导出与只读审阅 `EXPERIMENT_AUDIT=PASS / claim_supported=no`，不自动提交推送）。详见[当前交接](LATEST.md)与[部分报告](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/README.md)。冻结设计版本不改写为执行结果。

- **任务 ID / 协议 ID**：`s30_sam2_pixel_visibility_distillation_20261210`
- **版本冻结协议**：[s30_sam2_pixel_visibility_distillation_20261210.yaml](../../manifests/protocols/s30_sam2_pixel_visibility_distillation_20261210.yaml)（`version: 1`，状态 `DESIGN_READY_NOT_RUN`）
- **遵循契约**：[experiment_task_contract.md](../experiment_task_contract.md) · [experiment_reporting.md](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
- **前序定位**：S27 确立轻量单次前向共享特征 **`B2_PAFPN_RT`（`356K` 参数、`19.40 FPS / 0.755 GiB`、官方 DanceTrack `test35 = 61.80 HOTA`、`+5.20` vs `B0`、`+1.80` vs `B1`）** 为本项目核心实时王牌；S24 暴露了其唯一跨视角短板——**`SportsMOT` 排球高俯拍子集因 `y2` 下边界透视遮挡伪标签失效而三种子全降 `-1.145 HOTA`**；S28/S29 已按协议止损关闭冻结/联合 `R50-DETR MOTIP` 支线。本轮 **S30** 严格零检测重训，启动**基础模型 `SAM 2.1` 像素级可见性蒸馏（Teacher–Distillation–Student）**，一次性解决跨视角失效边界、补齐像素可见性机理定量证据，并在同一冻结检测底座上建立 `SAM 2.1 Teacher → Distilled 356K Student` 效率-精度前沿。

---

## 1. 核心科学问题与许可主张边界

- **核心问题**：将仅在**训练期离线运行**的冻结基础视频分割模型 **`SAM 2.1`（`sam2.1_hiera_small`）** 产出的**互斥多目标像素级可见性软掩码**，蒸馏至**推理零改动、零外挂 `SAM 2.1`、仅 `356,482` 参数的 `B2_PAFPN_RT`**（替换原有 `y2` 透视下边界启发式伪标签），能否：
  1. **修复跨视角失效（主张 1 · SportsMOT `val45` 三种子）**：在严格同架构/同特征/同训练配方（`B1_PAFPN_RT` vs `B2_PAFPN_RT_Y2` vs `B2_PAFPN_RT_SAM2_DISTILL`）下，把 `SportsMOT` 排球子集相对 `B2_Y2` 拉升 **`>= +0.80 HOTA`**（`3/3` 种子全胜）且消除相对 `B1` 的负增益（`Volleyball(SAM2_DISTILL) >= Volleyball(B1) - 0.15`），同时提升 `SportsMOT` 45 段总体 HOTA；
  2. **稳守并冲击主基准（主张 2 · DanceTrack `val25` 三种子 + 条件打包 `test35`）**：在零推理开销（物理 GPU 1 `>= 18.0 FPS / ~0.755 GiB`）前提下，于 DanceTrack `val25` 匹配或超越 S27 `B2_PAFPN_RT_Y2 (59.607 ± 0.583)`；
  3. **给出铁板钉钉的像素可见性机理证明与教师上界参照（主张 3）**：在 11 段留出 `val` 序列上定量证明 `B2_SAM2_DISTILL` 预测的 `7×7` 可见性图与 `SAM 2.1` 像素掩码对齐度（L1 / AUROC）显著优于 `B2_Y2`，并在同冻结 S26 `YOLOX-X` 检测上实测零 GT 在线 `SAM 2.1` 教师参照 `TEACHER_YOLOX_SAM2_REF`。
- **许可与禁用表述边界**：
  - 所有 SportsMOT 实验均沿用 S24 冻结 S21 `YOLOX-X` 检测器，必须显式标注 **`CROSS_TRACKING_DETECTOR_TRANSFER`**（不冒充 SportsMOT 纯净竞赛榜单）；
  - `SAM 2.1` 在学生组 **严格仅用于训练集离线伪标签生成与留出 `val` 离线机理诊断**，学生推理期绝对零调用 `SAM 2.1`；
  - 本轮为 1 轮决定性验证，若未过门直接按协议止损归档，不陷入无止境调参。

---

## 2. 硬件与环境安全红线（绝对遵守）

- **永久禁用物理 GPU 0 与 GPU 5**：所有探测、安装验证、提取、训练、评测与测速均必须使用白名单 UUID 绑定的物理 GPU **`1,2,3,4,6,7`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）：
  - `1: GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`
  - `2: GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d`
  - `3: GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b`
  - `4: GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05`
  - `6: GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d`
  - `7: GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c`
- **环境隔离红线（重要：服务器目前无 `SAM 2` 环境）**：
  - **严禁修改或升级现有 MOT 主环境**（当前 `torch 2.2.2` / `torchvision 0.17.2` / YOLOX / TrackEval 均已验证稳定）；
  - **Stage A0 必须在数据盘 `/media/imc/data/mot-data/envs/sam2` 下新建独立隔离环境**（Python 3.10/3.11 + `torch >= 2.5.1` CUDA 12.1 + 官方 `https://github.com/facebookresearch/sam2` 克隆至 `/media/imc/data/mot-data/third_party/sam2`）；若 `nvcc` 版本不匹配可设置 `SAM2_BUILD_CUDA=0` 跳过可选 `_C` 后处理扩展，只要 Stage A0 物理 GPU 1 冒烟输出有限掩码即可；
  - 所有 `B1/B2_PAFPN_RT` 训练、标定、推理与 TrackEval 评测继续运行在**完全未动的原 MOT 主环境**中；
  - 若官方权重（`sam2.1_hiera_small.pt`，备用 `sam2.1_hiera_base_plus.pt`，保存至 `/media/imc/data/mot-data/weights/sam2/`，同时支持 Meta 官方 URL 与 HuggingFace `facebook/sam2.1-hiera-small` 镜像）因网络或网关受阻无法获取，立即以 **`BLOCKED_UNAVAILABLE_SAM2_ASSET`** 干净中止并回报原因，不空耗 GPU。
- **预算与硬停**：总墙钟 `<= 10.0h`、总卡时 `<= 45.0 GPUh`、数据盘新增 `<= 35.0 GiB`；单阶段最多 `2` 次常规环境/工程修复（保留全部尝试记录）；遇到任何 Xid / PCIe 异常 / 掉卡 / NaN 立即停机。

---

## 3. 实验条件、受控对照与方法实现契约（服务器端负责脚本实现并锁哈希）

> 以下脚本尚未在本地编写，由服务器端按本契约实现并记录源码哈希至 `runtime_lock.json`（尽量复用 `scripts/s26_trackers.py`、`scripts/s27_pair.py`、`scripts/s24_assets.py` 已验证组件）。

### 3.1 `SAM 2.1` 离线互斥多目标像素可见性提取规范（训练期与离线诊断专用）
1. **分块多目标视频传播（`SAM2VideoPredictor`）**：
   - 将训练序列按 `chunk_len = 150` 帧、`overlap = 16` 帧切块，开启 `bf16` 与 `offload_video_to_cpu=True`（确保单卡峰值显存 `<= 18 GiB`）；
   - 在每个块内，对每个活跃 GT 轨迹选取块内**最不遮挡的最早帧**（最小化与同帧其他 GT 框的最大 IoU，平局取最早帧），用其 GT 框向 `SAM2VideoPredictor` 添加初始提示并向前后传播全块；
   - **像素级互斥归属**：在每个监督帧（`FRAME_STRIDE = 2`，与 `PairTrainDataset` 完全对齐），像素 $(u, v)$ 归属 GT 目标 $g$ 当且仅当 $L_g(u, v) > 0$ 且 $L_g(u, v) = \max_k L_k(u, v)$（多目标互斥竞争，自然去除背景与前方遮挡者像素，**彻底摆脱 `y2` 视角假设**）；
   - **空掩码兜底**：若某无遮挡 GT 目标（同帧最大邻居 IoU `< 0.05`）的传播掩码框内覆盖率 `< 0.02`，仅对该单帧单框调用 `SAM2ImagePredictor` 重新生成前景掩码并计入 `fallback_count`，**严禁回退至 `y2` 启发式**；
   - **紧凑存储与精确池化**：每个监督帧仅按 GT 框保存低占用 `28×28`（或 `14×14`）`uint8` 互斥掩码裁剪（全 85 段训练视频总计仅 `~100–300 MB`），训练采样时将匹配到 GT $g_i$ 的检测框 $d_i$ 映射至精确 `7×7` 网格并计算每格像素占比 $v^{\text{SAM2}}_{i,r,c} \in [0, 1]$。

### 3.2 严格受控的学生对比组（全量 `356K` 单次前向 `PAFPN_RT`）
- **完全冻结的公共架构与配方**：精确沿用 S26/S27 `TemporalAssociation(dim=256)`（`WIDTH=128, HISTORY=4, MAX_GAP=12, MAX_AGE=30, EPOCHS=6, LR=3e-4, BATCH=3, FRAME_STRIDE=2`，损失权重 `association=1.0, contrastive=0.5, visibility=0.35, separation=0.1`，含完全相同的 `cut_paste` 列遮挡增强与 `STRICT_HIGH_EMIT` 留出尾帧惩罚标定）；
- **唯一变量**：可见性监督目标 `target_vis`（`F.binary_cross_entropy_with_logits` 原生支持 `[0, 1]` 连续软标签，零新增参数、零推理修改）：
  1. **Track 1 — SportsMOT `train45 → val45`（`seeds 13, 37, 73`，冻结 S21 `YOLOX-X` + 冻结 S26 `pafpn_proj.pt`）**：
     - `B0_OCSORT_USEBYTE`、`B0_KALMAN_MATCHED`
     - `B1_PAFPN_RT`（`356,353` 参数，无掩码）
     - `B2_PAFPN_RT_Y2`（`356,482` 参数，`y2` 透视伪标签）
     - **`B2_PAFPN_RT_SAM2_DISTILL`**（`356,482` 参数，`SAM 2.1` 像素级可见性软标签蒸馏，推理零 `SAM 2.1`）
     - 标定严格使用 `train45[::9]` 末 128 帧，**零 `val45` 调参**；必须同时输出 45 段总体 `COMBINED_SEQ` 及 **篮球 / 足球 / 排球** 三项分层指标。
  2. **Track 2 — DanceTrack `train40 → val25`（`seeds 13, 37, 73`，直接复用 S26 冻结 `PAFPN` 缓存与 S27 核验基线）**：
     - 核验并复用 S27 `B0_OCSORT_USEBYTE`、`B0_KALMAN_MATCHED`、`B1_PAFPN_RT`（`57.064 ± 0.115`）、`B2_PAFPN_RT_Y2`（`59.607 ± 0.583`）；
     - 训练并评测 **`B2_PAFPN_RT_SAM2_DISTILL`**（`seeds 13, 37, 73`，`train40[::8]` 640 帧 `STRICT_HIGH_EMIT` 标定，零 `val25` 调参），并实测物理 GPU 1 `batch=1` 在线 FPS 与峰值显存。

### 3.3 机理对齐评测与教师上界参照
1. **Track 3 — 11 段留出 `val` 离线像素可见性对齐诊断**（排序前 5 段 DanceTrack `val25` + SportsMOT `val45` 每项运动前 2 段共 6 段）：
   - 离线用 `SAM 2.1` 生成像素可见性参照掩码（**严禁在任何跟踪推理中读取**），逐格对比 `B2_PAFPN_RT_Y2` vs `B2_PAFPN_RT_SAM2_DISTILL` 预测的 `7×7` 掩码与 `SAM 2.1` 参照的 `L1`、`BCE`、`Pearson r`、`AUROC` 及遮挡/未遮挡对比度（总体 + 排球专项），并导出 `6` 例遮挡前/中/后 `7×7` 紧凑数值热力图案例 JSON。
2. **Track 4 — 零 GT 在线教师上界 `TEACHER_YOLOX_SAM2_REF`**（DanceTrack `val25`，同冻结 S26 `YOLOX-X` 检测 `conf >= 0.45`）：
   - 在 `sam2` 隔离环境中实现简洁的零 GT 在线 `SAM 2.1` 掩码传播跟踪器（`SAM2VideoPredictor` 传播活跃轨迹掩码 → 匈牙利掩码-框覆盖/IoU 匹配 `>= 0.30` → 未匹配高分框 `>= 0.60` 注册新目标 → 丢失 `max_age=30` 退休），输出官方 TrackEval 指标与物理 GPU 1 `batch=1` 端到端 FPS/显存（若 6 卡推算超过 `2.0h` 墙钟，按协议退守前 10 段排序 `val25` 并明确标注子集口径）。

---

## 4. 执行顺序、自动化硬门与停机规则

| 阶段 | 核心内容 | 硬门 / 止损条件 | 过门后是否自动继续 |
| :--- | :--- | :--- | :--- |
| **Stage A0** | GPU 0/5 排除预检 + 冻结 S21/S24/S26/S27 资产校验 + `/media/imc/data/mot-data/envs/sam2` 隔离环境安装 + `sam2.1_hiera_small.pt` 获取与 GPU 1 10 帧冒烟 | 网络阻断则标 `BLOCKED_UNAVAILABLE_SAM2_ASSET` 停机；GPU 1 冒烟须零报错且掩码有限 | **自动继续 Stage A1** |
| **Stage A1** | 5 段诊断训练序列（2 DanceTrack + 3 SportsMOT 三运动各 1 段）`SAM 2.1` 掩码质量与 `y2-vs-SAM2` 分歧审计 | 无遮挡覆盖率在 `[0.25, 0.90]`、高遮挡比无遮挡至少低 `0.05`、零 NaN、6 卡预计 Stage B `<= 3.0h` | **自动继续 Stage B** |
| **Stage B** | 6 卡并发提取 SportsMOT `train45` + DanceTrack `train40` + 11 段诊断集离线 `SAM 2.1` 可见性；提取 SportsMOT `train45/val45` 冻结 S21 `PAFPN` 特征 | 全序列覆盖率 100%、零 GT 泄露至 `val` 特征缓存、磁盘新增 `<= 35 GiB` | **自动继续 Stage C** |
| **Stage C** | 并发训练与评测 SportsMOT `val45`（3 种子 5 臂）与 DanceTrack `val25`（3 种子 `B2_SAM2_DISTILL` + GPU 1 测速） | 全量 `seeds 13/37/73` 与分项指标齐全 | **自动继续 Stage D** |
| **Stage D** | (D1) 11 段可见性对齐诊断；(D2) `TEACHER_YOLOX_SAM2_REF` 上界与测速；(D3) **条件打包 DanceTrack `test35`** 3 份 CodaBench ZIP（若 `val25 >= 59.50` 且满足 `val25 >= 59.607` 或 SportsMOT 跨视角修复过门，绝不自动上传） | `test35` ZIP 满足 35 段 / 38,551 帧、零 GT、`0003` 200 帧物理截断校验 | **自动继续 Stage E** |
| **Stage E** | 导出完整报告包至 `reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/`，运行确定性核验与同家族语义审阅（`EXPERIMENT_AUDIT.md` / `CLAIMS_FROM_RESULTS.md`），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 并**停止** | 禁止自动 `git commit / push` 或上传 CodaBench | **停机交还研究端** |

---

## 5. 预设晋级门（两项核心论文主张）

1. **主张 1（SportsMOT 跨视角排球修复门）**——同时满足以下三项记 `PASS`：
   - 排球 3 种子均值 `HOTA(B2_SAM2_DISTILL) - HOTA(B2_Y2) >= +0.80` 且 **`3/3` 种子全胜 `B2_Y2`**；
   - 排球 3 种子均值 `HOTA(B2_SAM2_DISTILL) >= HOTA(B1_PAFPN_RT) - 0.15`（彻底消除原 `-1.145` 崩溃）；
   - SportsMOT 45 段总体 3 种子均值 `B2_SAM2_DISTILL` 胜 `B1_PAFPN_RT`（`3/3` 种子全正）且 `>= B2_Y2 + 0.30`。
2. **主张 2（DanceTrack `val25` 确认门）**：
   - `PASS_IMPROVED`：3 种子均值 HOTA `>= 60.10`（超 S27 `B2_Y2 59.607` 至少 `+0.50`）、超 `B1_PAFPN_RT >= +2.50`（`3/3` 全正）、GPU 1 `>= 18.0 FPS`；
   - `PASS_PARITY_WITH_VOLLEYBALL_REPAIR`：主张 1 通过且 DanceTrack `val25` 3 种子均值 `>= 59.50`、可见性对齐指标全面优于 `B2_Y2`、GPU 1 `>= 18.0 FPS`。
3. **主张 3（机理对齐）**：11 段离线诊断中 `B2_SAM2_DISTILL` 在排球 `L1` 低于 `B2_Y2` 且总体细胞级 `AUROC` 高于 `B2_Y2`。

---

## 6. 必须回传的报告包工件清单

置于 `reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/`（大文件、权重、掩码缓存与提交 ZIP 仅留数据盘 `/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_20261210/` 与 `/media/imc/data/mot-data/submissions/s30/`）：
- `README.md`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`
- `preflight.json`、`runtime_lock.json`（含 `sam2` 隔离环境信息、仓库 commit 与权重 SHA-256）、`teacher_mask_audit.json`
- `aggregate_metrics.csv`（全精度 SportsMOT 总体 + 三运动分层 + DanceTrack `val25` 全条件/全种子 + `TEACHER_YOLOX_SAM2_REF`）
- `per_sequence_metrics.csv`、`seed_summary.csv`、`efficiency_frontier.csv`（完整 Teacher-vs-Student 效率前沿）
- `visibility_alignment.json`（11 段像素可见性对齐指标与 6 例 `7×7` 数值案例）、`decision.json`、`checks.json`、`artifacts.json`、`test35_submissions.json`（若触发 D3）
