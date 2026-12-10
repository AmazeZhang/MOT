# S31 服务器实验任务书：路线 2（`Hybrid-OC + B2_PAFPN_RT` 冲击轻量实时 SOTA）与路线 1（`SAM2` 纯前后遮挡机理闭环 + `MOT17` 第三基准）

- **任务 ID / 协议 ID**：`s31_hybrid_motion_occ_mechanism_and_mot17_20261210`
- **版本冻结协议**：[s31_hybrid_motion_occ_mechanism_and_mot17_20261210.yaml](../../manifests/protocols/s31_hybrid_motion_occ_mechanism_and_mot17_20261210.yaml)（`version: 1`，状态 `DESIGN_READY_NOT_RUN`）
- **遵循契约**：[experiment_task_contract.md](../experiment_task_contract.md) · [experiment_reporting.md](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
- **立项背景**：S27 确立了单次前向 `356K` 参数的 `B2_PAFPN_RT`（`19.40 FPS / 0.755 GiB`，DanceTrack `val25 59.607 ± 0.583` / 官方 `test35 61.80`），S30 v2 补齐了同模型在 `SportsMOT val45` 的 3 种子战绩（`59.575 ± 0.500`，胜 `B1 +1.404`，篮球 `+3.275`），并揭示了 `SAM 2.1` 人体剪影蒸馏将 `det_quality` 均值从 `0.804` 压至 `0.396` 导致闭环 `AssA` 下滑的解离现象。本轮 **S31 零检测器重训、零 `SAM 2.1` 重复提取**，一次打通硕士论文收官与冲刺轻量实时 SOTA 的三轨闭环。

---

## 1. 三轨实验设计与严格受控对照

### Track 1（路线 2 主攻 · 零模型重训）：`Hybrid-OC` 强实时运动前端 + `B2_PAFPN_RT`
- **动机**：S27 的 `B2_PAFPN_RT`（`test35 61.80`）运行在最朴素的线性卡尔曼基座（`B0_KALMAN_MATCHED = 54.270`）上，缺失 `OC-SORT / Hybrid-SORT` 的关键零参数运动与恢复机制。
- **前端升级契约（零额外网络参数、零检测重训、保留 `STRICT_HIGH_EMIT` 与严格因果性）**：
  1. **`HMIoU`（高度调制 IoU）**：`IoU * h_overlap_ratio`，用纵向高度交并比增强深度层次区分；
  2. **`OCM`（观测中心动量，`delta_t=3, inertia=0.20`）**：基于最近真实观测计算运动方向一致项，加权进入第一阶段高分匹配；
  3. **`ORU`（观测中心虚拟重更新）**：轨迹跨遮挡缺口重连时，在末次观测与新观测间线性插值虚拟框回填更新卡尔曼状态；
  4. **`TCM`（轨迹置信度一致项）**：高分匹配中扣除 `0.10 * |det_conf - track_last_conf|`；
  5. **第三阶段 `OCR`（带表观的观测中心重连）**：前两阶段未匹配的高分框（`conf > 0.60`）与未匹配活跃轨迹（`age <= 30`）按**末次真实观测框 `HMIoU` + 学习的 `B1/B2` 表观余弦**做重连（`B0_HYBRID_MOTION` 设 `w_app=0`、阈值 `0.25`；`B1/B2` 使用训练尾段标定权重与阈值，合法门 `last_obs_iou >= 0.05` 或 `center_dist <= 1.50`）。
- **严格对照（直接复用 S27 DanceTrack & S30 v2 SportsMOT 3 种子权重，标定仅限训练留出尾段，零 `val` 调参）**：
  - DanceTrack `val25`：`B0_HYBRID_MOTION` vs `B1_HYBRID_PAFPN_RT (s13/37/73)` vs **`B2_HYBRID_PAFPN_RT (s13/37/73)`**（对比复用 S27 `B0_OCSORT / B0_KALMAN / B1 / B2`），并实测物理 GPU 1 `batch=1` FPS 与显存；
  - SportsMOT `val45`：`B0_HYBRID_MOTION` vs `B1_HYBRID_PAFPN_RT (s13/37/73)` vs **`B2_HYBRID_PAFPN_RT (s13/37/73)`**（总体 + 篮/足/排分层）；
  - **条件打包 DanceTrack `test35`**：若 `B2_HYBRID_PAFPN_RT` 在 `val25` 3 种子均值 **`>= 60.40`**（超 S27 `B2 >= +0.80`）且 `3/3` 种子胜 `B0_HYBRID_MOTION` 与 `B1_HYBRID_PAFPN_RT`（均值 `>= +1.50`）且 GPU 1 `>= 17.0 FPS`，自动打包 5 份核验 CodaBench ZIP 至 `/media/imc/data/mot-data/submissions/s31`（绝不自动上传）。

### Track 2（路线 1a · 机理闭环 · 零 `SAM 2.1` 重提）：去背景剪影的纯像素遮挡监督 `B2_PAFPN_RT_SAM2_OCC_ONLY`
- **零重提构造**：直接读取 S30 v2 已归档的 `/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_v2_20261210/masks/{dance_train,sports_train}/*/masks.npz`（含 `gt` 框与 `28×28` 互斥掩码 `crops`）；
- 对每个匹配到 GT $g_i$ 的检测框 $d_i$，仅将同帧**其他活跃 GT $k \neq g_i$ 的 `28×28` 互斥掩码**投射到 $d_i$ 的 `7×7` 网格上，定义：
  $$v^{\text{SAM2-occ}}_{i,r,c} = \mathrm{clip}\!\left(1.0 - \max_{k \neq g_i} \mathrm{occ}_k(r, c),\ 0.0,\ 1.0\right)$$
- **核心意义**：未遮挡目标前景与框内背景均保持 `1.0`（均值恢复至 `~0.85–0.92`，**彻底消除剪影 `0.40` 导致的 `det_quality` 塌缩**），同时**只对真正被前方他者像素压住的格子降权**（零 `y2` 透视假设！）；
- 用完全相同的 `356,482` 参数配方在 SportsMOT `train45 → val45` 与 DanceTrack `train40 → val25` 训练 3 种子（`13/37/73`），与 `B1`、`B2_Y2`、`B2_SAM2_SILHOUETTE` 四方正面对照（若胜 `B2_Y2` 则顺手跑一组零重训 `B2_HYBRID_SAM2_OCC_ONLY`）。

### Track 3（路线 1b · 第三权威基准）：`MOT17` 半切分跨基准泛化（优雅降级保护）
- **数据获取与零泄露契约**：优先检查 `/media/imc/data/mot-data/datasets/MOT17`（或 `downloads`），缺失时尝试从官方 MOTChallenge / HuggingFace 公开镜像下载；**若网络/验证码阻断，记录 `BLOCKED_UNAVAILABLE_MOT17` 后干净跳过，绝不影响 Track 1 与 Track 2 完成**；
- **标准口径**：沿用 ByteTrack / OC-SORT / Hybrid-SORT 公认的 7 段 FRCNN **`MOT17-train-half`（前半帧）→ `MOT17-val-half`（后半帧）** 协议与标准权重 `/media/imc/data/mot-data/weights/yolox/bytetrack_x_mot17.pth.tar`（冻结 `S26 pafpn_proj.pt`，零 `val-half` 重叠）；同步评测 **DanceTrack 零样本迁移** 与 **`MOT17-train-half` 3 种子域内复训**（`B0_OCSORT` / `B0_HYBRID` / `B1` / `B2` / `B1_HYBRID` / `B2_HYBRID`）。

---

## 2. 硬件安全、自动化阶段顺序与预算硬顶

- **GPU 红线**：**永久排除物理 GPU 0 与 GPU 5**，仅用固定 UUID 白名单物理 GPU **`1,2,3,4,6,7`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；严禁改动原 MOT 主环境或覆写 S27 / S30 v1 / S30 v2 历史产物。
- **预算上限**：总墙钟 **`<= 8.0h`**、总卡时 **`<= 35.0 GPUh`**、数据盘新增 **`<= 25.0 GiB`**（SportsMOT `PAFPN` 特征继续沿用 S30 v2 匿名内存锁）；单阶段最多 `2` 次常规工程修复。
- **自动推进顺序（A → E 自动跑完后停机）**：
  - **Stage A**：GPU 预检 + S26/S27/S30 v2 资产校验 + `Hybrid-OC` 200 帧物理截断因果单测 + `SAM2_OCC_ONLY` 5 段均值审计（无遮挡 `>= 0.90`、高遮挡 `<= 0.85`、零 NaN）+ `MOT17` 可用性探测 → **自动进 B**；
  - **Stage B**：SportsMOT 匿名内存 `PAFPN` 提取 + Track 2 `B2_PAFPN_RT_SAM2_OCC_ONLY`（SportsMOT + DanceTrack 各 3 种子训练/标定/评测）→ **自动进 C**；
  - **Stage C**：Track 1 `Hybrid-OC`（DanceTrack `val25` + SportsMOT `val45` 全部对照，含条件 `B2_HYBRID_SAM2_OCC_ONLY`）+ 物理 GPU 1 `batch=1` 测速/显存 + 条件打包 `test35` ZIP 至 `/media/imc/data/mot-data/submissions/s31` → **自动进 D**；
  - **Stage D**：若 `MOT17` 可用则执行 Track 3（零样本 + 3 种子域内）；若不可用则记录 `BLOCKED_UNAVAILABLE_MOT17` → **自动进 E**；
  - **Stage E**：导出完整报告包至 `reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/`，运行确定性核验与新鲜独立语义审计（`EXPERIMENT_AUDIT.md` + `CLAIMS_FROM_RESULTS.md`），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 并**停止**（严禁自动 `commit/push` 或上传 CodaBench）。

---

## 3. 预设晋级门与必须回传工件

1. **Track 1（轻量实时 SOTA 门）**：`B2_HYBRID_PAFPN_RT` DanceTrack `val25` 3 种子均值 `>= 60.40 HOTA`（超 S27 `B2 >= +0.80`）、`3/3` 胜 `B0_HYBRID_MOTION` 与 `B1_HYBRID_PAFPN_RT`（胜 `B1_HYBRID >= +1.50`）、GPU 1 `>= 17.0 FPS`；
2. **Track 2（机理门）**：`B2_PAFPN_RT_SAM2_OCC_ONLY` 在 DanceTrack `val25` 与 SportsMOT `val45` 上 HOTA/AssA 全面优于 S30 v2 `B2_SAM2_SILHOUETTE`（确证剪影塌缩根因）；附加突破门：排球 3 种子均值超 `B2_Y2 >= +0.50`（`3/3` 胜）；
3. **Track 3（`MOT17` 门，可用时）**：`B2` 相对等参 `B1` 在 `MOT17-val-half` 取得正增益；
4. **必交报告包**：`README.md`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`、`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`seed_summary.csv`、`efficiency_frontier.csv`、`learning_curves.csv`、`occ_only_target_audit.json`、`mot17_availability.json`、`test35_submissions.json`、`decision.json`、`checks.json`、`artifacts.json`。
