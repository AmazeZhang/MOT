# S27（零检测重训：实时共享特征 `PAFPN_RT` 多种子封板 + `test35` 提交包 + `YOLOX-VDA-MOTIP v2` 修复探针）：多卡任务书

> 当前状态为 **`COMPLETED`**。Part 1 完成并导出（`B2_PAFPN_RT` 三种子均值 `59.607 HOTA`，对 `B1` `+2.544 HOTA / +3.587 AssA`）；Part 2 未过 Stage A CE 门，按协议未长训。工作区审计（`WARN`）与结论边界已补齐。[当前交接](LATEST.md) · [实验审计](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/EXPERIMENT_AUDIT.md) · [结论范围](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/CLAIMS_FROM_RESULTS.md)
> 冻结协议：[s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209.yaml](../../manifests/protocols/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209.yaml)。
> 前置依据：[S26 权威报告](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md) · [S24 报告](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 科研命题与 S26 → S27 的双线收口逻辑

- **Task ID / 版本 / 日期：** `S27`（`s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209`） / v2 / 2026-12-09。
- **零检测重训底座复用：** 完整复用 S26 已通过硬门验证的 `train40 YOLOX-X 800×1440` 检测权重（`val25 DetA = 82.595 @ 0.45`，GPU 1 `22.51 FPS`）及已落盘的 `train40 / val25` 单次前向 `PAFPN 7×7×256` 特征缓存（严禁重训检测器，严禁改写任何 S26 原始文件）。
- **为什么在 S27 同步推进两部分工作：**
  1. **Part 1 — 实时共享特征 `B2_PAFPN_RT` 3 种子确认与官方 `test35` 打包（论文主表封板）：**
     - S26（`seed 13`）证实彻底砍掉 86M 外挂 `ViT-B/16` 后，`B2_PAFPN_RT`（`59.473 HOTA / 44.037 AssA / 59.268 IDF1 / 89.773 MOTA / 2,072 IDSW / 1,384 高交叠 IDSW / 19.40 FPS / 0.755 GiB / 356K 参数`）**全方位 Pareto 反超 `B2_VIT_T40`**（`59.371 HOTA / 16.62 FPS / 1.064 GiB`），相对 `B1_PAFPN_RT` 净增 `+2.535 HOTA / +3.556 AssA / -186 高交叠 IDSW`，相对原生 `B0_OCSORT_USEBYTE` 净增 `+4.926 HOTA / +6.371 AssA` 且高交叠 IDSW 几乎持平（`+5`）。
     - S27 核验复用 S26 `seed 13`（显式标注 `reused=True`），补训 **`seed 37` 与 `seed 73`**（并补同管道纯运动对照 `B0_KALMAN_MATCHED`）完成 `val25` 3 种子确认，同时生成 **7 份官方 `DanceTrack test35` CodaBench ZIP 提交包**（`B0_OCSORT_USEBYTE` + `B1/B2_PAFPN_RT` 各 3 种子）。
  2. **Part 2 — 端到端 `YOLOX-VDA-MOTIP v2` 单轮修复探针（`seed 13`）：**
     - S26 代码复盘精准定位了 Track 2 跌至 `13.977/15.253 HOTA`（`201,137 IDSW`、交叉熵卡死 `2.02`）的三大接口缺陷：① `s25_association.py` 喂给 `IDDecoder` 的 `PAFPN` 特征**完全缺少归一化 2D 框坐标位置编码 `[cx/W, cy/H, w/W, h/H]`**；② 未加载上游 `TrajectoryModeling` 且将历史压成 `T=1` 扁平张量；③ 训练仅采样 `(-8,-4,-2,-1)` 稀疏 4 帧单步监督而非连续多帧轨迹片段。
     - S27 在完全相同的冻结 S26 `PAFPN` 特征上为 **`YOLOX_MOTIP_BASE_V2` 与 `YOLOX_VDA_MOTIP_OUR_V2` 对等修复上述三项缺陷**，仅给 **1 轮受控 `seed 13` 机会**，带前置收敛冒烟门，验证修复后的单次前向端到端 MOTIP 能否跃升至 **`>= 64.0 HOTA @ >= 15.0 FPS`**。
- **严格边界：** 禁止触碰 `SportsMOT`；`val25` 全程零调参；`test35` 严禁读任何 GT 且仅用于 Part 1 提交包打包（`READY_NOT_SUBMITTED`）。

---

## 2. 脚本职责与逐阶段执行规范（Stages A → E）

`scripts/s27_*.py` 由服务器参照 `scripts/s26_*.py`、`scripts/s15_motip_core.py` 和 `/media/imc/data/mot-data/third_party/MOTIP/models/motip/{trajectory_modeling,id_decoder}.py` 实现，**严禁改写或覆盖任何 S21–S26 原始目录**。所有 GPU 作业严格限定物理 GPU **`1,2,3,4,6,7`**（UUID 顺序绑定 + `CUDA_DEVICE_ORDER=PCI_BUS_ID`），**永久禁用 GPU 0 与 GPU 5**。

### 2.1 Stage A：硬件/复用锁与 `MOTIP v2` 收敛冒烟门
1. 核验物理 GPU `1,2,3,4,6,7` UUID 白名单、磁盘剩余 `>= 50 GiB`，以及 S26 `stage_b_detector_gate.json`（SHA256 `0e4bcd45...`）、`stage_c/bundle.json`（`a68dd7e3...`）、`train40` YOLOX-X 权重、`PAFPN` 缓存与 `seed 13` `B1/B2_PAFPN_RT` 权重校验和。
2. 实现 **`MOTIP v2` 对等修复**（`YOLOX_MOTIP_BASE_V2` vs `YOLOX_VDA_MOTIP_OUR_V2`）：
   - **Fix 1（归一化 2D 框坐标编码）：** 传入序列 `(W, H)`，将检测框归一化到 `[cx/W, cy/H, w/W, h/H] ∈ [0,1]^4`，经 2D 正弦位置编码 + 2 层 MLP 映射至 `256` 维并与 `PAFPN` 外观 token 融合（`BASE_V2` 与 `OUR_V2` 完全相同），同时向 `TrajectoryModeling / IDDecoder` 传入归一化 `trajectory_boxes` 与 `unknown_boxes`；
   - **Fix 2（上游 `MOTIP` 完整 `(B, G, T, N, C)` 接口）：** 独立加载 `/media/imc/data/mot-data/third_party/MOTIP/models/motip/trajectory_modeling.py` 与 `id_decoder.py`（不导入 MOTIP CUDA DETR），按 `(B, G, T, N, C)` 构建带逐帧填充掩码 `trajectory_masks`、`trajectory_times = 0..T-1`、`unknown_times = T` 的多帧时序输入；
   - **Fix 3（连续多帧轨迹片段监督）：** 从 `train40`（排除 `train40[::8]` 640 留出帧）采样长度 `L = 16..20` 的连续帧片段（随机帧间隔 1 或 2、随机历史掉帧与 `SLOTS=50` 词槽重排，滑窗上限 `T <= 30`），在片段多目标帧上计算身份交叉熵（`OUR_V2` 仅额外叠加 `B2` 邻域空间可见性掩码 `L_vis / L_sep` 与质量加权记忆）。
3. **Stage A 硬门控：**
   - `YOLOX_MOTIP_BASE_V2` 与 `YOLOX_VDA_MOTIP_OUR_V2` 可训练参数差 `<= ±5%`、共享层初始化逐位一致、所有模块梯度非零且有限；
   - `dancetrack0004` `1..200` 物理截断前缀逐字节一致；
   - **`100-step` 收敛冒烟门**：两臂 `identity` 交叉熵必须明确降至 **`< 1.20`**（证伪 S26 卡死 `2.02` 的盲猜故障）方可进入 Stage D；锁定 `runtime_lock.json`。

### 2.2 Stage B（Part 1）：`PAFPN_RT` 3 种子确认与 `B0_KALMAN_MATCHED`（`val25`）
1. 在 4 张允许 GPU 上并行训练 **`B1_PAFPN_RT` 与 `B2_PAFPN_RT` 的 `seed 37` 与 `seed 73`**（精确复刻 S26 6 轮配方，仅用 `train40` 去除 640 留出尾帧的冻结 `PAFPN` 缓存）。
2. 严格在 `train40[::8]` 640 留出尾帧上标定 `seed 37 / 73`（`STRICT_HIGH_EMIT`，零 `val25` 触碰）。
3. 在完整 `val25`（25 段 / 25,508 帧）运行官方 `TrackEval`、`CLEAR` 剖析与 `1..200` 前缀核验，汇总：
   - `B0_OCSORT_USEBYTE`（复用 S26，`54.547`）
   - `B0_KALMAN_MATCHED`（同 `PolicyTracker + STRICT_HIGH_EMIT` 零外观权重对照，并在物理 GPU 1 实测 `batch=1` FPS/显存）
   - `B1_PAFPN_RT`（`13[复用], 37, 73` 3 种子均值 ± 标准差）
   - `B2_PAFPN_RT`（`13[复用], 37, 73` 3 种子均值 ± 标准差）

### 2.3 Stage C（Part 1）：官方 `DanceTrack test35` 提交包生成与核验
1. 用冻结的 S26 `train40 YOLOX-X 800×1440` 在 `test35`（35 段 / 38,551 帧，严格 `gt_read=False`）运行单次前向检测与 `PAFPN 7×7×256` RoIAlign（允许逐序列在线流式推理，或临时写缓存并在 7 份 ZIP 全验通过后即刻回收临时 `roi.bin`，确保新增数据盘 `<= 25 GiB`）。
2. 在 `/media/imc/data/mot-data/submissions/s27/` 生成并全量核验 **7 份官方 CodaBench `.zip` 提交包** + `SHA256SUMS.txt`：
   - `B0_OCSORT_USEBYTE.zip`
   - `B1_PAFPN_RT_s13.zip` / `B1_PAFPN_RT_s37.zip` / `B1_PAFPN_RT_s73.zip`
   - `B2_PAFPN_RT_s13.zip` / `B2_PAFPN_RT_s37.zip` / `B2_PAFPN_RT_s73.zip`
3. 每份 ZIP 必须通过 35/35 序列文件齐全、帧号在合法范围且单调、宽高正值有限、零 NaN、`sorted(test35)[0]` `1..200` 物理截断前缀逐字节一致核验，并显式标明 **`READY_NOT_SUBMITTED`**。

### 2.4 Stage D（Part 2）：`YOLOX-VDA-MOTIP v2` 受控修复探针（`seed 13`）
1. 在 `2×3` 卡 DDP（GPU `1,2,3` 跑 `YOLOX_MOTIP_BASE_V2`、GPU `4,6,7` 跑 `YOLOX_VDA_MOTIP_OUR_V2`，或 2 卡并行）训练固定轮次（建议 `16–24` 轮，同步数、同连续片段采样、`seed 13`）。
2. 严格在 `train40[::8]` 640 留出尾帧标定 `id_thresh`（及可选 `newborn_thresh`），记录 `matched_idf1_proxy`（健全性参考 `>= 50.0`）。
3. 在完整 `val25` 运行官方 `TrackEval`、`CLEAR` 剖析、`1..200` 前缀核验，并在 **物理 GPU 1** 对 `YOLOX_MOTIP_BASE_V2` 与 `YOLOX_VDA_MOTIP_OUR_V2` 实测 `batch=1` 端到端检测 / 特征 / 关联耗时、总 FPS 与峰值显存（GiB）。

### 2.5 Stage E：双线裁决、报告导出与干净停机
- **Part 1 确认门（`val25` 3 种子）：** `B2_PAFPN_RT - B1_PAFPN_RT` 3 种子均值 `>= +1.5 HOTA` / `>= +2.0 AssA`、`3/3` 正增量、GPU 1 `>= 15.0 FPS`、`7/7` `test35` ZIP 核验通过（目标均值 `>= 59.5 HOTA`）。
- **Part 2 晋级门（`seed 13`）：** `YOLOX_VDA_MOTIP_OUR_V2` 达 `val25 HOTA >= 64.0`、相对 `BASE_V2` `>= +1.5 HOTA / >= +2.0 AssA` 且 GPU 1 `>= 15.0 FPS`；无论过门与否均只跑 1 轮，严禁私自微调重跑。
- 导出完整报告包至 `reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/`（含 `test35_submissions.json`、`efficiency_frontier.csv` 等全套文件），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md`，**停在 Stage E，不自动 commit/push**。

- **资源上限：** 物理 GPU `1,2,3,4,6,7`（永久禁用 0 与 5）；目标 `<= 7.0h` 墙钟 / `<= 35.0 GPUh`（硬上限 `10.0h / 55.0 GPUh`）；新增数据盘 `<= 25.0 GiB` 且任何时刻保留 `>= 50.0 GiB` 空闲；兼容修复上限 `2` 次。

## 服务器执行前准备（2026-12-09）

- CPU 复用核验记录在忽略目录 `local/s27/preparation_v2.json`，命令为 `CUDA_VISIBLE_DEVICES='' PYTHONPATH=scripts /home/imc/anaconda3/envs/mot-det/bin/python scripts/s27_prepare.py --output local/s27/preparation_v2.json`。每次复核须使用新的输出文件名。[核验实现](../../scripts/s27_prepare.py)
- S26 协议指定的检测门、运行锁、Stage C 评分包哈希一致。检测器末轮权重和投影哈希一致。65 段 PAFPN 缓存全部核对文件哈希、字节大小、帧偏移、GT 与 seqinfo，覆盖 train40 的 41,796 帧、352,307 个框和 val25 的 25,508 帧、233,444 个框。640 帧标定留出与 S26 一致。
- seed13 的 B1/B2 权重与训练、标定收据交叉一致，复用三组逐段轨迹与哈希锚定评分包一致，原始效率记录与 Git 前沿表一致。S26 旧工件索引没有收齐缓存、关联权重和效率原始文件，已记录其当前哈希及交叉来源。该核验为归档一致性检查。
- 六张允许卡的 UUID、PCI 和当前占用采样通过，正式启动每个 GPU 尝试前仍须重新检查。机器详情留在 `local/`。本次准备只读 S26 资产。
- 用户于 2026-12-09 明确授权按官方帧数执行并注明。协议 v2 将 test35 从 38,448 修订为 38,551 帧，序列仍为同一 35 段。原始协议保存在 S27 数据盘目录的 protocol_v1_original.yaml，修订发生于任何 S27 CUDA 结果产生前。
- 后续实现顺序为冻结可复用输入与各 seed 独立运行路径、完成 MOTIP v2 的坐标编码与多帧接口、运行身份 CE/梯度/等参/前缀工程门，再补训四组 PAFPN_RT 并评测。按协议 `strict_stop_rule`，MOTIP v2 冒烟失败仅关闭 Part 2，Part 1 保持完整确认范围。准备阶段没有生成研究指标，实际命令与预算投影须在 GPU 启动前补齐到运行锁。

## 服务器运行记录（2026-12-09）

- 协议v2事前修订test35帧数为38,551，完整35段不变。原文存于S27运行目录。
- Stage A两臂参数18,628,672/18,909,569（差1.508%），130个共享状态张量逐位一致。各100步损失与梯度有限、关键模块非零，val0004的220帧与物理截断200帧逐字节前缀一致。末20步CE为3.974651038646698/3.973357915878296，未低于1.20，不启动Stage D长训。
- Stage B精确继承S26训练架构与6轮/40,710步/122,130样本暴露。按S27的明确STRICT_HIGH_EMIT要求，新seed标定代理亦严格发射；S26 seed13历史标定代理非严格发射，原结果不变，终态汇总须标注可比性限制。该实施解释在新标定或val25结果产生前保存于part1_calibration_resolution_lock.json。
- CPU已检查物理截断特征切片、MOT十列格式和官方test35帧清单。训练、标定、评测与导出状态读取数据盘status.json和guards/；不得重复启动正在运行的条件。科学结果尚未产生。
