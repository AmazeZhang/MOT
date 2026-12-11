# S32 服务器实验任务书：Part 1（`MOT17` 纯 `B1/B2` 三基准满贯收口）+ Part 2（官方 `TripleJoy/SAM2MOT` 复现与 `B2_PAFPN_RT` 快慢协同冲刺 70+ SOTA）

- **任务 ID / 协议 ID**：`s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211`
- **服务器执行状态（2026-12-11）**：**`PARTIAL_PART1_COMPLETED_PART2_BLOCKED` · 审计 `WARN`（Part 1 `PASS` / ACCEPTED · Part 2 `BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）** — Part 1 `MOT17-val-half` 全部 `14` 组纯 `PolicyTracker` 已完成官方 TrackEval 评分（`B2_INDOMAIN 62.713 ± 0.143` vs `B1 62.322 ± 0.065`，**`3/3` 正增量 `+0.391 HOTA / +0.735 AssA`**；`B2_TRANSFER 62.683` vs `B1 62.497`，`+0.185`），完成 DanceTrack + SportsMOT + MOT17 三基准闭环；Part 2 在克隆 `TripleJoy/SAM2MOT`（`7bdae12`）与下载 `sam2.1_hiera_large.pt` 后确认上游 `0` Python 文件（`Incoming: We will release our code soon`），按 `graceful_sam2mot_blocker_policy` 干净阻断（`0.266h / 1.028 GPUh / 1.731 GiB`，GPU `0/5` 零触碰）。详见 [权威报告](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/README.md) · [实验审计](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/CLAIMS_FROM_RESULTS.md)。
- **版本冻结协议**：[s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211.yaml](../../manifests/protocols/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211.yaml)（`version: 1`，状态 `PARTIAL_PART1_COMPLETED_PART2_BLOCKED`）
- **遵循契约**：[experiment_task_contract.md](../experiment_task_contract.md) · [experiment_reporting.md](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
- **核心定位**：S27–S31 已完整确立轻量实时 `356K` `B2_PAFPN_RT` 在 DanceTrack（`val25 59.61` / 官方 `test35 61.80`）与 SportsMOT（`val45 59.58`）的精准上限与全部机理边界。本轮 **S32 零检测器重训、原 MOT 主环境零改动**，一次完成硕士论文的最后两块核心拼图：
  1. **Part 1（~20–30 分钟 · 第三基准 `MOT17` 收口）**：直接复用 S31 已落盘校验的 `MOT17` 零泄露半切分、`bytetrack_ablation.pth.tar` 与 14 份 `PAFPN` 特征，**彻底弃用报错的 `Hybrid-OC`**，仅用稳健原版 `PolicyTracker (STRICT_HIGH_EMIT)` 跑清 `B0 / B1 / B2` 零样本迁移 + 3 种子域内，凑齐 **DanceTrack + SportsMOT + MOT17 三基准满贯**；
  2. **Part 2（冲刺 `70+` SOTA 王牌章 · 免训练快慢协同）**：在 S30 已建好的隔离 `/media/imc/data/mot-data/envs/sam2` 环境中拉取官方 **AAAI 2026 `TripleJoy/SAM2MOT`**，在同冻结 S26 `train40 YOLOX-X` 检测上先建立权威 **`SAM2MOT_OFFICIAL_YOLOX`（`70+` 级高分锚点）**，再对比检验两项由第 3 章 `356K B2_PAFPN_RT` 直接驱动的**免训练原创方法**：
     - **创新 D1（`SAM2MOT_PLUS_B2_REENTRY` vs `B1_REENTRY` vs 官方 `SAM2MOT`）**：用 `B2_PAFPN_RT` 高可见性遮挡净化表观库修复 `SAM2MOT` 长缺口重现（`gap=2..60` 帧）断片开新 ID 痛点，正面冲刺 **超越官方 `SAM2MOT` 的 SOTA 精度**；
     - **创新 D2（`FAST_SLOW_VIS_GATED_SAM2` vs 黑盒 `SMP_MARGIN_ONLY_CTRL`）**：用 `B2_PAFPN_RT` 显式可见性骤降 + 分配冲突边际双门控，在 `<= 15%` 关键帧上按需唤醒局部 `SAM 2.1` 仲裁，验证是否显著超越纯 `B2` 与黑盒 margin-only `SMP` 构成更优 **HOTA–FPS Pareto 前沿**。

---

## 1. Part 1：`MOT17-val-half` 纯 `B1/B2` 收口契约（优先独立执行）

- **零重复下载 / 零特征重提**：校验并直接复用 S31 已落盘资产：
  - 半切分数据：`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/mot17_split/{train,val}/MOT17-*-FRCNN`（`2,657` 训练前半帧 / `2,659` 验证后半帧，零重叠）；
  - 官方零泄露权重：`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/acquisition/ablation_candidate/bytetrack_ablation.pth.tar`（SHA-256 `26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a`，**继续严禁使用 `bytetrack_x_mot17.pth.tar`**）；
  - 预提取特征：`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/mot17_features`（14 份特征目录，核对 SHA-256 后直接复用）。
- **评测矩阵（仅原版 `PolicyTracker + STRICT_HIGH_EMIT`，严禁运行 `Hybrid-OC`）**：
  - 共享控制：`B0_OCSORT_USEBYTE`、`B0_KALMAN_MATCHED`；
  - 标定迁移组（复用 S27 DanceTrack 3 种子权重，在 `402` 帧 `MOT17-train-half` 尾段标定，零 `val-half` 调参）：`B1_PAFPN_RT_TRANSFER`、`B2_PAFPN_RT_TRANSFER`（`seeds 13, 37, 73`）；
  - 域内 3 种子复训组（`MOT17-train-half` 6 轮，`402` 帧尾段标定，零 `val-half` 调参）：`B1_PAFPN_RT_INDOMAIN`、`B2_PAFPN_RT_INDOMAIN`（`seeds 13, 37, 73`）；
  - 全部 14 组运行官方 TrackEval 评分并导出完整总体与逐视频指标。**Part 1 完全独立于外网，即使 Part 2 网络受阻也必须完整完成。**

---

## 2. Part 2：官方 `TripleJoy/SAM2MOT` 复现 + `B2_PAFPN_RT` 快慢协同冲刺 70+ SOTA

### 2.1 环境与权重获取（仅操作隔离 `sam2` 环境，严禁改动原 MOT 主环境）
- 克隆官方 **`https://github.com/TripleJoy/SAM2MOT`** 至 `/media/imc/data/mot-data/third_party/SAM2MOT`（锁 commit hash 至 `runtime_lock.json`），仅在 `/media/imc/data/mot-data/envs/sam2` 安装缺失轻量依赖；
- 下载官方 **`sam2.1_hiera_large.pt`**（Meta 官方 URL 或 HF `facebook/sam2.1-hiera-large`）至 `/media/imc/data/mot-data/weights/sam2/` 并锁 SHA-256；若下载受阻，干净回退使用已验证的 **`sam2.1_hiera_small.pt`** 并如实标注；若仓库本身无法拉取，完成 Part 1 后记 `BLOCKED_UNAVAILABLE_SAM2MOT_REPO` 干净停机。

### 2.2 Stage A2 单视频冒烟硬门（物理 GPU 1，`dancetrack0004`）
- 驱动官方 `TripleJoy/SAM2MOT` 读取我们**冻结 S26 `train40 YOLOX-X 800×1440` 检测框**（零 GT，零重训）在 `dancetrack0004`（1,203 帧）试跑：
  - 硬门：`dancetrack0004 HOTA >= 62.0`（确证官方 `Trajectory Manager + Cross-Object Interaction` 正常生效，远超 S30 裸脚本 `30.35`）、峰值显存 `<= 20.0 GiB`、推算 6 卡跑全 25 段 `val25` 墙钟 `<= 2.5h`；
  - 过门自动进入 Stage C。

### 2.3 Stage C：官方高分锚点 `SAM2MOT_OFFICIAL_YOLOX`（DanceTrack `val25` 全 25 段）
- 6 卡分片运行官方 `SAM2MOT` 于全部 25 段 `val25`（同冻结 S26 `YOLOX-X` 检测），跑官方 TrackEval 并记录物理 GPU 1 `batch=1` 真实 FPS 与峰值显存，同时统计 `SAM2MOT` 在长缺口（`gap >= 2` 帧）后的 newborn 断片/IDSW 数量作为 D1 机理基线。

### 2.4 Stage D：两项免训练原创方法受控对比 + 条件打包 `test35`
1. **D1（SOTA 精度突破：`SAM2MOT_PLUS_B2_REENTRY` vs `SAM2MOT_PLUS_B1_REENTRY` vs `SAM2MOT_OFFICIAL_YOLOX`）**：
   - 在官方 `SAM2MOT` 内部接入 S27 冻结 `B2_PAFPN_RT (seed 73)`（及等结构无掩码对照 `B1_PAFPN_RT (seed 73)`）单次前向 `PAFPN` 表观原型库：
   - 仅使用高可见性可靠帧（`B2 det_quality >= 0.70`；`B1` 全部可靠帧）做 EMA 维护；当 `SAM2MOT` 拟为未匹配高分框创建新 ID 且存在最近 `Lost` 轨迹（`gap in [2, 60]` 帧）时，计算表观余弦相似度 + 宽松空间合理门（中心距 `<= 0.35 * max(W, H)`），若 `>= tau_reentry`（严格在 `train40[::8]` 5 段上从 `{0.65, 0.72, 0.78, 0.84}` 网格选定，**零 `val25` 调参**）则直接重连回原 Lost ID 而非开新 ID；
   - 统计精确重连次数、成功/误连案例及 GPU 1 延迟增量。
2. **D2（效率-精度前沿突破：`FAST_SLOW_VIS_GATED_SAM2` vs 黑盒 `SMP_MARGIN_ONLY_CTRL`）**：
   - 以快系统 `B2_PAFPN_RT (S27 s73, 19.40 FPS)` 默认全程推进，在冲突窗口（触发帧前后 `±8` 帧）按需启动局部 `SAM 2.1` 双向掩码仲裁，并仅在 `SAM 2.1` 掩码-框重合度以 `>= 0.20` 置信边际明确反驳 `B2` 时改写冲突后身份排列（否则安全保留 `B2` 输出）：
     - **`SMP_MARGIN_ONLY_CTRL`**：仅按匈牙利代价矩阵 top-1/top-2 边际 `< tau_m` 触发（黑盒 SMP 对照）；
     - **`FAST_SLOW_VIS_GATED_SAM2`**：按 **`B2` 显式可见性骤降（`min det_quality < tau_vis`）且边际 `< tau_m_vis`** 双门控触发；
   - 两组阈值均严格在 `train40[::8]` 标定至 `SAM 2.1` 调用帧比例 **`<= 15%`**（零 `val25` 调参），在 `val25` 上实测 HOTA/AssA/IDF1/IDSW、实际 `SAM 2.1` 唤醒帧占比及物理 GPU 1 端到端 FPS 与显存。
3. **D3（条件打包官方 DanceTrack `test35` CodaBench ZIP 至 `/media/imc/data/mot-data/submissions/s32`）**：
   - 若 D1 过门（`val25 >= 67.0` 且超 `SAM2MOT_OFFICIAL_YOLOX >= +0.50 HOTA` 或 `>= +0.80 AssA` 且胜 `B1_REENTRY`），自动打包 `SAM2MOT_OFFICIAL_YOLOX.zip` 与 `SAM2MOT_PLUS_B2_REENTRY.zip`；
   - 若 D2 过门（超快系统 `B2_PAFPN_RT >= +2.00 HOTA`、同或更低 SAM2 唤醒率下胜黑盒 `SMP_MARGIN_ONLY_CTRL` 且 GPU 1 `>= 6.0 FPS`），自动打包 `FAST_SLOW_VIS_GATED_SAM2.zip`；
   - 所有 ZIP 必须通过 35 段 / 38,551 帧、零 GT、`dancetrack0003` 200 帧物理截断校验，**绝不自动上传**。

---

## 3. 硬件安全、预算红线与自动化停机

- **物理 GPU 红线**：**永久排除物理 GPU 0 与 GPU 5**，严格使用固定 UUID 白名单物理 GPU **`1,2,3,4,6,7`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；严禁修改原 MOT 主环境或覆写 S26–S31 历史产物。
- **预算硬顶**：总墙钟 **`<= 10.0h`**、总卡时 **`<= 45.0 GPUh`**、新增数据盘 **`<= 30.0 GiB`**；单阶段最多 `2` 次常规环境/工程修复；遇任何 Xid / PCIe / NaN 立即停机。
- **执行顺序**：`Stage A1 (MOT17) → Stage A2 (SAM2MOT 冒烟门) → Stage C (SAM2MOT 全 val25) → Stage D (D1/D2/条件 test35) → Stage E (报告导出、独立只读完整性与主张审阅、更新 governance 文档后停止，严禁自动 commit/push 或上传)`。
