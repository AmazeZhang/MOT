# S33 服务器实验任务书：统一免训练快慢协同（`VG-FSCA`）双范式验证——Part A（`B2_PAFPN_RT` 独立快慢 Pareto）+ Part B1（CVPR 2026 `FDTA` 70+ SOTA 锚点突破）

- **任务 ID / 协议 ID**：`s33_vg_fsca_fast_slow_and_fdta_sota_20261211`
- **当前状态**：**`DESIGN_READY_NOT_RUN`**（研究端已完成协议冻结与上游代码/权重实查，等待提交推送后交由服务器执行）
- **版本冻结协议**：[s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml](../../manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml)（`version: 1`）
- **遵循契约**：[experiment_task_contract.md](../experiment_task_contract.md) · [experiment_reporting.md](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
- **核心定位（第 5 章跨范式统一升华，零重训、零主环境修改）**：
  S32 Part 1 已正式收官第 3 章（`B2_PAFPN_RT` 在 DanceTrack / SportsMOT / MOT17 实现三基准全正增益单调梯度）；S32 Part 2 实查确认 `TripleJoy/SAM2MOT` 上游尚未发布源码，同时已将官方 **`sam2.1_hiera_large.pt`（898 MB）** 下载校验就绪。本轮 **S33** 不重训任何检测器或跟踪器，设计**一套统一、免训练的推理期快慢协同机制——可见度门控快慢冲突仲裁（`VG-FSCA`）与可见度门控记忆保洁（`VG-HYGIENE`）**，在**两种截然不同的主流范式**上同步检验其通用性与冲刺 `70+` SOTA 的能力：
  1. **Part A（100% 本地资产自洽 · 轻量 TBD 范式）**：直接以第 3 章 **`356K B2_PAFPN_RT`（S27 `s73`，`19.40 FPS`）**为默认快系统，在 `<= 15%` 高重叠/低可见度冲突帧上按需唤醒局部短窗口 **`SAM 2.1 Large`** 掩码仲裁器，严格对比黑盒 margin-only 控制组 **`A1_SMP_MARGIN_ONLY_CTRL`**，构建完整的 **HOTA–FPS Pareto 前沿**（闭环连接第 3 章与第 5 章）。
  2. **Part B1（经 GitHub/HF 实查完整开源 · CVPR 2026 `71.7–74.4` 端到端 SOTA 范式）**：接入实查确认具备完整 `.py` 源码与 HF 官方权重（`DanceTrack.pth` 789 MB / `SportsMOT.pth` 789 MB）且**推理期无需深度图**的 **`Spongebobbbbbbbb/FDTA`**，先做**强制零泄漏切分核验**，再针对其 `models/runtime_tracker.py` 暴露的三大推理短板（`object-max` 竞争次优直接丢弃为 newborn、无门控写入遮挡特征污染记忆、固定 `MISS_TOLERANCE=30` 硬删长遮挡轨迹）依次验证零训练插件 **`B2_FDTA_VG_HYGIENE`** 与共享局部 **`SAM 2.1 Large`** 仲裁 **`B3_FDTA_VG_FSCA_SAM2L`**（并设简单 `B1_FDTA_HUNGARIAN_CTRL` 控制组）。

---

## 1. 共享核心模块契约：局部短窗口 `SAM 2.1 Large` 冲突仲裁器（`sam2_local_window_arbitrator`）

- **复用资产（禁止重下与修改原环境）**：
  - 隔离环境：`/media/imc/data/mot-data/envs/sam2`；
  - 权重：`/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_large.pt`（核验字节 `898,083,611`、SHA-256 `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`；`sam2.1_hiera_small.pt` 仅作显存异常备选）。
- **设计原则（彻底规避 S30 全视频长程漂移与 `1.6 FPS` 瓶颈）**：
  1. **短窗口局部唤醒**：仅围绕冲突触发帧 `t_trig` 涉及的 `K` 条局部重叠/竞争轨迹（`2 <= K <= 6`），截取连续短窗口 `[t_pre, t_post]`（`t_pre = max(t_start, t_trig - 6)` 选干净未遮挡锚帧，`t_post = min(t_end, t_trig + 8)`，间隔 `<= 8` 帧的相邻触发自动合并，硬上限 `window_len <= 20` 帧）。
  2. **干净锚框初始化 + 仅窗口内前向传播**：仅用 `t_pre` 帧该 `K` 条轨迹的干净检测框初始化 `SAM 2.1 Large` 掩码，向前传播至 `t_post` 后立即释放局部状态（**绝不做全视频记忆累积**）。
  3. **保守置信边际覆盖（Safe Fallback）**：在冲突离开帧计算 `SAM 2.1` 传播掩码与候选框的掩码重合度（IoU / mask coverage）矩阵；**仅当 `SAM 2.1` 最优 1-to-1 排列以 `>= delta_arb` 置信边际明确反驳快系统分配时**才改写冲突后身份排列（`delta_arb` 严格在训练标定子集从 `{0.10, 0.15, 0.20}` 网格选定，其余情况安全保留快系统原输出）。
  4. **全程可审计日志**：记录每段触发窗口数、实际调用 `SAM 2.1` 帧占比、实际覆盖次数，以及可复现的成功/失败/未改写案例。

---

## 2. Part A：独立快慢 Pareto 协同（`B2_PAFPN_RT` + 共享 `SAM 2.1 Large`）

- **100% 本地资产自洽**：即使 Part B1 外网下载或算子编译受阻，Part A 也必须完整执行收口。
- **输入锁定**：冻结 S26 `train40 YOLOX-X 800×1440` 检测与 `PAFPN` 缓存 + 冻结 S27 `B2_PAFPN_RT (seed 73)` 权重（锁定确切路径与 SHA-256 至 `runtime_lock.json`）。
- **Stage A1 单视频冒烟门（物理 GPU 1，`dancetrack0004`）**：
  - 验证局部 `SAM 2.1 Large` 窗口仲裁的显存（`<= 18.0 GiB`）、6 卡推算全 `val25` 耗时（`<= 1.5h`）与无损性（`A2 HOTA >= A0 HOTA - 0.50`）；同时在 `train40[::8]`（5 段训练视频，**严禁碰 `val25`**）标定阈值使 `SAM 2.1` 调用帧占比 `<= 15%`。
- **Stage B 全 `DanceTrack val25`（25 段）受控三联组**：
  - `A0_B2_PAFPN_RT_FAST`：冻结 S27 `s73` 原速快系统基线（`0%` SAM2 帧）；
  - `A1_SMP_MARGIN_ONLY_CTRL`：黑盒匈牙利代价矩阵 top1–top2 边际 `< tau_m` 触发（同 `<= 15%` 帧预算）；
  - `A2_B2_VG_FSCA_SAM2L`：显式 **`B2` 可见度骤降（`min det_quality < tau_vis`）+ 分配边际 `< tau_m_vis` + 框重叠** 双门控触发（同或更低 `<= 15%` 帧预算）。
- **条件 Pareto 扫点**：仅当 `A2` 在 `val25` 同时超越 `A0` 与 `A1` 时，自动追加标定 `~5%` 与 `~10%` 两档预算点，绘制完整的 4 点（`0% / 5% / 10% / 15%`）`HOTA–FPS` Pareto 曲线；并在物理 GPU 1 以 `batch=1` 实测端到端 FPS 与峰值显存。

---

## 3. Part B1：CVPR 2026 `FDTA`（71.7–74.4 SOTA）跨范式验证

### 3.1 环境搭建与权重获取（严禁改动原 `mot-det` 310 包主环境）
- 克隆官方 **`https://github.com/Spongebobbbbbbbb/FDTA`** 至 `/media/imc/data/mot-data/third_party/FDTA`（锁 commit SHA）；
- 创建独立隔离环境 `/media/imc/data/mot-data/envs/fdta`（可复用与 S29 MOTIP 兼容的 PyTorch/CUDA 方案）并编译 `models/ops/` Deformable Attention 算子；
- 从 HuggingFace **`Spongebobbbbbbbb/FDTA`** 下载官方权重至 `/media/imc/data/mot-data/weights/fdta/` 并校验字节与 SHA-256：
  - `checkpoints/DanceTrack.pth`（预期 `789,476,548 B`）
  - `checkpoints/SportsMOT.pth`（预期 `789,508,422 B`）
- **已核实推理期无需深度图**：`submit_and_evaluate.py` 仅读取 RGB 帧，严禁浪费算力生成深度图。

### 3.2 强制零泄漏切分审计（Stage A1 最高优先级红线！）
官方 README 同时列出 `train (71.7)` 与 `train+val (74.4)`，但 HF 仅公开一份 `DanceTrack.pth`。因此**在输出任何研究主张前，必须先跑原版 `FDTA_ORIG` 于 DanceTrack `val25` 并检查权重元数据**：
- **情形 1（干净 `train`-only 权重）**：`val25 HOTA` 落在合理未见区间 `[63.0, 74.5]` → 确认零 `val25` 泄漏，直接以 **DanceTrack `val25`** 作为 Part B1 主验证集（可选顺测 `SportsMOT val45` 作跨库复核）。
- **情形 2（检出 `train+val` 泄漏权重）**：`val25 HOTA > 78.0` → **立即标记 `DANCETRACK_CKPT_INCLUDES_VAL_LEAKAGE`，严禁把 `DanceTrack.pth` 的 `val25` 分数当成未见验证主张！** 自动将干净未见主验证集切换为 **`SportsMOT val45`**（使用官方 README 明确仅含 `train` 档 `74.2` 的 `SportsMOT.pth`，同样需核查其 `val45` 合理性）；插件阈值在 5 段训练序列上标定，待干净 `SportsMOT val45` 过门后，再将零训练插件配合 `DanceTrack.pth` 生成盲测 `test35` 包供线上验证。

### 3.3 基线机理诊断 + 零训练四臂对照（Stage C）
1. **先量化原版 `FDTA_ORIG` 短板**：在干净未见验证集记录官方 `FDTA_ORIG` 全套 TrackEval 指标、GPU 1 `batch=1` FPS/VRAM，并精确统计源码 `models/runtime_tracker.py` 中的三类失效事件数：① `object-max` 竞争次优被强行丢弃为 `newborn` 次数；② 超过 `MISS_TOLERANCE=30` 帧后的长遮挡断片开新 ID 次数；③ 高重叠低 margin `IDSW` 次数。
2. **四臂严格受控对照（全部阈值严格在 5 段训练序列标定，严禁在 `val25`/`val45` 调参）**：
   - **`B0_FDTA_ORIG`**：官方原版 `FDTA`（`DET_THRESH=0.3, NEWBORN_THRESH=0.6, ID_THRESH=0.2, MISS_TOLERANCE=30, ASSIGNMENT_PROTOCOL=object-max`）；
   - **`B1_FDTA_HUNGARIAN_CTRL`**：简单分配控制组（仅将 `object-max` 切为内置 `hungarian`，`0` 新增模块，检验基础二分匹配本身能解释多少增益）；
   - **`B2_FDTA_VG_HYGIENE`（零 SAM2、近似 0 ms 增量）**：可见度/重叠门控记忆保洁与冲突重入——① 高重叠/低可见度帧阻止污染写入 `trajectory_features` 干净原型；② 用冲突感知匈牙利 + 边际判定挽救 `object-max` 竞争次优误判 `newborn`；③ 用干净高可见度帧原型库支持 `gap in [31, 90]` 帧的超 `MISS_TOLERANCE` 长遮挡重入找回；
   - **`B3_FDTA_VG_FSCA_SAM2L`**：在 `B2` 基础上叠加与 Part A **完全相同的局部短窗口 `SAM 2.1 Large` 冲突仲裁器**，仅在 `<= 10–15%` 高重叠且 `id_scores` top1–top2 低 margin 冲突帧唤醒；
   - **`B3_CTRL_FDTA_MARGIN_SAM2L`（条件控制组）**：若 `B3` 胜出 `B2` 与 `B0`，补跑同 SAM2 帧预算的黑盒 margin-only 触发对照，剥离可见度门控的独立净贡献。

---

## 4. 晋级门、条件打包 `test35` 与硬件/预算红线

- **Part A 晋级门**：`A2_B2_VG_FSCA_SAM2L` 在 `val25` 相对 `A0` 提升 **`>= +1.00 HOTA`**（打包 `test35` 门限 **`>= +1.50 HOTA`**），在相同或更低 `SAM 2.1` 帧占比（`<= 15%`）下击败黑盒 `A1_SMP_MARGIN_ONLY_CTRL`，且 GPU 1 目标 `>= 5.0 FPS`。
- **Part B1 晋级门**：在**干净未见验证集**上，`B2` 或 `B3` 相对 `B0_FDTA_ORIG` 提升 **`>= +0.40 HOTA`** 或 **`>= +0.70 AssA`**，同时击败简单控制组 `B1_FDTA_HUNGARIAN_CTRL`，总 `IDSW` 恶化不超过 `+5.0%` 且 `SAM 2.1` 帧占比 `<= 15%`。
- **Stage D 条件打包 `test35`（`/media/imc/data/mot-data/submissions/s33`，绝不自动上传）**：
  - Part A 过打包门 → 打包 `A2_B2_VG_FSCA_SAM2L_test35.zip`；
  - Part B1 过门 → **成对打包** `B0_FDTA_ORIG_test35.zip` 与胜出插件包（`B2_FDTA_VG_HYGIENE_test35.zip` / `B3_FDTA_VG_FSCA_SAM2L_test35.zip`）；
  - 所有 ZIP 必须通过 35 段 / 38,551 帧、零 GT、`dancetrack0003` 200 帧物理截断校验。
- **硬件安全与预算硬顶**：
  - **永久禁用物理 GPU 0 与 GPU 5**，仅使用固定 UUID 白名单物理 GPU **`1,2,3,4,6,7`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；严禁修改基础 `mot-det` 环境或覆写 S26–S32 产物；
  - 总墙钟 **`<= 10.0h`**、总卡时 **`<= 45.0 GPUh`**、新增数据盘 **`<= 30.0 GiB`**、单阶段常规修复最多 `2` 次；遇任何 Xid / PCIe / NaN 立即停机保留现场；
  - 执行顺序：`Stage A0 → Stage A1 → Stage B (Part A) → Stage C (Part B1) → Stage D (条件 test35) → Stage E (报告导出、独立只读 EXPERIMENT_AUDIT.md & CLAIMS_FROM_RESULTS.md、更新 governance 文档后停止，严禁自动 commit/push 或上传)`。
