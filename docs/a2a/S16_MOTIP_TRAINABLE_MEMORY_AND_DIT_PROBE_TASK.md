# S16：MOTIP 洁净多卡可训练基线、抗遮挡双尺度上下文与交互 DiT/流匹配探针

> 状态 **已完成 Stage A、B1/B2 和 Stage C v3–E**。B2 判定为 `DROP_FM_RETAIN_DETERMINISTIC`。Stage C 的五项数值达标，训练上下文存在协议偏差，晋级暂缓。当前停在 Stage E，待研究端审阅。[LATEST](LATEST.md) · [Stage C v3 服务器回传](S16_STAGE_C_V3_SERVER_RETURN_20261203.md)
> 当前冻结协议：[v3 · Stage C 运行冻结协议](../../manifests/protocols/s16_c_runtime_v3_20261202.yaml)（替代 [Stage C 草案](../../manifests/protocols/s16_c_runtime_proposal_20261202.yaml)）；基础硬件与 B1/B2 协议：[v2 · GPU5 隔离六卡修订](../../manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261202_v2.yaml)；历史协议：[v1 · 事故前设计](../../manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261201.yaml)。
> 硬件注意事项：[GPU5 PCIe Link Down / Xid 79 事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)。
> 前置权威报告：[S14 报告](../../reports/feasibility/s14_online_id_recovery_v1/README.md)、[S15 报告](../../reports/feasibility/s15_motip_branch_evidence_v1/README.md)。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[任务书模板](../templates/server_experiment_task.md)、[服务器报告规范](../experiment_reporting.md)。

## 身份与决策

- **Task ID / 版本 / 日期：** `S16`（`s16_motip_trainable_memory_and_dit_probe_20261201`） / v1 / 2026-12-01。
- **硕士论文科研定位：** 按 [AGENTS.md](../../AGENTS.md) 毕业论文目标与“按成功概率 × 论文亮点渐进验证、1–2 轮硬止损”策略，正式结束此前冻结权重局部启发式外挂路线（S10–S15），在物理 GPU5 隔离后使用 **6 张暂时允许的 RTX 4090（物理 GPU 1/2/3/4/6/7，GPU 0 与 GPU5 禁用）** 开展两项相互补充、互不拖延的高价值验证：
  1. **主线 Tier 1（最高成功概率，MOTIP 可训练创新）：** 先锚定官方 MOTIP 在**完全未见过的 `DanceTrack val`（25 段）** 上的真实基线与错因结构，再在无泄漏内部开发划分（`motion_train32 -> motion_dev8`，严格禁止加载见过 `dev8` 的 DanceTrack 关联权重）上做**同初始化、同配方可训练对比**：`M_BASE_CLEAN` vs `M_OUR_TIER1`（冲突门控双尺度上下文原型 `DualScaleContext` + 近邻同装难负例对比 `L_inst_nce` + 遮挡删框拒绝/防 `newborn` 校准）。
  2. **高亮点探针 Tier 3（科学检验 DiT / 流匹配在 MOT 中的真实动力学边界）：** 不做已被 `DiffMOT`/`DiffuTrack` 占满且收益微弱的单目标 4D 框预测，而是在 `motion_train32 -> motion_dev8` 真实多目标交叉遮挡断片（`gap ∈ [2, 15]`）上，做**严格等结构对比**：`ConstVel` vs **确定性交互 DiT 回归 (`DET_INTERACT`)** vs **多智能体交互条件流匹配 DiT (`FM_INTERACT`, 2/4 步 ODE)**，专门检验 FM 是否在**真实遮挡缺口桥接与正负干扰边际（true-vs-distractor margin）**上稳定胜过同骨干确定性回归对照。
- **前置报告与永久停止范围：** 维持对 `S10–S13` CAMEL 局部修补分支、`S14` 冻结外观事后互换、`S15` 冻结 MOTIP 双分支启发式（`SELF/PREFIX/MIX`）的 `STOP_CURRENT_METHOD` 决定，均不再复测或调参。
- **执行边界。** 事故前的七卡 `s16_a_ddp100_v1` 因物理 GPU5 `PCIe Link Down / Card not present / Xid 79` 作废。后续 GPU attempt 以 UUID 选择，并在启动前核对 UUID、PCI、物理编号和占用。B1/B2 已回传，自动推进依赖前序验收与下阶段科学定义冻结。
- **允许主张与不允许主张：**
  - 允许主张：Stage B1 建立的 `DanceTrack val` 官方基线与错因比例；Stage B2 `FM_INTERACT` 相对同架构 `DET_INTERACT` 的多目标遮挡动力学定量差异（正或负均如实报告）；Stage C 同数据（`train32`）、同未污染初始化、同训练配方下 `M_OUR_TIER1` 相对 `M_BASE_CLEAN` 在 `dev8` 上的因果机理增量。
  - 不允许主张：禁止把见过 `DanceTrack train`（含 `dev8`）的官方 `MOTIP` 权重直接拿来当 `dev8` 消融基线；禁止仅凭 `best-of-K` 位移误差宣称 FM 改善关联（必须同时看 `top-1` 与干扰者 `margin`）；禁止在单轮 `dev8` 上继续微调超过 2 轮。
- **正 / 负 / 边界结果导致的 S17 明确决策（防陷入硬门槛）：**
  - **Tier 1 晋级门（`ESCALATE_TO_FULL_BENCHMARK_CONFIRMATION`）：** 若在无泄漏 `train32 -> dev8` 上，`M_OUR_TIER1` 相比 `M_BASE_CLEAN` 取得 **`HOTA >= +1.5` 且 `AssA >= +2.0`**（且在 `0012 / 0020 / 0044` 三大密集交互视频上总 IDSW 净降 **`>= 15%`**、逐视频 `>= 5/8` 胜出）→ **停止 `dev8` 开发**，S17 直接冻结机制做完整消融、多 seed（`13/37/73`）训练并打 **官方 `DanceTrack train -> val / test` + `SportsMOT`** 论文主实验。
  - **Tier 3（DiT/FM 探针）去留裁决：**
    - 若 `FM_INTERACT`（2 或 4 步）在 `gap = 2..15` 遮挡桥接上相对同结构 `DET_INTERACT` 明显提升 **目标重连 Top-1 准确率 / 正负干扰边际（`>= +3%`）与真框 IoU** → S17 正式将交互 DiT/FM 作为“长遮挡 `newborn` 断片桥接器”接入 `M_OUR_TIER1` 闭环验证；
    - 若 `FM_INTERACT` 持平或劣于 `DET_INTERACT` → **果断保留确定性交互 Transformer、永久舍弃 Flow Matching ODE 采样分支**，以实证终结概率生成运动路线悬念。
  - **若 Tier 1 与 Tier 3 双双未过各自门槛：** 暂停在 MOTIP `TrajectoryModeling` 内部改记忆，复核 Stage B1 `DanceTrack val` 错因分布，转向轨迹级图自愈或可见性/姿态物理遮挡方向。

## 科学设计

- **可否定假设：**
  - `H_val_diag`：官方 MOTIP 在未见过的 `DanceTrack val`（25 段）上的主要 Association 损失来源并非对称双人 2 帧平局，而是**密集重叠期外观同质混淆**与**长遮挡（`gap >= 2`）后分裂成 `newborn` 的断片损失**。
  - `H_dit_fm`：在多目标交互遮挡缺口（`gap = 2..15`，给定交叉前后邻域多人的轨迹与速度条件）上，**交互条件流匹配 DiT (`FM_INTERACT`)** 相比等参数、同输入、同损失监督视野的 **确定性交互 DiT 回归 (`DET_INTERACT`)**，更能捕捉多模态避让穿插动力学，提高无 GT 选样下的重连辨别边际（True-vs-Distractor margin）。
  - `H_motip_ours`：从同一无 DanceTrack 泄漏的预训练检测初始化出发，在 `motion_train32` 上训练的 **`M_OUR_TIER1`**（`DualScaleContext` + `L_inst_nce` + `p_occ_drop` 抑制监督）在完全同算力与同样本暴露下，在未见 `motion_dev8` 上稳定超越原版可训练 **`M_BASE_CLEAN`**，显著抬升 `0012 / 0020 / 0044` 的 `AssA` 并削减 `IDSW`。

- **Stage B1：官方 MOTIP `DanceTrack val` 无泄漏锚定与错因解剖（零训练）**
  - **条件：** 复用 S15 已验证之官方 `MOTIP`（`r50_deformable_detr_motip_dancetrack.pth`, SHA256 `c642793c...`, `Hungarian@0.3` 及官方默认 `object-max@0.2`）在完整 **`DanceTrack val`（25 段、25,508 帧）** 跑闭环评估。
  - **强制审计前提（Stage A 核实）：** 检查 `MOTIP` 仓库训练说明与配置文件，明确登记该官方权重是否仅在官方 `train` 训练（若无法排除 `val` 重叠须如实标注）。
  - **错因解剖导出：** 离线统计 `val` 上全部官方 TrackEval IDSW / 断片事件中，① `newborn` 新建分裂（同一 GT 前轨消失 `gap >= 1` 帧后以新 ID 重现）占比；② 在场互换/错抓（真目标可见或与邻居 `IoU >= 0.30`）占比；③ 遮挡缺检期转移占比——用于直接验证 `H_val_diag` 与后续 `S17` 定位。

- **Stage B2：Tier 3 交互运动学 DiT/流匹配 vs 确定性 DiT 公平探针（`train32` 训、`dev8` 测，无闭环污染）**
  - **为什么做离线固定遮挡缺口基准：** 排除闭环阈值/匈牙利干扰，先用最小成本回答“在相同多目标交互信息下，Flow Matching 到底比确定性 DiT 强不强”。
  - **样本构建（严格只用 `motion_train32` GT 轨迹训练、`motion_dev8` GT 轨迹评测，零泄漏）：**
    - 提取视频内真实发生过 **`IoU >= 0.15` 交互或拥挤邻域（同帧最多 `N_max = 8` 个最近邻）** 的时序窗，其中目标轨迹 $i$ 在中心或末尾存在人工掩蔽/自然缺失的连续缺口 $\Delta t \in [2, 15]$ 帧（模拟 MOTIP 中丢失 $\Delta t$ 帧后需要在重出帧把检测配回前轨的场景）：
      - 历史上下文：缺口前 $L_{\text{pre}} = 10$ 帧自身与邻域各人的归一化框 $(c_x, c_y, w, h)$、帧间速度 $(v_x, v_y)$、可见掩码及相对中心位移；
      - 目标预测：跨过 $\Delta t$ 后重出帧的归一化相对框增量 $y = (\Delta c_x/w_0, \Delta c_y/h_0, \log(w/w_0), \log(h/h_0)) \in \mathbb{R}^4$，以及条件化注入跨缺口中间时刻邻域轨迹的可见观测（仅使用到待预测帧为止的因果邻域观测！）。
  - **严格等结构三对照（同一数据集缓存、同参数规模约 `1–3M`、同 40 epochs、同训练 `seed=13`）：**
    1. **`B2_CONST_VEL`：** 仅用缺失前最后 2~4 帧加权最小二乘匀速阻尼外推（复用 S12 经过验证的 `compute_causal_extrapolation`）的解析基线；
    2. **`B2_DET_INTERACT`：** 多目标交互 DiT-Backbone（含时间自注意力 + 目标间空间交互交叉注意力 + $\Delta t$ 条件编码），**直接确定性输出 4D 预测 $\hat{y}$**（Smooth-L1 + GIoU 损失）；
    3. **`B2_FM_INTERACT`：** **与 `B2_DET_INTERACT` 完全相同的交互 Transformer 骨干**（仅增时间步 $s \in [0, 1]$ AdaLN/Cross-Attn 条件注入），使用条件流匹配损失 $\mathcal{L}_{\text{CFM}} = \mathbb{E}_{s, u \sim \mathcal{N}(0,I)} \|v_\theta(y_s, s, \text{ctx}, \Delta t) - (y - u)\|^2$ 训练，推理用固定 `2-step` 与 `4-step` Euler 积分生成 $K=8$ 样本，并**严禁使用 GT 选样**：使用样本均值框 / 核密度最高分（或对真实重出框 + 同帧真实重叠干扰框计算负对数似然/最大匹配概率）来评测！
  - **决定性评测指标（不骗自己）：** 除标准 ADE/IoU 外，**主看无 GT 选样下的“真实重出检测 vs 同帧最近干扰检测”判别成功率（Top-1 命中率、正负候选分数边际 AUROC）**，按 $\Delta t \in \{2\text{--}4, 5\text{--}8, 9\text{--}15\}$ 分层报告。

- **Stage C：Tier 1 核心方法训练对比（`motion_train32 -> motion_dev8`，6× RTX 4090 DDP，严格同初始化）**
  - **公平初始化锁（关键防泄漏条款）：**
    - 严禁加载在 `DanceTrack train`（含 `dev8`）预训练过的 `r50_deformable_detr_motip_dancetrack.pth` 作为 Stage C 初始权重！
    - 必须采用 **仅在 COCO 上预训练过的 Deformable-DETR 权重**（已解析为官方 `r50_deformable_detr_coco.pth`, SHA256 `64865b1d...ba98`；明确拒绝已在 DanceTrack 目标域预训练的 `r50_deformable_detr_coco_dancetrack.pth`），分别从完全相同初始化、相同 6-GPU DDP（`CUDA_VISIBLE_DEVICES=1,2,3,4,6,7`，逻辑 `cuda:0..5 -> physical 1,2,3,4,6,7`）、相同 `seed=13` 严格在 **`motion_train32`（32 段）** 上训练以下两臂（`train` 不包含 `dev8`）：
  - **两臂受控对照：**
    1. **`M_BASE_CLEAN`（洁净原版 MOTIP 训练基线）：** 上游 `MOTIP@ffc0e905` 原版 `TrajectoryModeling` + `IDDecoder` + 原生损失与训练采样（仅把训练集列表设为 `motion_train32`），保存最终及固定官方评估规则 checkpoint（按协议预先固定为训练最后 epoch，不用 `dev8` 挑 epoch）。
    2. **`M_OUR_TIER1`（抗遮挡双尺度上下文 + 近邻实例对比 + 遮挡删框拒绝）：** 在 `M_BASE_CLEAN` 完全相同训练总步数、数据流与检测器初始化上，加入三项紧密协同的可训练模块：
       - **① `DualScaleContext`（冲突感知双尺度身份记忆）：** 对每条轨迹历史帧计算与同帧最近邻检测的因果重叠度 $c_t = \max_{j \neq t} \text{IoU}(b_t, b_j)$，学习轻量化冲突门控权重 $g_t = \sigma(\text{MLP}([c_t, \text{conf}_t, \Delta t]))$ 聚合“纯净长期身份原型向量 $p^{\text{clean}}_i$”，同时保留近端历史窗口加显式因果速度/外推位置偏移编码 $(\hat{b}_t - b_t)$ 喂入 `TrajectoryModeling` 与 `IDDecoder`；
       - **② `L_inst_nce`（近邻同装难负例实例对比损失）：** 对送入 `TrajectoryModeling` 前的同帧检测特征（或 ID token 投影头特征），仅在含 `IoU >= 0.15` 空间邻近或同帧 Top-4 近邻不同 GT ID 的样本上计算带温度（$\tau=0.07$）实例对比 InfoNCE 损失（权重 $\lambda_{\text{nce}} = 0.25$），显式拉开同款服饰邻近个体嵌入；
       - **③ `Occlusion-Drop Newborn/Suppress`（遮挡缺检抑制监督）：** 在训练序列采样帧中，对存在 `IoU >= 0.25` 空间重叠干扰者的轨迹以 $p_{\text{occ}}=0.20$ 随机移除其真值目标检测（保留同帧重叠干扰检测），并监督 `IDDecoder` 对这些重叠干扰检测输出该失去目标之 `ID word` 的概率不超过拒识边界（以交叉熵/Hinge 联合引导识别为邻者或 `newborn`，权重 $\lambda_{\text{occ}} = 0.20$）。

- **Stage C v3 冻结执行修订（2026-12-02 23:40 经用户授权生效）：**
  - Stage A 六卡实测“冻结 DETR（`160.613s/100步`）仅比全微调（`166.995s/100步`）快 `3.8%`”，从 COCO-only 权重起步冻结 DETR 加 `1 epoch` 将导致严重欠拟合。因此 Stage C 正式按 [s16_c_runtime_v3_20261202.yaml](../../manifests/protocols/s16_c_runtime_v3_20261202.yaml) 冻结执行：两臂均 **全微调 DETR（沿用上游 `DETR_NUM_TRAIN_FRAMES` 正数默认）**、对称训练 **`3 epochs`**（`16,653` 步/臂，`MultiStepLR(milestones=[2], gamma=0.1)`）、取 epoch 3 最终权重按 `object-max@0.20` 单次闭环评估 `dev8`，并按已冻结的 `DualScaleContext` + `L_inst_nce` + `Occlusion-Drop` 完整实现通过短测验收门禁（同源参数一致、开关关闭等价、纯因果无 GT 泄漏、梯度到达可训头/投影、6 卡逐 rank 有限性 + 零 GPU 错误）后自动连续完成 Stage C–E。
  - 原先 Stage A 时的临时预算降级条文保留作历史审阅记录，Stage C 现以 `v3` 冻结协议及下述新预算为准。
  - 本地仅交付任务书与协议；服务器须在 Stage A 读取 `/media/imc/data/mot-data/third_party/MOTIP`（`ffc0e905`）的 `configs/r50_deformable_detr_motip_dancetrack.yaml`、`train.py`、`submit_and_evaluate.py`、`data/dancetrack.py`（确认其如何读取序列列表）、`models/motip/` 及本地 weights 目录，核清并写入 `source_audit.json`：
    1. COCO-only 权重已核实并下载；事故前七卡吞吐结果无效。用户批准后须重新测六卡 DDP 耗时、显存、温度与功耗，且保存前后内核 Xid/PCIe 错误增量；
    2. **预写算力自适应降级预案（防 Stage C 超时超预算）：** 先执行六卡 10-step 满载 smoke；零新 Xid/Link Down/掉卡且训练有限，才执行六卡 100-step 摸底并投影完整 `motion_train32` epoch。若官方全微调双臂总计 `> 8.0` 墙钟小时（或 `> 55` 总 GPU 卡时），两臂同步冻结 DETR 或同步缩短 epoch；不得沿用事故前七卡投影，且两臂严格同 world size、初始化、步数与样本暴露。
    3. 核实 `MOTIP` 官方 `DanceTrack val` 数据目录与 TrackEval 评测管线接口，确认与 `DanceTrack val` 25 段、25,508 帧完全匹配。

## 执行矩阵

| stage / ID | 输入与范围 | 操作 / 命令入口及实现责任 | 必须回传 | 通过条件 | 通过后 / 失败后 |
|---|---|---|---|---|---|
| **A：源码审计、事故隔离、六卡 smoke/速度锁与单测** | `MOTIP@ffc0e905`、COCO-only 权重、train/val | A0 只读审计已完成；事故前七卡 attempt 作废。用户批准后以 `CUDA_VISIBLE_DEVICES=1,2,3,4,6,7` / world size 6 跑 10-step 满载 smoke，核对零新 Xid/PCIe 错误、有限 loss/grad、逐卡温度/功耗/显存；仅通过后再跑六卡 100-step 并锁定对称配方 | `source_audit.json`、事故记录、两份不可覆盖 attempt、六卡 runtime lock、内核错误前后差、单测结果 | GPU0/GPU5 均未暴露；零新硬件错误；资产和单测 PASS | **通过才自动进 B1**；任何硬件错误立即停止、禁止自动重试 |
| **B1：官方 MOTIP `DanceTrack val` 基准与错因分布** | 官方 MOTIP ckpt (`c642793c...`) + `DanceTrack val`（25 段，25,508 帧） | 使用 `Hungarian@0.3` 与 `object-max@0.2` 跑完整官方 `val` 闭环评测，并对全部官方 IDSW / `newborn` 断片按“缺检后断片 vs 在场交叉互换 vs 重度重叠”分类统计 | 2×25=50 条逐视频 + 2 条 `COMBINED_SEQ` 指标 + `val` 错因分布表 | 零 GT 泄漏、导出误差 `0.0`、25/25 段完整 | **自动进 B2** |
| **B2：Tier 3 交互运动学 DiT/FM vs 确定性 DiT 探针** | `motion_train32`（训） / `motion_dev8`（测）真实多目标交互遮挡缺口样本（`gap ∈ [2,15]`） | 同参数、同交互输入、40 epochs `seed=13` 对比：`B2_CONST_VEL` vs `B2_DET_INTERACT` vs `B2_FM_INTERACT`（2/4 步 ODE，`K=8` 无 GT 选样） | `gap` 分层重连 Top-1 命中率、True-vs-Distractor Margin AUROC、ADE/IoU、训练曲线、单样本耗时 | `0` 非有限梯度、无未来信息泄漏、得出明确 `FM vs DET` 优劣表 | **自动进 C** |
| **C：6 卡 DDP 洁净可训练对比 (`train32 -> dev8`)** | `motion_train32`（`32` 段）训；`motion_dev8`（`8` 段）闭环评测；严格无 `dev8` 预训练权重 | 同 COCO/洁净初始化、同六卡 allowlist/world size/配方、`seed=13` 分别完整训练 **`M_BASE_CLEAN`** 与 **`M_OUR_TIER1`**，并在 `motion_dev8` 做闭环 TrackEval 与按 `0012/0020/0044` 重点分解的机制回放 | 两条完整 `learning_curves.csv`、`M_BASE_CLEAN` vs `M_OUR_TIER1` 的 `dev8` 2×8=16 逐视频 + 2 总体指标、`0012/0020/0044` IDSW 与 `newborn` 改善对比、最多 16 例案例 | `0` 非有限梯度、新进程重载 diff `0.0`、两臂算力/配方严格对称、导出误差 `0.0` | **通过自动进 D/E** |
| **D/E：报告交付、两线裁决与交接** | A–C 全部产物 | 运行报告导出与校验脚本，汇总 **Tier 1 晋级判定** 与 **Tier 3 DiT/FM 保留/放弃判定**，更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` | `reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/` 完整包 + 审计自检 | `checks.json` 与 `artifacts.json` 全校验通过 | **停在 E，交回研究端拍板 S17 正式确认矩阵**；无授权不 commit/push |

- **预期规模计数：**
  - Stage B1 官方 `val` 基准评测：`2` 组（`25` 段 × `2` = `50` 逐视频行）。
  - Stage B2 离线交互 DiT 探针训练：`2` 次轻训练（`DET_INTERACT`、`FM_INTERACT`，`~1–3M` 参数，`40 ep`）+ `1` 次解析对照（`ConstVel`）。
  - Stage C 6 卡 DDP 可训练主对比：`2` 次完整训练（`M_BASE_CLEAN` vs `M_OUR_TIER1`，`seed=13`）+ `2` 组 `dev8` 闭环评测（`16` 逐视频行）。
- **预算与安全约束（6 张暂时允许的 RTX 4090）：**
  - 唯一多卡 allowlist：`CUDA_VISIBLE_DEVICES=1,2,3,4,6,7`；**物理 GPU0 与 GPU5 禁用**。应用隔离不能代替 GPU5 的 BIOS/物理隔离，硬件排查属管理员责任。
  - 预算上限（按 Stage C v3 用户批准修订）：Stage C 放宽至墙钟 `≤ 22.0h` / 卡时 `≤ 132.0 GPUh`（两臂 `3 epochs` 全微调投影约 `15.45h / 92.70 GPUh`，预留额外模块与评测余量）；S16 全系列总毛卡时上限同步放宽至 **`≤ 145.0 GPUh`**（含 A/B1/B2 已花费约 `1.4 GPUh` 与事故下界 `0.334 GPUh`），D/E `≤ 2h`；新增数据盘存储 `≤ 45 GiB`（保留 `≥ 50 GiB` 空闲）。
  - 每项工程阻断最多 `2` 次兼容性修复，保留完整失败 attempt 目录。

## 回传和停止点

- **权威报告目录：** `reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/`（大型数据/权重/日志放 `/media/imc/data/mot-data/runs/s16_motip_trainable_memory_and_dit_probe_20261201/`）。
- **研究端凭 Git 即可回答的三个核心决策问题：**
  1. 在未见过的官方 `DanceTrack val`（25 段）上，原生 `MOTIP` 到底拿多少 HOTA / AssA / IDSW？其主要关联失误里 `newborn` 遮挡分裂 vs 在场交叉互换各占多少比例？
  2. 在严格等骨干、等信息的 `gap = 2..15` 多目标交互遮挡补全测试中，`FM_INTERACT`（DiT + Flow Matching）是否真正超过确定性 `DET_INTERACT` 提升无 GT 选样下的重连判别力？是否值得保留进 S17？
  3. 在无泄漏同初始化 `train32 -> dev8` 上，`M_OUR_TIER1`（双尺度冲突原型 + 近邻实例对比 + 遮挡删框拒绝）相比原版 `M_BASE_CLEAN` 是否明显压低 `0012 / 0020 / 0044` IDSW 并越过 `HOTA >= +1.5 / AssA >= +2.0` 晋级门，从而立刻在 S17 启动多 seed + 全量 `DanceTrack train -> val / test` + `SportsMOT` 论文确认？
- **最后一个允许自动执行的步骤与本轮明确不运行项：**
  - 最后自动步骤为 **Stage E（标准报告导出与状态同步）**。
  - **本轮明确不运行**：multi-seed（`37/73`）、官方 `DanceTrack test` 提交、`SportsMOT` 训练评测、S15 冻结分支权重微调、未授权的 `git commit` / `git push`。
