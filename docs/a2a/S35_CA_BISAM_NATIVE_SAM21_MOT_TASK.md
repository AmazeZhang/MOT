# S35 服务器实验任务书：Phase 2 破局主线 `CA-BiSAM`——100% 开放许可 `SAM 2.1 Large` 原生竞争感知记忆 + 接触岛短窗双向仲裁 + 模态-非模态框协同

> 状态：**`DESIGN_READY_NOT_RUN`**（研究端已完成 Phase 2 文献调研、开放底座核实与协议冻结，尚未在服务器执行、尚未产生任何新指标）
> 规则：[研究端任务规范](../experiment_task_contract.md) · [服务器报告规范](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
> 冻结协议：[s35_ca_bisam_native_sam21_mot_20261212.yaml](../../manifests/protocols/s35_ca_bisam_native_sam21_mot_20261212.yaml)（`version: 1`）

---

## 一、身份与决策

- **任务 ID / 版本 / 日期**：`s35_ca_bisam_native_sam21_mot_20261212` / `v1` / `2026-12-12`。
- **前置权威报告与已封板边界**：
  - Phase 1（S21–S34）轻量单通实时路线 `356K B2_PAFPN_RT` 已完整收口、审计 `PASS` 并完成二次冷备（[S34 权威报告](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/README.md) · [论文汇总包](../thesis_paper_pack/README.md)），DanceTrack `val25 = 59.607 ± 0.583`（`s73 60.246`）、官方盲测 `test35 = 61.80`；CVPR 2026 `FDTA` 同机 `val25 = 64.638 / 64.919 (Hungarian)`（[S33 权威报告](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/README.md)）。
  - **已停止且严禁重复的路线**：`B2_PAFPN_RT` 微调、`Hybrid-OC`、`SAM 2.1` 离线剪影/遮挡蒸馏（S30/S31）、冻结特征接 `MOTIP`（S28）、联合 `R50-DETR MOTIP + VDA-Adapter`（S29）、事后局部 `SAM 2.1` 框置换外挂与 `FDTA` 硬掩码（S33）、以及空仓库 `TripleJoy/SAM2MOT`（S32）。
  - **许可与开放边界**：**严格禁止使用任何 Meta 人工审批受限（Gated）权重（如 `SAM 3 / SAM 3.1`、`DINOv3`）**；本任务 100% 构建于 Apache 2.0 / MIT 开放可复现资产（已落盘的 `sam2.1_hiera_large.pt` + 干净 `train40 YOLOX-X` + Apache 2.0 `DINOv2`）。
- **唯一核心科学问题与论文主张定位（第 5 章 / 顶会级创新主线）**：
  - **核心问题**：*在完全不依赖受限大模型（`SAM 3`）、不重训检测器、且与 Phase 1 共享完全相同冻结 `train40 YOLOX-X` 检测输入的条件下，能否通过在原生 `SAM 2.1 Large` 分割跟踪主循环中引入三大递进机制——① 竞争感知分层记忆保洁（M1，严格 0 延迟在线）、② 接触岛受控短窗双向掩码+`DINOv2` 净化特征仲裁（M2，`<= 45` 帧 / `1.5–2s` 近在线）、③ 遮挡感知模态-非模态框协同（M3）——一举打破 2D 框级/事后补丁的 `60–65 HOTA` 天花板，将未见 `DanceTrack val25` 推至 **`70–75+ HOTA`**（对应盲测 `test35 76–82+`），并清晰证明每一模块的独立因果净增益？*
  - **任务类别**：Phase 2 新范式方法构建 + 严格同输入 5 臂受控消融 + 盲测 `val25` 验证 + 条件 `test35` 打包。
- **最强相关对照与唯一变化因素**：
  - 内部强对照：`S0_SAM2_NATIVE_BASE`（干净原生 `SAM 2.1` 流式跟踪基线，修复 S30 `30.35 HOTA` 崩盘）；并逐级递进 `S0 → S1 (M1) → S2 (M1+M2) → S3_RULE_CTRL (解析框替换对照) → S3_CA_BI_AMODAL (M1+M2+M3)`；
  - 外部同底座/同机强对照：Phase 1 `B0_OCSORT (54.547)`、`B2_PAFPN_RT (59.607 / 60.246)`、`S30 TEACHER_YOLOX_SAM2_REF (30.346)` 与 CVPR 2026 `FDTA (64.638 / 64.919)`。
- **结果如何改变决定**：
  - **正向过门**（`val25` 严格在线 `S1 >= 68.0` 且净胜 `S0 >= +1.5`，或近在线 `S2/S3 >= 70.0` 且净胜 `S1 >= +1.0` & `S0 >= +2.5`）：自动完成 Stage D 盲测 `test35` 成对打包；研究端复核后立项 **S36**（引入 Apache 2.0 强检测器 `RF-DETR / Co-DINO` 冲刺 `test35 80–84+` + 跨库验证 **SportsMOT `val45`** + 3 种子/稳定性复核）。
  - **负向未过门**（Stage B `motion_dev8 < 66.0` 或 Stage C 未过硬门）：按防兔子洞政策立即停机并回传完整失败归因（记忆劫持率、接触岛命中/误改率、模态框 `DetA` 损益），严禁在 `val25` 上事后调参或盲目扩跑，由研究端裁决是精确修复单一瓶颈还是切换范式。

---

## 二、科学设计（核心公式、五臂对照与防泄漏边界）

### 2.1 共享原生 `SAM 2.1 Large` 流式多目标引擎（解决 S30 崩盘与 24 GB 显存 OOM）
- **单次前向共享图像编码**：每帧 $t$ 仅调用一次 `predictor.forward_image(frame_t)`，跨全部 $N_t$ 条活跃轨迹共享 FPN 特征；RTX 4090 D（`sm_89`）下开启 `torch.autocast("cuda", dtype=torch.bfloat16)`（若检出任何非有限值则回退 FP32 并在 `runtime_lock.json` 披露）。
- **常数显存界（`O(N_t)` 主动剪枝）**：DanceTrack 长序列达 `2,400` 帧，**严禁将全视频 `maskmem_features` 滞留在 GPU**！每条轨迹仅保留当前有效记忆槽（`1` 个干净条件锚帧 + 最多 `6` 个选中非条件记忆帧），过期帧张量立即从 GPU 释放，确保全流程峰值显存严格 **`<= 18.0 GiB`**。

### 2.2 五臂严格受控实验矩阵（全部共享冻结 S26 `train40 YOLOX-X 800×1440` 检测缓存）

| 条件 ID | 延迟属性 | 相对前一级唯一变化 | 核心机制与数学定义（服务器端负责在 `scripts/s35_*.py` 实现并锁哈希） |
| :--- | :--- | :--- | :--- |
| **`S0_SAM2_NATIVE_BASE`** | 严格在线 (`0` 帧) | 干净原生基线 | 标准轨迹管理系统（TMS）：按 $\tau_{\text{det}}$ 过滤 `YOLOX-X` 检测框 → 掩码外接框 + 掩码-框覆盖度匈牙利匹配 → 未匹配高分框仅当与已占联合掩码 $M_{\text{occ}}$ 重合率 $< \tau_{\text{new}}$ 时以 `SAM 2.1` 框提示初始化新轨 → 连续 $T_{\text{lost}}$ 帧掩码 logit $< \tau_{\text{lost}}$ 则删除 → 标准有界 FIFO 记忆库 → 输出紧包可见（Modal）掩码框。 |
| **`S1_CA_MEM_ONLINE`** *(M1)* | 严格在线 (`0` 帧) | **竞争感知分层记忆保洁 (`CA-Mem`)** | ① **像素排他仲裁**：重叠像素归属局部 logit 更高轨迹，抑制双掩码融合；<br>② **逐轨遮挡遥测**：计算 `SAM 2.1` 目标 logit $\ell_i(t)$、最大邻域掩码重合 $\text{mIoU}_i(t)$、**排他可见率** $\nu_i(t) = \frac{|M_i \setminus \bigcup_{j\neq i} M_j|}{\max(|M_i|, 1)}$、以及卡尔曼/速度运动一致率 $s^{\text{mot}}_i(t)$；划分四态：`RELIABLE / CONTESTED_OCCLUDED / LOST / TERMINATED`；<br>③ **竞争期记忆隔离（Quarantine）**：一旦轨迹处于 `CONTESTED_OCCLUDED` 或在重叠竞争中落败（$\ell_i < \ell_j$ 且 $\text{mIoU}_{ij} > \tau_{\text{occ}}$），**严格禁止将当前帧写入其记忆库**；<br>④ **分层高质量记忆库**：维护 `1` 槽最佳干净条件锚（仅在干净高重合帧触发质量刷新）+ 最多 `6` 槽按 $(\ell_i \cdot \nu_i \cdot s^{\text{mot}}_i)$ 排序的 `RELIABLE` 记忆帧；<br>⑤ **干净锚点失联召回**：`LOST` 轨迹在 $T_{\text{lost}}$（如 `45` 帧）内遇到未匹配检测框时，先与冻结干净锚点（排他掩码 `DINOv2` 余弦 + 运动门）比对，过门则恢复原 ID 而非开新号。 |
| **`S2_CA_BI_ISLAND`** *(M1+M2)* | 受控近在线 (`<= 45` 帧 / `1.5–2s`) | **接触岛短窗双向掩码+净化 `DINOv2` 仲裁 (`BI-Island`)** | ① **稀疏接触岛聚类**：将相邻/重叠（`box_IoU > 0.15` 或 `mIoU > 0.05` 或邻域内含 `CONTESTED/LOST` 轨）的 $K$ 条交互轨迹（$2 \le K \le 8$）聚为局部时空接触岛 $\mathcal{I} = (\mathcal{T}_{\text{in}}, [t_{\text{pre}}, t_{\text{post}}])$，**强制上限 $W_{\max} \le 45$ 帧**（非接触帧 0 额外延迟/开销）；<br>② **局部逆向 `SAM 2.1` 传播**：仅针对岛内 $K$ 条轨迹，从岛末干净分离帧 $t_{\text{post}}$ 逆向传播回入岛前干净帧 $t_{\text{pre}}$（复用帧特征缓存），得到前向一致矩阵 $F_{ij}$ 与逆向一致矩阵 $B_{ji}$；<br>③ **掩码净化 `DINOv2` 表观亲和度**：在 $t_{\text{pre}}$ 与 $t_{\text{post}}$ 提取开放许可 `DINOv2` 密集特征，**严格仅在非重叠排他可见像素掩码 $M_i^{\text{excl}}$ 内池化**（零遮挡者像素污染），计算干净原型余弦 $A^{\text{dino}}_{ij}$；<br>④ **联合二分仲裁 + 有状态记忆同步**：求解 $S_{ij} = \alpha_f F_{ij} + \alpha_b B_{ji} + \alpha_a A^{\text{dino}}_{ij} + \alpha_m M^{\text{kin}}_{ij}$ 最优 1-to-1 置换，仅当置信边际 $\ge \delta_{\text{bi}}$ 时执行置换，**且同步改写岛内 ID 并交换/对齐 $t_{\text{post}}$ 处的干净记忆库与锚点**（彻底修复 S33 无状态事后改框的级联失效）。 |
| **`S3_RULE_CTRL`** *(M1+M2+解析对照)* | 受控近在线 (`<= 45` 帧) | **零参数解析非模态框替换对照** | 当轨迹处于部分遮挡（$\nu_i < \tau_{\text{amodal}}$ 或掩码高度较干净滑动尺度缩水 $< 0.85$）且存在 1-to-1 匹配的 `YOLOX-X` 完整框向被遮挡侧外扩时，直接采用匹配的 `YOLOX-X` 框；用于检验“简单解析替换”本身能回收多少 `DetA`。 |
| **`S3_CA_BI_AMODAL`** *(完整 `CA-BiSAM`)* | 受控近在线 (`<= 45` 帧) | **轻量学习型遮挡感知非模态框对齐头 (`<50K` 参数)** | 极轻量残差 MLP（`<50K` 可训练参数，固定 `seed=73`，零初始化残差头保证 step-0 等价基线；损失为 `GIoU + SmoothL1`）。输入：归一化可见掩码框、匹配 `YOLOX-X` 框与置信度、排他可见率 $\nu_i$、`SAM 2.1` logit、Top-2 重叠邻居相对几何与 $\text{mIoU}$、以及轨迹滑动干净身体尺度；输出带安全幅值限幅的非模态完整框。**严防泄漏**：Stage B 仅在 `motion_train32` 拟合（对 `motion_dev8` 不可见）；Stage C/D 在完整 `train40` 拟合（对 `val25/test35` 100% 不可见）。 |

### 2.3 数据职责、防泄漏与因果性硬边界
- **参数标定子集**：`DanceTrack train40[::8]`（5 段训练序列，固定小网格离散标定，`runtime_lock.json` 记录完整候选网格与选定值；**严禁在 `val25` 调参**）。
- **开发冒烟与快速闸门**：`motion_dev8`（[dancetrack_motion_train_dev_v1_20261112.yaml](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml)，8 段 / `7,565` 帧）。**必须诚实标注**：因冻结 S26 `train40 YOLOX-X` 训自完整 `train40`，`motion_dev8` 仅作工程速度/显存与防兔子洞快速闸门，**绝不作为未见验证主张上报**。
- **权威未见主验证集**：`DanceTrack val25`（25 段 / `25,508` 帧），在 Stage C 前 **100% 不碰不看**；所有方法主张严格以 `val25` 官方 CPU TrackEval `COMBINED_SEQ` 为准。
- **GT 与因果边界**：所有推理阶段强制 `gt_read=false`；在线组（`S0, S1`）在 `dancetrack0004` 执行 **`200` 帧物理截断前缀一致校验**；近在线组（`S2, S3_RULE_CTRL, S3_CA_BI_AMODAL`）在 `dancetrack0004` 执行 **有界前瞻硬断言（输出帧 $t$ 绝不读取 $> t+45$ 帧，且 `250` 帧物理截断与全序列在 `[1..200]` 帧输出逐字节一致）**！

---

## 三、执行矩阵与阶段硬门

| Stage | 输入与范围 | 实现责任与入口 | 必须回传 | 硬门及可观测条件 | 通过 / 失败后动作 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A0 预检与资产锁** | GPU 列表、S26 缓存、`sam2.1_hiera_large.pt`、开放 `DINOv2`、`mot-det` 310 包快照 | 服务器端编写 `scripts/s35_*.py` 并执行预检 | `preflight.json`, `runtime_lock.json`, `env_immutability.json` | GPU `0/5` 排除 + 6 UUID 校验通过；`SAM 2.1 Large` SHA-256 匹配；S26 `train40/val25/test35` 检测缓存锁定；开放 `DINOv2`（或按序回退 `SAM 2.1 Hiera-L`）就绪 | 通过 → 自动进入 A1；失败 → 最多修 2 次，仍败则阻断回传 |
| **A1 单序列工程冒烟** | `dancetrack0020`（拥挤开发序列，物理 GPU 1；不碰 `val25`） | `S0`, `S1` 跑通全序列并评估 | `stage_a1_smoke.json`（含峰值显存、FPS、6 卡预计 `val25` 耗时、TrackEval 指标） | `peak_vram <= 18.0 GiB`；6 卡预计单臂 `val25 <= 1.5h`；零 NaN；`gt_read=false`；`max(S0, S1) HOTA >= 50.0`（证伪 S30 `30.3` 缺陷） | 通过 → 自动进入 B；失败 → 预算内修最多 2 次，仍败则停机回传 |
| **B 标定与 `motion_dev8` 闸门** | `train40[::8]` 标定 + `motion_train32` 训 Stage-B M3 + `motion_dev8` 5 臂 6 卡并行 | 5 臂全评估 + CPU TrackEval | `dev8_aggregate_metrics.csv`, `dev8_per_sequence_metrics.csv`, `calibration_record.json` | 最佳臂 `motion_dev8 HOTA >= 66.0` **且** 相对 `S0` 提升 `>= +1.0 HOTA`（或 `>= +1.5 AssA`） | 通过 → 自动解锁盲测 Stage C；失败 → **立即停机并跳过 `val25`**，导出归因报告 |
| **C 权威未见 `val25` 全量五臂** | `train40` 训最终 M3 + 25 段未见 `val25` 5 臂 6 卡并行 + GPU 1 测速与因果校验 | 5 臂官方 CPU TrackEval + 接触岛日志 + 案例抽样 + 测速 | `val25_aggregate_metrics.csv`, `val25_per_sequence_metrics.csv`, `contact_island_diagnostics.json`, `case_samples.json`, `efficiency_profile.json`, `causality_checks.json` | **在线门**：`S1 >= 68.0 HOTA` 且 `S1 - S0 >= +1.5 HOTA`（或 `+2.5 AssA`）；<br>**近在线突破门**：`max(S2, S3) >= 70.0 HOTA`（冲刺 `72+`）且相对 `S1 >= +1.0 HOTA`（或 `+1.5 AssA`）且相对 `S0 >= +2.5 HOTA` | 任一主门通过 → 自动进入 D；双门未过 → 跳过 D 直接进入 E 归档 |
| **D 条件盲测 `test35` 打包** | `DanceTrack test35`（35 段 / `38,551` 帧，零 GT） | 仅当 C 过门，成对生成 `S0`, `S1`, 及胜出近在线臂 ZIP | `/media/imc/data/mot-data/submissions/s35/*.zip`, `test35_packaging_verification.json` | 35/35 段完整、38,551 帧无空缺、`gt_read=false`、`dancetrack0003` 200 帧前缀一致；**严禁自动上传 CodaBench** | 完成后自动进入 E |
| **E 报告、双独立审计与停机** | 全量 S35 产物 | 导出报告包 + 独立只读审计 + 更新治理文档 | `README.md`, `EXPERIMENT_AUDIT.md`, `CLAIMS_FROM_RESULTS.md`, `post_execution_checks.json` | CSV 逐单元核对误差 `0`、全覆盖核对、SHA-256 验签 | **执行完毕立即停止**（严禁自动 `commit/push` 或启动 S36） |

### 3.1 待解析项与确定性回退顺序（禁止运行期自行发明科学变更）
1. **S26 检测缓存路径与格式**：Stage A0 从 `/media/imc/data/mot-data/runs/s26_yolox_train40_realtime_and_motip_20261209` 解析 `train40/val25/test35` 检测缓存路径并锁 SHA-256；若某切分缓存缺失则复用冻结 S26 `train40 YOLOX-X` 权重直接推理生成缓存（绝不重训检测器）。
2. **Apache 2.0 `DINOv2` 权重解析**：按序尝试 ① `dinov2_vitb14_reg`（HF `facebook/dinov2-with-registers-base` 或 `torch.hub`）→ ② `dinov2_vitb14` → ③ 若外网受阻则自动无痛回退为 **`SAM 2.1 Hiera-Large` 骨干 FPN 排他掩码池化特征**（零下载依赖，并在 `runtime_lock.json` 与报告中透明标注）。**绝不安装任何包进 `mot-det` 主环境**（所需依赖仅限隔离环境 `/media/imc/data/mot-data/envs/sam2`）。

### 3.2 硬件安全、算力预算与止损红线
- **GPU 红线**：**永久禁用物理 GPU `0` 与 `5`**；严格绑定固定 6-GPU UUID 白名单物理卡 **`{1, 2, 3, 4, 6, 7}`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`），每次 GPU 启动记录物理卡号、PCI 地址与 UUID；遇任何新 Xid、PCIe Link Down、掉卡或非有限输出立即停机保留现场。
- **预算硬顶**：总墙钟 **`<= 8.0h`**、总卡时 **`<= 36.0 GPUh`**、新增数据盘 **`<= 25.0 GiB`**、每阶段常规工程修复最多 **`2` 次**。
- **预期计算规模**：Stage A1 `2` 臂 × `1` 段；Stage B `5` 臂 × `8` 段；Stage C `5` 臂 × `25` 段（`125` 序列运行，6 卡并行预计 `2.5–4.5h`）；Stage D 条件 `3` 臂 × `35` 段。

---

## 四、回传证据、研究端核心三问与停止点

- **权威报告目录**：`reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/`（严格遵循 [report_bundle 模板](../templates/report_bundle/README.md) 与 [experiment_reporting.md](../experiment_reporting.md)）。
- **必须回传的 Git 可读证据**：
  1. 全精度 `dev8` 与 `val25` 总体与逐序列 CSV（`HOTA / DetA / AssA / IDF1 / MOTA / IDSW / High-Overlap IDSW / FP / FN / Frag`）及 `expected vs completed` 覆盖表（含任何失败/重试 attempt）；
  2. 5 臂递进消融分解表（`S0 → S1 → S2 → S3_RULE_CTRL → S3_CA_BI_AMODAL`）与同底座对照表（对比 Phase 1 `B0 / B2_PAFPN_RT / S30_SAM2 / S33_FDTA`）；
  3. 机理与案例证据：M1 记忆隔离阻止写入率与失联召回成功率、M2 接触岛触发帧占比 / 平均岛长 / 实际置换次数与**可复现成功/失败/未改写案例样本**、M3 训练曲线与遮挡帧 `DetA` 变化、GPU 1 `batch=1` 实测 FPS/显存、以及因果前缀校验结果；
  4. 独立只读审阅 `EXPERIMENT_AUDIT.md` 与 `CLAIMS_FROM_RESULTS.md`，以及源码/输入/产物 SHA-256 校验。
- **研究端仅凭 Git 必须能回答的三个问题**：
  1. 原生 `SAM 2.1` 流式架构（`S0`）与竞争记忆保洁（`S1`）是否彻底解决了 S30 崩盘，并在**严格 0 延迟在线**条件下大幅超越 `FDTA (64.92)`？
  2. 接触岛受控短窗双向仲裁（`S2`）在真实高交叠接触事件上是“净救回 IDSW”还是重蹈 S33 误换覆辙？
  3. 学习型非模态框头（`S3_CA_BI_AMODAL`）相对零参数解析替换（`S3_RULE_CTRL`）和纯可见掩码框（`S2`），是否带来可观且无误伤的 `DetA` 与 `HOTA` 净增益？
- **最后允许自动执行的步骤与停止点**：完成 **Stage E（报告导出、双独立只读审阅、更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md`）后立即停止**。严禁自动 `git commit/push`、严禁自动上传 CodaBench、严禁未经研究端审阅自行启动 S36（强检测器升级或 SportsMOT 外推）。
