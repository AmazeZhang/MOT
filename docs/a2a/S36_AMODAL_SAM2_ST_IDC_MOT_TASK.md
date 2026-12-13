# S36 服务器实验任务书：Phase 2 新主线 `Amodal-ST-SAM`——零启发式外观的持久非模态 `SAM 2.1` + 学习型群体时空身份纠错（`ST-IDC`）

> 状态：**`DESIGN_READY_NOT_RUN`**（研究端已按 `ROUND_2_OF_2` 纪律正式关闭启发式 `DINOv2` `M1/M2` 路线，并冻结全新学习型时空范式 S36 协议，尚未在服务器执行）
> 轮次纪律：**`ROUND_1_OF_2_AMODAL_SAM2_AND_LEARNED_ST_IDC_ROUTE`**
> 规则：[研究端任务规范](../experiment_task_contract.md) · [服务器报告规范](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
> 冻结协议：[s36_amodal_sam2_st_idc_mot_20261213.yaml](../../manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml)（`version: 1`）

---

## 一、身份、科学定位与前置归因继承

- **任务 ID / 版本 / 日期**：`s36_amodal_sam2_st_idc_mot_20261213` / `v1` / `2026-12-13`。
- **为何转向本全新主线（精准吸收 S35-rev2b 全部正负实证）**：
  - [S35-rev2b 权威报告](../../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/README.md)（审计 `PASS`）彻底证伪了**启发式 `DINOv2` 外观 Re-ID（`M1`）与启发式 `DINOv2` 换号（`M2`）**在同装束人群中的有效性（`IDSW` 从 `618` 暴涨 3 倍至 `1,822`，`dt0033` 掉点 `-16.58`），故按规**永久禁用启发式 `DINOv2` `M1/M2`**；
  - 与此同时，S35 全系列反复锤实了两项极硬核的开放资产：① **纯持久遮挡传播 `SAM 2.1`（`S0`）** 在 `cal6` 上不加 `M3` 即达 **`72.76 HOTA / 91.79 MOTA / 94 IDSW`**（`dt0024 = 88.05 / 1 IDSW`）；② 仅 **`12,292` 参数的 `M3 AmodalRefinerMLP`** 在 `8/8` 段全胜，暴力回收 **`+8.67 ~ +9.05 DetA / +8.51 ~ +10.05 MOTA / +4.84 ~ +5.46 HOTA`**，碾压零参数解析替换 **`+6.92 DetA / +4.35 HOTA`**；
  - 更关键的是，最干净的无启发式组合 **`S0 + M3`** 此前从未在未见 **`DanceTrack val25`** 上实测过，且同装束人群中真正能替代失效外观 Re-ID 的是**学习型群体时空运动上下文纠错（`ST-IDC`，切入 2026 `MOTIC / MOTIP2` 前沿）**！
- **唯一核心科学问题与可支持主张范围**：
  - *在 100% Apache 2.0 / MIT 开放资产（`sam2.1_hiera_large.pt` + 冻结 S26 `train40 YOLOX-X`；零 Meta 受限 `SAM 3 / DINOv3`、零启发式 `DINOv2` 阈值、零 `val25` 调参）下：① 干净持久 `SAM 2.1 + 12K M3` 能否在严格 0 延迟在线条件下将未见 `DanceTrack val25` 一举推破 **`68–74+ HOTA`**（大幅甩开 CVPR 2026 `FDTA 64.92` 与 Phase 1 `B2 59.61`）？② 在 `A2_S0_M3_ONLINE` 轨迹段流上叠加轻量学习型群体时空身份纠错器 **`ST-IDC`（`~400K` 参数，受控滑窗 `W <= 60` 帧）**，能否在不产生 `DINOv2` 误伤的前提下进一步显著抬升 `AssA / IDF1 / HOTA` 至 **`70–75+ val25`**（对应盲测 `test35 76–82+`）并严格击败零参数运动学连轨对照 `A3_KIN_LINK_CTRL`？*
- **正负决策出口**：
  - **正向过门**（`A2 >= 68.0` 且超 `A0 >= +2.0` & 胜 `A1`，和/或 `A4/A5 >= 70.0` 且超 `A2 >= +0.80 HOTA / +1.50 AssA` & 胜 `A3`）：自动打包盲测 `test35` 成对 ZIP（绝不自动上传），研究端复核后立项 **S37**（跨库验证 **SportsMOT `val45`** + 多 seed 确认 + 可选 Apache 2.0 强检测器 `RF-DETR / Co-DINO` 冲刺 `test35 80–84+`）。
  - **负向未过门**：停机输出完整 `val25` 锚点与 `ST-IDC` 归因，严禁 `val25` 调参或自动启 S37。

---

## 二、核心方法与六臂严格受控矩阵

### 2.1 零冗余共享流底座：`A0` (`S0` 持久 `SAM 2.1`) + `M3` (`AmodalRefinerMLP`)
- 复用经 S35-rev2b Stage A0 逐比特校验（`0.0` 误差 / `297` 步）的持久原生 `SAM 2.1 Large` 引擎（`tau_det=0.50, tau_new=0.30, t_lost=25`，**完全移除 `DINOv2` 与 `M1/M2` 代码路径**）。
- 每条轨迹每帧缓存极轻量遥测（`train40` 与 `val25` 各仅跑 **1 次** `SAM 2.1` 前向！）：`modal_box`, `matched_det_box`, `det_conf`, `score`, `nu_i`, `ell_i`, `miou_i`, `roll_w`, `roll_h`, `top1_nbr_box`，以及 **`SAM 2.1` 免费自带的 `256`-dim 干净帧 `obj_ptr`**（零额外视觉编码器开销！）。
- `M3 AmodalRefinerMLP`（`12,292` 参数，零初始化残差，固定 `seed=73`）：Stage B 内部标定版仅在 `motion_train32` 拟合；Stage A1/C 最终版在完整 `train40` 拟合（对 `val25/test35` **100% 零泄漏**）。

### 2.2 核心创新 ②：学习型群体时空身份纠错器 **`ST-IDC`（`~300K–600K` 参数，受控滑窗 `W <= 60` 帧）**
- **为什么彻底避免 S28 过拟合（`18.6M`）与 S35 `DINOv2` 误连**：
  1. **轻量强归纳偏置（`~400K` 参数）**：不直接吞原始像素或静态 FPN，而是以干净 `A2_S0_M3_ONLINE` 轨迹段端点为核心操作对象；
  2. **三路结构化输入**（候选对 `(T_i 尾段, T_j 首段)`，时间间隔 $\Delta t = t_j^{\text{start}} - t_i^{\text{end}} \in [-3, 60]$）：
     - **端点时序编码器**（2 层轻量 1D Transformer / GRU）：编码 $T_i$ 末 `L=16` 帧与 $T_j$ 首 `L=16` 帧的归一化轨迹 token `[cx, cy, w, h, vx, vy, nu, ell, miou, rel_t]` + 干净帧（`nu >= 0.75, miou < 0.15, ell >= 2.0`）平均 `SAM 2.1 obj_ptr`；
     - **双向运动学与几何桥接特征**：时间间隔 $\Delta t$、前向/逆向等速与阻尼外推误差（`fwd_err, bwd_err`）、预测框 IoU、对数尺度变化 $(\Delta\log w, \Delta\log h)$、干净 `obj_ptr` 余弦相似度、以及**同窗口竞争候选排名与局部拥挤度**；
     - **窗口上下文交叉注意力打分头**：在滑窗内全部竞争候选对间做上下文交互，输出校准连接概率 $P(\text{link}\mid i,j)$，经有界滑窗（`<= 60` 帧）1-to-1 匈牙利分配执行连轨（默认不做空缺帧幻觉插值，确保 `DetA` 纯净不虚胖）。
  3. **零泄漏监督训练与 `MOTIP2` 式数据增强**：
     - 严格仅在 `train40`（Stage B 内部标定用 `motion_train32 → motion_dev8`，Stage C 正式用全 `train40` 训）上将 `S0+M3` 轨迹段对齐 `train40` GT ID，除真实断轨样本外，通过 **`Spatial ID Switches` + 随机遮挡截断（$\Delta t \in [1, 60]$）** 构造海量正对与空间近邻难负对；
     - 联合优化 **Binary Focal/BCE Loss + 窗口内竞争候选 InfoNCE 对比损失**，直接学习概率校准与竞争边际排序！

### 2.3 未见 `DanceTrack val25` 六臂受控消融表（全部共享同一冻结 `YOLOX-X` 检测与 `SAM 2.1 Large`）

| 条件 ID | 延迟属性 | 核心组成 | 独立验证的科学命题 |
| :--- | :--- | :--- | :--- |
| **`A0_S0_PERSISTENT_SAM2`** | 严格在线 (`0` 帧) | 干净持久 `SAM 2.1` + TMS（零 `DINOv2`，可见掩码框） | 未见 `val25` 干净原生 `SAM 2.1` 基准线 |
| **`A1_S0_RULE_CTRL`** | 严格在线 (`0` 帧) | `A0` + 零参数 `YOLOX-X` 遮挡框解析替换 | 非模态框零参数解析对照 |
| **`A2_S0_M3_ONLINE`** | **严格在线 (`0` 帧)** | **`A0` + `train40` 拟合 `12K` 参数 `M3 AmodalRefinerMLP`** | **创新 ①（严格在线主力）**：未见 `val25` 上检验非模态框净增量（目标 `>= 68–73+`） |
| **`A3_KIN_LINK_CTRL`** | 受控近在线 (`<= 60` 帧) | `A2` + 零参数双向运动学外推连轨对照 | 有界滑窗连轨的零参数解析对照 |
| **`A4_ST_IDC_LINK`** | **受控近在线 (`<= 60` 帧)** | **`A2` + 学习型 `ST-IDC` 断轨连轨（零人为拆轨）** | **创新 ②a**：纯学习型时空上下文连轨相对 `A2` 与 `A3` 的净增量（零误拆风险） |
| **`A5_ST_IDC_SPLIT_LINK`** | **受控近在线 (`<= 60` 帧)** | **`A2` + 重遮挡碰撞节点拆轨（`mIoU>0.55 & nu<0.45` 持续 `>=2f`）+ `ST-IDC` 重连** | **创新 ②b**：检验重遮挡拆轨+学习重连能否进一步压低中段互换 IDSW |

---

## 三、分阶段有界自动执行矩阵与硬门（`Stage A0 → E`）

- **硬件与不可变红线**：**永久禁用物理 GPU `0` 与 `5`**，严格绑定固定 UUID 白名单 **`{1, 2, 3, 4, 6, 7}`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；严禁修改 `mot-det`（310 包）主环境；严禁覆写 `S21–S35`（含 `S35 v1/rev2/rev2b`）；新建独立脚本 **`scripts/s36_*.py`**；预算硬顶 **`<= 8.0h` 墙钟 / `<= 36.0 GPUh` / `<= 25.0 GiB`**、单阶段修复上限 `2` 次。

| Stage | 范围与核心操作 | 必须回传 | 硬门及动作 |
| :--- | :--- | :--- | :--- |
| **A0 预检与资产锁** | GPU `0/5` 排除 + `mot-det` 310 包 + S21–S35 完整性 + `sam2.1_hiera_large.pt` + S26/S27 缓存锁 | `preflight.json`, `runtime_lock.json` | 全过 → 自动进入 A1 |
| **A1 未见 `val25` 在线验底 (`A0/A1/A2`)** | ① 6 卡跑 `train40` `S0` 缓存遥测与 `obj_ptr`；② 训 `motion_train32` 版与 `train40` 版 M3；③ 6 卡跑未见 `val25` 25 段 `A0/A1/A2`（缓存 `val25` 遥测供 Stage C 秒级复用）+ CPU TrackEval + GPU 1 `dt0004` FPS/VRAM + `200f` 截断前缀一致校验 | `val25_stage_a1.json`, `m3_learning_curves.csv`, `causality_a1.json` | **`A2 >= 68.0 HOTA`** 且 **`A2 - A0 >= +2.0`** 且 **`A2 > A1`** 且 `VRAM <= 18 GiB`；通过 → 自动进入 B；未过 → 停机报告未见 `val25` 锚点 |
| **B `ST-IDC` 训练与零泄漏内部标定** | 基于已缓存 `train40` 轨迹段（**零碰 `val25`**）：① `motion_train32` 训内部 `ST-IDC` 并在 `motion_dev8` 标定 `A3/A4/A5` 阈值；② 锁定超参后用全 `train40` 训最终 `ST-IDC` (`seed=73`) | `calibration_lock.json`, `dev8_internal_metrics.csv`, `st_idc_learning_curves.csv` | 训练零 NaN、完整记录内部 `dev8` `A2 vs A3 vs A4 vs A5` → 自动进入 C |
| **C 权威盲测 `val25` (`A3/A4/A5`)** | 在已缓存 `val25` `A2` 流上零调参运行 `A3/A4/A5` + 官方 CPU TrackEval + CLEAR 诊断 + 可复现成功/失败/未改写案例 + `260f→200f` 有界因果截断校验 + 端到端 FPS/VRAM | `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `diagnostics.json`, `cases.jsonl`, `causality_checks.json` | **`ST-IDC` 突破门**：`max(A4, A5) >= 70.0`（冲 `73+`）且超 `A2 >= +0.80 HOTA`（或 `+1.50 AssA`）且胜 `A3`；A1 在线门或 C 门任一通过 → 自动进入 D，否则跳至 E |
| **D 条件盲测 `test35` ZIP 打包** | 仅过门触发；6 卡跑 `test35`（35 段 / `38,551` 帧，`gt_read=false`，`dt0003` 200f 校验）打包 `A0`, `A2` 及胜出 `A4/A5` 至 `/media/imc/data/mot-data/submissions/s36/` | `test35_packaging_verification.json`, `*.zip` | 35/35 完整、零 GT、**严禁自动上传 CodaBench** → 自动进入 E |
| **E 报告导出、双只读审计与停机** | 导出 `reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/` + `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md` + 更新治理文档 | 全套 `report_bundle` | 误差 `0.0`、SHA-256 验签通过 → **立即停机**（严禁自动 `commit/push` 或启动 S37） |

---

## 四、研究端仅凭 Git 必须回答的三个问题与停止点

1. **未见 `val25` 真实天花板**：彻底扔掉启发式 `DINOv2` 后，干净严格的在线 **`A2_S0_M3_ONLINE`** 在 25 段未见 `DanceTrack val25` 上到底达到多少 `HOTA / DetA / AssA / FPS`，相对 `A0`、`A1`、Phase 1 `B2 (59.61)` 与 CVPR 2026 `FDTA (64.92)` 领先多少？
2. **学习型 `ST-IDC` 是否真正攻克同装束关联瓶颈**：`A4_ST_IDC_LINK` 与 `A5_ST_IDC_SPLIT_LINK` 在未见 `val25` 上是否稳定击败严格在线 `A2` 与零参数运动学对照 `A3`，且在曾经重伤的同装束长序列上保持零反伤？
3. **S37 论文冲顶路线决定**：若本轮稳稳突破 `70–75+ val25` 并完成 `test35` 打包，下一轮 S37 优先做 **SportsMOT `val45` 跨库 + 多 seed 确认**，还是先叠加 Apache 2.0 强检测器（`RF-DETR / Co-DINO`）冲刺 `test35 80–84+`？

**停止点**：完成 Stage E 并更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 后立即停机，**严禁自动 `git commit/push`、严禁自动上传 CodaBench、严禁未经研究端审阅自行启动 S37**。
