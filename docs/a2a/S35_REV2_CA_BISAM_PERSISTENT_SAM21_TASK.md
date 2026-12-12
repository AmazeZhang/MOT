# S35-rev2 夜间长时实验任务书：`CA-BiSAM v2`（`Round 2 / 2` 终局修复轮）——遮挡期持久 `SAM 2.1` 传播 + 广义接触岛双向换号/缝合 + 在线/近在线对称 `2×2` 消融与 `val25/test35` 全自动闭环

> 状态：**`DESIGN_READY_NOT_RUN`**（研究端已完成 S35 v1 逐行源码根因取证与 S35-rev2 协议冻结，尚未在服务器执行）
> 轮次纪律：**`ROUND_2_OF_2_FINAL_SAM21_YOLOX_ROUTE`**（严格遵守反兔子洞 1–2 轮上限：本轮为 `SAM 2.1 + YOLOX-X` 支线的最终验证轮；若 Stage B 仍未过 `66.0` 或 Stage C 未过 `val25` 门，则干净止损、不再开启第 3 轮微调）
> 规则：[研究端任务规范](../experiment_task_contract.md) · [服务器报告规范](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
> 冻结协议：[s35_rev2_ca_bisam_persistent_sam21_20261212.yaml](../../manifests/protocols/s35_rev2_ca_bisam_persistent_sam21_20261212.yaml)（`version: 2`）

---

## 一、S35 v1 源码级根因复盘与本轮四大外科手术级修复

S35 v1（`2.002h / 5.967 GPUh`，`EXPERIMENT_AUDIT = PASS`，[S35 v1 权威报告](../../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/README.md)）虽在 Stage B 按规止损（`57.066 < 66.0`），却给出了两个极具含金量的实证发现：
1. **已证实核武器：`M3 AmodalRefinerMLP`（仅 `12,292` 参数）一举暴涨 `+8.666 DetA / +8.512 MOTA / +4.844 HOTA`**（完胜零参数解析替换 `S3_RULE_CTRL` `+7.045 DetA / +4.158 HOTA`，`8/8` 段全胜，且在少全遮挡序列 `dancetrack0024` 上直接打到 **`89.16 HOTA / 93.86 DetA / 84.69 AssA / 97.70 MOTA`**），充分证明 `SAM 2.1 + M3` 底座具备 `75–85+` 天花板！
2. **源码逐行取证定位到 4 个精确的工程/算法根因**（见 `scripts/s35_engine.py`），直接导致 `AssA` 被锁死在 `35.9–41.3` 且 `M2` 发生 `0/761` 置换：

| 根因编号 | S35 v1 `scripts/s35_engine.py` 精确位置与故障机理 | S35-rev2 精确修复方案（服务器端写入新脚本 `scripts/s35r2_*.py`，**严禁覆写 `s35_*.py`**） |
| :--- | :--- | :--- |
| **修复 1（头号杀手：`73.9% after-gap IDSW`）** | `L1308`（`unmatched_det_frames > 2` 即打入 `LOST`）+ `L969`（`live_tids` 彻底跳过所有 `LOST` 轨）→ 舞者只要被遮挡 **3 帧** 导致 `YOLOX-X` 漏检，`SAM 2.1` 就**永久停止传播该轨迹**！直接废掉了 `SAM 2.1` 自动穿遮挡重检测的核心超能力（`S0` 甚至对 `LOST` 轨零召回路径，`0044` 暴跌至 `29.12`）。 | **严格分离“输出发射（Emission）”与“掩码传播（Propagation）”**：所有未 `TERMINATED` 轨迹（`RELIABLE`、`CONTESTED_OCCLUDED` **以及 `lost_frames <= T_lost`（`25–30` 帧）的 `LOST` 轨**）每帧都留在 `_batched_propagate_tracks` 中继续前传！遮挡/漏检期仅**抑制框输出（防 FP）并冻结记忆写入（防劫持）**，一旦舞者重新露头，`SAM 2.1` 凭借冻结的干净记忆自动原号召回！ |
| **修复 2（记忆槽时空错位 + `t_pos` 缩放）** | ① `S1` `L623` 按历史质量挑出几百帧前的远古槽，再在 `L525/530` 伪装成 `t-2..t-6` 喂给依赖 2D 空间位置编码的 `SAM 2.1` 记忆注意力，导致空间注意错乱；② `L518` 将 `cond_anchor` 的 `cur_t - anchor_t` 除以 `15` 无界喂入 `get_1d_sine_pe`；③ `cal5` 选出过严的 `tau_det=0.65` 与 `tau_reid=0.78`，误杀遮挡框和同装束舞者（`dt0033 -10.10`）。 | ① Stage A0 新增单元测试，校验 `_batched_propagate_tracks` 与官方 `sam.track_step` 在 `t=1..100` 逐像素/logit 等价（按已安装 `SAM2Base` 源码修正 `cond_anchor` 的 `t_pos` 缩放）；<br>② `S1` 保留**最近 `6` 帧干净 `RELIABLE` 帧**（保持 2D 空间连续性）+ `1` 槽超干净条件锚 + `SAM2MOT` 式 `CoI` 双掩码重叠隔离（`mIoU > 0.75` 时冻结低 logit 轨记忆与发射，但不终止其传播）；<br>③ 标定网格下调至 `tau_det in {0.40, 0.50, 0.60}`、`tau_reid in {0.55, 0.62, 0.70}`，且标定集改为 **`cal6_motion_train32_step6`**（`0001/0023/0049/0066/0080/0098`，与 `motion_dev8`、`val25`、`test35` **100% 互斥**！）。 |
| **修复 3（`M2` `0/761` 置换死锁）** | ① `L770` 硬编码无条件对角偏置 `f_ij = 1.0`（`alpha_f=0.25`）+ `all_gain` 叠加导致逆向掩码与 `DINOv2` 几乎不可能翻盘；② `L660-662` 只允许 `t_pre` 与 `t_post` 同号存活的轨入岛，天然绕过了占比 **`73.9%`** 的“老轨入岛 `LOST` → 新生号出岛”断裂切换。 | **广义接触岛双向换号 + 断轨缝合（Swap + Stitch）**：<br>① 取消无条件 `F_ii=1.0`，改用岛内最小排他可见率自适应前向置信 $w_{\text{fwd}}(i) = \text{clip}(\min_{t\in(t_{\text{pre}}, t_{\text{post}})} \nu_i(t),\ 0.05,\ 0.60)$（重遮挡时自动降至 `0.05`，释放双向仲裁权）；<br>② 岛端点升级为**矩形二分匹配**：$\mathcal{T}_{\text{pre}}$ 含全部干净入岛老轨（含岛内 `LOST/TERMINATED` 轨），$\mathcal{T}_{\text{post}}$ 含岛末邻域内全部干净出岛轨（含岛内/岛末新生号与重激活轨）；对所有 $\mathcal{T}_{\text{post}}$ 轨执行局部逆向 `SAM 2.1` 传播至 $t_{\text{pre}}$，融合逆向掩码 IoU + 排他掩码 `DINOv2` + 运动学，**同步解决“存活轨互换 (`A↔B`)”与“断轨缝合 (`Old A ← Newborn C`)”**，并同步更新 `(t_pre, t_post]` 轨迹与 $t_{\text{post}}$ 记忆锚点！ |
| **修复 4（补齐严格在线 `S1+M3` 对称消融）** | S35 v1 中 `S3` 叠在 `S2` 上，无法直观展示“严格 0 延迟在线 + M3 非模态框”的独立高度，也无法在同等 M3 下剥离 M2 净增量。 | 升级为 **6 臂对称消融矩阵**：新增严格 0 延迟在线 **`S1_M3_ONLINE`**（与 `S3_CA_BI_AMODAL` 共享同一份 M3 权重），构成完美的 **`{在线 S1 vs 近在线 S2} × {模态框 vs 学习非模态框 M3}`** 因果分解！ |

---

## 二、六臂受控实验矩阵（全部共享冻结 S26/S27 `train40 YOLOX-X` 检测与 Apache 2.0 `SAM 2.1 Large + DINOv2`）

| 条件 ID | 延迟属性 | 组成模块 | 核心对照职责 |
| :--- | :--- | :--- | :--- |
| **`S0_SAM2_NATIVE_BASE`** | 严格在线 (`0` 帧) | 持久原生 `SAM 2.1` + 标准 TMS + FIFO | 干净原生 `SAM 2.1` 基线（已修复 3 帧停传 Bug） |
| **`S1_CA_MEM_ONLINE`** | 严格在线 (`0` 帧) | `+ M1`（近程干净时序记忆 + CoI 隔离 + 锚点召回） | 剥离 M1 竞争记忆保洁的纯在线净增益 |
| **`S1_M3_ONLINE`** *(新增)* | **严格在线 (`0` 帧)** | `+ M1 + M3`（`AmodalRefinerMLP`） | **严格 0 延迟在线 SOTA 主力** + `S3` 的直接在线对照 |
| **`S2_CA_BI_ISLAND`** | 受控近在线 (`<= 45` 帧) | `+ M1 + M2`（广义接触岛双向换号 + 断轨缝合） | 剥离修复后 M2 相对 `S1` 的纯关联净增益 |
| **`S3_RULE_CTRL`** | 受控近在线 (`<= 45` 帧) | `+ M1 + M2 + 零参数解析替换` | 检验零参数解析框替换上限 |
| **`S3_CA_BI_AMODAL`** | **受控近在线 (`<= 45` 帧)** | **完整 `CA-BiSAM v2`（`M1 + M2 + M3`）** | **近在线冲顶主力**（与 `S1_M3_ONLINE` 共享 M3，净差直出 M2 价值） |

---

## 三、夜间全自动有界执行流水线（`Stage A0 → E`）与硬门

- **硬件与不可变红线**：
  - **永久禁用物理 GPU `0` 与 `5`**，严格仅用固定 UUID 白名单物理 GPU **`{1, 2, 3, 4, 6, 7}`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；
  - 严禁修改 `mot-det`（310 包）主环境；严禁覆写 `S21–S34` 及 **`S35 v1`**（`runs/s35_ca_bisam_...`、`reports/feasibility/s35_ca_bisam_...`、`scripts/s35_*.py`）；严禁下载/使用 `SAM 3` 或 `DINOv3` 等 Meta Gated 权重；
  - 夜间总预算硬顶：**墙钟 `<= 10.0h`**、**总卡时 `<= 48.0 GPUh`**、**新增数据盘 `<= 25.0 GiB`**、单阶段工程修复上限 **`2` 次**。

| Stage | 范围与动作 | 可观测硬门 | 通过 / 失败动作 |
| :--- | :--- | :--- | :--- |
| **A0 预检 + 数值等价单测** | GPU 0/5 排除 + 资产/S35 v1 完整性校验 + `_batched_propagate_tracks` vs `sam.track_step` (`t=1..100`) 精度校验 | GPU/环境合规、单测通过、零 NaN | 通过 → 自动进入 A1 |
| **A1 单序列冒烟 (`dt0020`)** | 物理 GPU 1 跑 `S0, S1, S2` 于 `dancetrack0020`（`val25` 保持盲态） | `VRAM <= 18.0 GiB`；6 卡投影 `val25 <= 1.5h/arm`；`max(S0, S1) >= 56.0 HOTA`（较 v1 `48.6/51.7` 显著跃升）；**`S2` `islands_swapped + islands_stitched > 0`** | 通过 → 自动进入 B；失败 → 最多修 2 次，仍败则停机报告 |
| **B 零重叠标定 + `motion_dev8` 6 臂闸门** | 在 `cal6_motion_train32_step6` 标定（与 `dev8/val25` 0 重叠）；在 `motion_train32` 训 Stage-B M3；6 卡并行跑 `motion_dev8` 6 臂 | 最佳臂 **`motion_dev8 HOTA >= 66.0`** 且相对 `S0` 净胜 `>= +1.5 HOTA`（或 `+2.0 AssA`） | **通过 → 夜间自动继续进入 Stage C (`val25`)**；失败 → **按终局止损规则跳过 `val25` 并直接出 Stage E 报告停机** |
| **C 权威未见 `val25` 6 臂全量闭环** | 在完整 `train40`（对 `val25` 零泄漏）重训最终 M3；6 卡并行跑 25 段未见 `val25` 6 臂 + 官方 CPU TrackEval + CLEAR + 接触岛日志与案例 + GPU 1 `dt0004` FPS/VRAM + `200/250` 帧物理截断因果前缀校验 | **在线门**：`max(S1, S1_M3_ONLINE) >= 68.0` 且超 `S0 >= +1.5 HOTA`（或 `+2.5 AssA`）；<br>**近在线突破门**：`max(S2, S3_CA_BI_AMODAL) >= 70.0`（冲刺 `73+`）且超 `S0 >= +2.5` 且超同形态在线臂 `>= +0.5 HOTA`（或 `+1.0 AssA`） | **任一门通过 → 夜间自动继续进入 Stage D (`test35` 打包)**；双门未过 → 跳过 D 进入 E |
| **D 条件盲测 `test35` ZIP 打包** | 仅 C 过门触发；6 卡生成 `S0_SAM2_NATIVE_BASE`、`S1_M3_ONLINE` 及胜出近在线臂（`S3_CA_BI_AMODAL` 或 `S2`）的 35 段 / `38,551` 帧 ZIP 至 `/media/imc/data/mot-data/submissions/s35_rev2/` | 35/35 完整、`38,551` 帧、`gt_read=false`、`dt0003` 200 帧前缀一致；**严禁自动上传 CodaBench** | 完成后自动进入 E |
| **E 报告导出、双只读审计与停机** | 导出完整报告包 `reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/` + 双独立只读审阅 `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md` + 更新治理文档 | 全精度 CSV 误差 `0.0`、覆盖完整、SHA-256 验签通过 | **执行完毕立即停止**（严禁自动 `commit/push` 或启动 S36） |

---

## 四、研究端仅凭 Git 必须能回答的四个核心问题与停止点

1. **修复 1+2 因果验证**：解除 3 帧停传与远古槽错位后，`S0` 与 `S1` 在 `motion_dev8` 和未见 `val25` 上的 `AssA` 与 `after-gap IDSW` 是否出现决定性跃迁？
2. **修复 3 广义接触岛净效**：去除 `F_ii=1.0` 并纳入 `LOST → Newborn` 缝合后，`S2` 与 `S3_CA_BI_AMODAL` 的实际 `swapped / stitched` 次数、净救回比例以及相对 `S1` / `S1_M3_ONLINE` 的净增量是否显著为正？
3. **在线 vs 近在线双极高度**：严格 0 延迟 `S1_M3_ONLINE` 与受控短窗 `S3_CA_BI_AMODAL` 在未见 `DanceTrack val25` 上分别达到什么 `HOTA / DetA / AssA / FPS / VRAM`，相对 CVPR 2026 `FDTA (64.92)` 与 Phase 1 `B2_PAFPN_RT (59.61)` 领先多少？
4. **S36 放大决策依据**：若本轮过门并完成 `test35` 打包，下一轮 S36 是优先升级 Apache 2.0 强检测器（如 `RF-DETR / Co-DINO` 冲 `test35 80–84+`）还是先做 **SportsMOT `val45`** 跨库 + 3 种子确认？

**停止点**：完成 Stage E 并更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 后立即停机，**严禁自动 `git commit/push`、严禁自动上传 CodaBench、严禁自行开启 S36**。
