# S35-rev2b 夜间完整闭环任务书：`CA-BiSAM v2b`（`v3` 协议修订 · 完成 `Round 2 / 2` 真正的 Stage B → C `val25` → D `test35` 终局验证）

> 状态：**`DESIGN_READY_NOT_RUN`**（经用户批准选项 A，签发最小协议修订 `v3`，尚未在服务器执行）
> 轮次纪律：**`ROUND_2_OF_2_FINAL_SAM21_YOLOX_COMPLETION_AMENDMENT`**（Stage B `motion_dev8 >= 66.0` 与 Stage C `val25 >= 68/70` 硬门槛**一字不动**；本轮为 `SAM 2.1 + YOLOX-X` 支线的最终裁决轮）
> 冻结协议：[s35_rev2b_ca_bisam_full_overnight_20261212.yaml](../../manifests/protocols/s35_rev2b_ca_bisam_full_overnight_20261212.yaml)（`version: 3`）
> 前置报告：[S35-rev2 报告](../../reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/README.md) · [S35 v1 报告](../../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/README.md)

---

## 一、为何签发本最小修订（仅改 2 点，严保科学门槛不动）

S35-rev2 仅耗 **`0.855h / 0.789 GPUh`** 即完整验证了 Stage A0 `t_pos` 逐比特等价（`0.0` 误差 / `297` 步）与三大核心修复的显著机理收益（`S0 +3.44 HOTA / +4.93 AssA`、`S1 +1.74 HOTA / IDSW -60.8% (910→357)`、`M2` 打破 `0` 干预），仅因 Stage A1 冒烟门 `>= 56.0` 误设在**无 M3 纯模态框**的 36 人极拥挤序列 `dancetrack0020`（`DetA` 物理上限 `61.1`）上而提前停机，尚未测试 Stage B（`motion_dev8`）与 Stage C（`val25`）。

本修订新建独立脚本 **`scripts/s35r2b_*.py`**（100% 保留 `S35 v1` 与 `S35-rev2` 不可变），仅执行两处精准修正：
1. **修正 1 · `M2` 闭合双射换号防删轨约束（修复 `s35r2_engine.py` `L1654/L1702` `+120 FN` Bug）**：
   - 将入岛/出岛集合严格划分为 `pre_surviving`（在 `t_post` 仍存活）与 `pre_lost`（岛内失联），以及 `post_surviving (== pre_surviving)` 与 `post_newborns`（`[t_pre, t_post]` 内新生）。**严禁存活老轨匹配岛外无关旁观轨**；
   - **`swap`** 仅允许在 `pre_surviving` 内部形成**严格闭合置换环**（`set(swap_keys) == set(swap_vals)`，且环内平均边际 `>= delta_swap`），确保绝不删除任何存活舞者；
   - **`stitch`** 仅允许 `pre_lost → post_newborns` 一对一缝合（`score >= tau_stitch`），且与 `swap` ID 严格互斥；
   - 运行期硬断言：每次提交岛改写前后，帧内有效轨迹数绝不发生意外丢失（`zero_deleted_surviving_tracks`）。
2. **修正 2 · Stage A1 冒烟门对齐非模态口径**：
   - 在 `dancetrack0020`（GPU 1）同步评估 `S0`、`S1`、**`S1_M3_ONLINE`**（复用 S35 v1 互斥 `motion_train32` 冻存 M3 权重 `/media/imc/data/mot-data/runs/s35_ca_bisam_native_sam21_mot_20261212/stage_b/m3_train32.pt`，对 `dt0020` 零泄漏）与 `S2`；
   - Stage A1 硬门调整为：`VRAM <= 18.0 GiB`、`投影 6 卡 val25 <= 1.5h/arm`、零 NaN、模态 `max(S0, S1) >= 52.0 HOTA`、**非模态 `S1_M3_ONLINE >= 58.0 HOTA`**、`S2` 非零干预且零删轨。

---

## 二、夜间全自动执行矩阵（`Stage A0 → E`，预算 `<= 9.0h / 45.0 GPUh / 25.0 GiB`）

- **六臂对称矩阵（同冻结 S26/S27 `train40 YOLOX-X` + Apache 2.0 `SAM 2.1 Large + DINOv2`，零 Meta 受限权重）**：
  `S0_SAM2_NATIVE_BASE` | `S1_CA_MEM_ONLINE` | **`S1_M3_ONLINE`** *(严格 0 延迟在线主力)* | `S2_CA_BI_ISLAND` | `S3_RULE_CTRL` | **`S3_CA_BI_AMODAL`** *(近在线 `<=45f` 主力)*。
- **硬件与不可变红线**：**永久禁用物理 GPU `0` 与 `5`**，仅用固定 UUID `{1,2,3,4,6,7}`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；零修改 `mot-det` 310 包；零覆写 `S21–S34`、`S35 v1` 及 `S35-rev2`。

| Stage | 范围与核心操作 | 硬门（科学门槛一字未降！） | 通过 / 失败动作 |
| :--- | :--- | :--- | :--- |
| **A0 预检 + 闭合双射单测** | GPU `0/5` 排除 + 资产/历史完整核验 + `t_pos` 等价与 `M2` 闭合双射单测 | 全部 `PASS` | 自动进入 A1 |
| **A1 对齐冒烟 (`dt0020`)** | GPU 1 跑 `S0, S1, S1_M3_ONLINE (v1 train32 M3), S2` | `VRAM <= 18.0 GiB`；`<= 1.5h/arm`；模态 `max(S0, S1) >= 52.0`；**`S1_M3_ONLINE >= 58.0`**；`M2` 非零干预且零删轨 | 自动进入 B；失败最多修 2 次，仍败停机 |
| **B 零重叠标定 + `motion_dev8` 6 臂** | 在 `cal6_motion_train32_step6` 标定；在 `motion_train32` 重训 rev2b Stage-B M3；6 卡跑 `motion_dev8` 6 臂 | 最佳臂 **`motion_dev8 HOTA >= 66.0`** 且相对 `S0 >= +1.5 HOTA`（或 `+2.0 AssA`） | **过门 → 自动解锁夜间 Stage C (`val25`)**；**失败 → 立即停机跳过 `val25` 并关闭本支线** |
| **C 权威未见 `val25` 6 臂闭环** | 在完整 `train40` 训最终 M3；6 卡跑 25 段未见 `val25` 6 臂 + 官方 CPU TrackEval + 案例抽样 + GPU 1 `dt0004` FPS/VRAM + `200/250f` 截断因果校验 | **在线门**：`max(S1, S1_M3_ONLINE) >= 68.0` 且超 `S0 >= +1.5`（或 `+2.5 AssA`）；<br>**近在线突破门**：`max(S2, S3_CA_BI_AMODAL) >= 70.0`（冲 `73+`）且超 `S0 >= +2.5` 且超同形态在线臂 `>= +0.5 HOTA`（或 `+1.0 AssA`） | **任一过门 → 自动进入 D (`test35` 打包)**；双门未过 → 跳至 E |
| **D 条件盲测 `test35` ZIP 打包** | 仅 C 过门触发；6 卡打包 `S0`, `S1_M3_ONLINE`, 胜出近在线臂至 `/media/imc/data/mot-data/submissions/s35_rev2b/` | 35/35 完整、`38,551` 帧、`gt_read=false`、`dt0003` 200f 前缀一致；**严禁自动上传 CodaBench** | 自动进入 E |
| **E 报告、双独立审阅与停机** | 导出 `reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/` + `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md` + 更新治理文档 | 误差 `0.0`、覆盖完整、SHA-256 验签通过 | **立即停机**（严禁自动 `commit/push` 或启动 S36） |
