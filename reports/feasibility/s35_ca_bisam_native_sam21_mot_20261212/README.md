# S35 实验报告：`CA-BiSAM` 原生 `SAM 2.1 Large` 多目标跟踪阶段性止损归因报告（Stage B 未过门）

> 状态：**`STOPPED_AT_STAGE_B_GATE`**（Stage A0/A1 通过；Stage B `motion_dev8` 最高 **`57.066 HOTA`** `< 66.0` 硬门槛；依冻结协议 **`on_fail: STOP_BEFORE_VAL25_AND_EXPORT_REPORT`** 立即停机，未触碰盲测 `val25` 与 `test35`）
> 规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 冻结协议：[s35_ca_bisam_native_sam21_mot_20261212.yaml](../../../manifests/protocols/s35_ca_bisam_native_sam21_mot_20261212.yaml) · 任务书：[S35_CA_BISAM_NATIVE_SAM21_MOT_TASK.md](../../../docs/a2a/S35_CA_BISAM_NATIVE_SAM21_MOT_TASK.md)

## 一页结论

- **Experiment ID / 运行目录**：`s35_ca_bisam_native_sam21_mot_20261212` / `/media/imc/data/mot-data/runs/s35_ca_bisam_native_sam21_mot_20261212/`（日期时区：`2026-12-12 +08:00`）。
- **核心检验问题与最强对照**：验证完全基于 100% Apache 2.0/MIT 资产（`sam2.1_hiera_large.pt` + 冻结 S26 `train40 YOLOX-X` + 本地 `dinov2_vitb14_reg`）的 5 臂递进消融（`S0 → S1 → S2 → S3_RULE_CTRL → S3_CA_BI_AMODAL`）能否在 `motion_dev8` 越过 `66.0 HOTA`（相对基准 `S0` 净增 `>= +1.0 HOTA` 或 `+1.5 AssA`）后再解锁未见 `val25`。
- **实际覆盖与算力消耗**：完成 Stage A0（资产锁与 `mot-det` 310 包不可变校验）、Stage A1（`dancetrack0020` GPU 1 冒烟通过）、Stage B（`train40[::8]` 9 组离散标定、`train40` 特征提取、`motion_train32` 拟合 12,292 参数 M3 MLP、`motion_dev8` 5 臂全量评估 + CLEAR 诊断）；**Stage C（`val25`）与 Stage D（`test35`）按硬门槛规则跳过**。总墙钟 **`2.002h`**（上限 `8.0h`）、总卡时 **`5.967 GPUh`**（上限 `36.0 GPUh`）、新增数据盘 **`0.410 GiB`**（上限 `25.0 GiB`）。
- **冻结门槛判定**：

| 冻结门槛（范围与对照） | 实测值 | 判定 | 证据位置 |
| --- | --- | --- | --- |
| Stage A1 显存 (`<= 18.0 GiB`, `dancetrack0020` GPU 1) | `4.421 GiB` (`S1`) / `4.097 GiB` (`S0`) | **PASS** | `stage_a1.json` |
| Stage A1 投影 6 卡 `val25` 耗时 (`<= 1.5h/arm`) | `0.433h` (`2.73 FPS` on 36-dancer seq) | **PASS** | `stage_a1.json` |
| Stage A1 sanity (`max(S0, S1) HOTA >= 50.0`, 零 NaN) | `S1 = 51.717` (`S0 = 48.589`), `NaN = 0` | **PASS** | `aggregate_metrics.csv` |
| **Stage B 开发闸门** (`motion_dev8 best >= 66.0` 且净胜 `S0 >= +1.0 HOTA`) | **`S3_CA_BI_AMODAL = 57.066`** (`+7.225 HOTA` / `+5.468 AssA` vs `S0`) | **FAIL (STOP)** | `aggregate_metrics.csv`, `run_manifest.json` |
| Stage C 盲测 `val25` & Stage D `test35` | 未运行（`val25` 100% 保持盲态） | **SKIPPED** | `aggregate_metrics.csv` |

---

## 核心实验结果（`motion_dev8` 8 序列 / 7,565 帧，全部共享 S26 冻结 `YOLOX-X` 检测）

> 诚实披露：`motion_dev8` 为 S26 检测器训练集 `train40` 的子集，仅用于开发闸门与机理分解；其中 `S3_CA_BI_AMODAL` 的轻量残差头仅在互斥的 `motion_train32`（32 段）上以 `seed=73` 训练，对 `motion_dev8` 零 GT 泄漏。

| Arm | 延迟属性 | HOTA | DetA | AssA | IDF1 | MOTA | IDSW (HighOvl / AfterGap) | FP | FN | Mean FPS | Peak VRAM (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `S0_SAM2_NATIVE_BASE` | 严格在线 (0f) | 49.841 | 69.802 | 35.866 | 49.673 | 77.658 | 627 (330 / 559) | 5,291 | 12,201 | 8.23 | 4.09 |
| `S1_CA_MEM_ONLINE` *(M1)* | 严格在线 (0f) | 52.222 | 70.418 | 39.027 | 52.626 | 77.781 | 909 (561 / 672) | 6,366 | 10,744 | 7.94 | 4.41 |
| `S2_CA_BI_ISLAND` *(M1+M2)* | 近在线 (<=45f) | 52.222 | 70.418 | 39.027 | 52.626 | 77.781 | 909 (561 / 672) | 6,366 | 10,744 | 6.04 | 8.27 |
| `S3_RULE_CTRL` *(M1+M2+Rule)* | 近在线 (<=45f) | 52.908 | 72.040 | 39.112 | 53.136 | 80.853 | 1,008 (630 / 669) | 5,071 | 9,449 | 6.05 | 8.27 |
| **`S3_CA_BI_AMODAL`** *(M1+M2+M3)* | 近在线 (<=45f) | **57.066** | **79.084** | **41.334** | **54.233** | **86.293** | 1,236 (822 / 647) | **2,751** | **7,129** | 5.90 | 8.28 |

*(Phase 1 历史 `motion_dev8` 标定锚点对照：`T2_TH040 = 57.572 HOTA`。)*

---

## 研究端核心三问与严格失败归因

1. **Q1（`S0` 修复与 `S1` 竞争记忆保洁）**：
   - **已证实收益**：原生流式引擎与幻影抑制彻底消除了 S30（`30.35 HOTA / 83,115 IDSW`）崩盘，且常数 `O(N_t)` 裁剪将峰值显存压至 **`4.09–4.41 GiB`**。`S1` 共隔离 **`6,875 / 75,934`（9.05%）** 个遮挡竞争写入并完成 `340` 次 `LOST` 干净锚点召回，带来 **`+2.381 HOTA`、`+3.161 AssA`、`+2.953 IDF1`**，在 `dancetrack0024 (+8.35 HOTA)` 与 `0053 (+9.49 HOTA)` 收益显著。
   - **瓶颈所在**：`S1` 的 **`AssA = 39.027`** 仍远低于打破 66 HOTA 所需的 `>= 55 AssA`：CLEAR 归因显示 **`672 / 909`（73.9%）** 的 IDSW 发生于 `after_unmatched_gap > 0` 后的新生号分裂（如 `dancetrack0033` 因紧密均匀黑衣余弦过紧 `tau_reid=0.78` 与积极暂停 `theta_nu=0.72`，从 `54.67` 跌至 `44.57`；`dancetrack0044` 仍产生 `366` 次 IDSW 与 `180` 次 birth）。

2. **Q2（`S2` 接触岛双向仲裁为何未生效——`0 / 761` 置换）**：
   - 跨 8 段共打开 `875` 个接触岛、完整执行逆向 `SAM 2.1 + DINOv2` 评估 `761` 个有效岛，**实际提交置换数为 `0`（`opt_sum > id_sum` 为 `0 / 747`）**，导致 `S2` 与 `S1` 输出完全一致（`52.222 HOTA`），同时因逆向缓存使近在线 VRAM 升至 `8.27 GiB`、FPS 降至 `6.04`。
   - **直接代码根因**（见 `diagnostics.json` 与 `cases.jsonl`）：
     1. 亲和矩阵硬编码了无条件对角加权 $F_{ii} = 1.0$（$\alpha_f = 0.25$ 恒偏向不置换，即便轨迹已在岛内被完全劫持）；
     2. 接触岛集合限定“在 $t_{\text{pre}}$ 与 $t_{\text{post}}$ 均保持同一存活 ID”，天然绕过了占比 **`73.9%`** 的“入岛老轨 `LOST` + 岛内/出岛新生号重连”型切换，因此未能修正任何真切换。

3. **Q3（`M3` 学习型非模态框头 vs 零参数解析对照 vs 纯可见框）**：
   - **已证实核心突破**：仅 **`12,292` 参数** 的 `AmodalRefinerMLP`（零初始化残差头，仅在互斥 `motion_train32` 拟合，`occ_giou_loss` 自 `0.2205` 降至 `0.1338`）将 `motion_dev8` 的 **`DetA` 从 `70.418`（模态框 `S2`）一举推高至 `79.084`（`+8.666 DetA`、`+8.512 MOTA`、`FP 6,366 → 2,751`、`FN 10,744 → 7,129`）**，并大幅超越零参数 `S3_RULE_CTRL`（`DetA 72.040 / HOTA 52.908`，净胜 **`+7.044 DetA / +4.158 HOTA`**），将 `HOTA` 拉升至 `57.066`（在 8 段中 7 段胜出 `S0`）。

---

## 产物完整性核查与下一步唯一裁决请求

- 全量指标校验（`aggregate_metrics.csv` 与 `per_sequence_metrics.csv` 对比 `metrics_summary.json` 最大误差 **`0.0`**）、覆盖完整性（`dev8` 8 序列 × 5 臂 = 40 行完备、`val25` 明确标记 `SKIPPED`）、及 SHA-256 验签已记录于 `checks.json` 与 `artifacts.json`；独立只读审计见 `EXPERIMENT_AUDIT.md` 与 `CLAIMS_FROM_RESULTS.md`。
- **待研究端唯一优先裁决（S35.1 最小定向修复，而非推倒重来）**：
  既然 `M3` 已解决 `DetA (79.08 / MOTA 86.29)` 天花板，唯一剩余瓶颈在 **`AssA (39–41)`**：建议研究端审阅本报告后决定是否批复 **S35-rev2 最小修正协议**：(a) 移除 `M2` 无条件 $F_{ii}=1.0$ 对角偏置并将接触岛扩展至“岛内 `LOST` 老轨 ↔ 岛末新轨/重激活轨”（直接覆盖 `73.9%` after-gap IDSW），以及 (b) 修复 `S1` 紧密人群 `tau_reid` 与 Kalman+DINOv2 分段合并策略以解锁 `dev8 >= 66.0` 与盲测 `val25`。
