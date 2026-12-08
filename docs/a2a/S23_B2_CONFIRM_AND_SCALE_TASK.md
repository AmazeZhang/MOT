# S23（`B2` 确认、机制消融、尺度/时窗扩展与完整 `DanceTrack val25` 零调参外推）：过夜多卡异步任务书

> 当前状态为 **`COMPLETED`**。[权威报告](../../reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md)
> 冻结协议：[s23_b2_confirm_and_scale_20261208.yaml](../../manifests/protocols/s23_b2_confirm_and_scale_20261208.yaml)。
> 前置依据：[S22b 权威报告](../../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) · [S22b 结论范围](../../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/CLAIMS_FROM_RESULTS.md) · [S22 报告](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/README.md) · [S21 报告](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 科研目标、允许主张边界与与 S22b 的衔接

- **Task ID / 版本 / 日期：** `S23`（`s23_b2_confirm_and_scale_20261208`） / v1 / 2026-12-07（过夜多卡窗口执行）。
- **为什么在 S22b 后立即冻结并立项 S23：**
  - S22b 证实 `X_OUR_FULL` 噪声偏移触发率过高（`58.7%` 框触发，反降 `2.047` HOTA）应予放弃，而 **`B2_VDA_MASK_ONLY`（邻域条件可见性掩码 + 质量加权时序/锚点记忆 + 无位置偏移）** 相对等参数 `B1_WHOLEBOX_VIT` 取得 **`+3.168 HOTA / +3.885 AssA / +4.513 IDF1`、`7/8` 逐段胜出、高交叠 `IDSW` `1,000 -> 924`**，全部 6 项晋级门达标，且跨两套截然不同的视觉主干（S22 `PAFPN` `+3.080`、S22b `ImageNet-1K ViT-B/16` `+3.168`）均给出几乎一致的净胜量。
  - 按 S22b `CLAIMS_FROM_RESULTS.md` 指出的三大待补证据缺口，**S23 一次性解决四件事**：
    1. **多种子配对确认（`seeds 13, 37, 73`）：** 复用并校验 `S22b` 的 `seed 13`，补训 `seeds 37, 73` 的 `B1_WHOLEBOX_VIT` 与 `B2_VDA_MASK_ONLY`，检验稳定复现性。
    2. **`2×2` 内部组件正交消融（`seed 13`，仅 `dev8`）：** 精确拆解 `B2` 同时引入的两处机制——**空间邻域可见性掩码池化（`L_vis + L_sep`）** vs **质量加权时序/锚点更新（`combine` / `0.30 * quality^2` / `confidence * quality`）**，填齐 `B1 (0,0)` 与 `B2 (1,1)` 之间的 `(1,0)` 和 `(0,1)` 两格。
    3. **有界容量与记忆时窗扩展校验（`B1_LONG` vs `B2_LONG`，`seed 13`，`dev8` 条件门控）：** 探测 `WIDTH=128, HISTORY=4, EPOCHS=6, MAX_AGE=30` 放宽至 `WIDTH=256, HISTORY=12, MAX_GAP=24, EPOCHS=12, MAX_AGE=60` 能否显著拉近当前 `47.74` 与 `YOLOX` 检测上界的距离，并由 Stage C 确定性门槛自动决定是否送入 `val25`。
    4. **首次零调参盲测外推完整 `DanceTrack val`（`25` 段 / `25,508` 帧）：** 用冻结的 S21 `YOLOX_MOT17CH_TRAIN32_CLEAN` 洁净检测与 2012 `ImageNet-1K ViT-B/16` 抽取 `val25` 特征缓存，**严格零 `val25` 调参**，一次性跑通 `B0`、`B1a`、`B1 (13,37,73)`、`B2 (13,37,73)`（及条件过门后的 `B1_LONG / B2_LONG`）。
- **明确禁止边界（留待 S24）：** 本轮 **严禁读取或评测 `DanceTrack test35`、`SportsMOT` 或 `PersonPath22`**；严禁重写或覆盖 `runs/s21_*` 与 `runs/s22b_*` 目录；严禁任何 `dev8` 或 `val25` 上的超参搜索与标定。

---

## 2. 实验条件设计与服务器脚本实现规范

`scripts/s23_*.py` 目前尚未实现，**由服务器参考既有 `scripts/s22b_*.py`（禁止改动 `s22b_*.py` 原文件）自行实现为独立的 `scripts/s23_*.py` 入口**，并在 `runtime_lock.json` 中记录全部代码路径与 SHA-256。

### 2.1 四组新消融/扩展变体的精准定义（以 `scripts/s22_model.py` / `s22b_model.py` / `s22b_train.py` 为准）

| 条件名称 | 参数规模族 | `encode()` 空间邻域 + 掩码池化 | `L_vis` / `L_sep` | `quality` 传入时序/锚点/成对打分 | 训练超参（`seeds`） | 评测拆分 |
|---|---|---|---|---|---|---|
| `B0_OCSORT_USEBYTE` | 无训练 | N/A | N/A | N/A | 冻结运动+Byte 基线 | `dev8` 复用 S22b + `val25` 新跑 |
| `B1a_VIT_STATIC_BYTE` | 无训练 | ViT 均值池化 | 无 | 无 | 冻结 S22b 标定 `(0.25, 0.35, 0.30)` | `dev8` 复用 S22b + `val25` 新跑 |
| `B1_WHOLEBOX_VIT` | `WIDTH=128` (`~423k`) | 关 (`keys=own`, 均池化) | 无 / 无 | 固定 `1.0` / 均匀 `0.30` 锚点 | `ep=6, hist=4, max_gap=12, max_age=30` (`13` 复用 + 新训 `37,73`) | `dev8` + **`val25`** |
| `B2_VDA_MASK_ONLY` | `WIDTH=128` (`~423k`) | 开 (Top-3 邻域交叉注意 + 掩码池化) | 开 / 开 | 预测 `quality` (`combine` + `0.30*q^2` + `conf*q`) | 同上 (`13` 复用 + 新训 `37,73`) | `dev8` + **`val25`** |
| `B2_MASK_POOL_UNIFORM_MEM` | `WIDTH=128` (`±5%`) | **开**（完全同 `B2`） | **开 / 开** | **关：掩码仅用于 `encode` 特征加权池化；在 `combine()`、`score_parts()`（`conf*1.0`）及 `TrackState.update(weighted=False)` 中强行置 `quality=1.0`** | 同上 (`seed 13`) | 仅 `dev8`（组件消融） |
| `B2_QMEM_ONLY_WHOLEBOX` | `WIDTH=128` (`±5%`) | **关**（同 `B1` 无邻域交叉注意、特征输出走全框均池化 `spatial.mean(1)`） | **`L_vis` 开（仅监督 `self.visibility` 输出 `quality` 标量） / `L_sep` 关** | **开**（`combine` + `0.30*q^2` + `conf*q`） | 同上 (`seed 13`) | 仅 `dev8`（组件消融） |
| `B1_LONG` | `WIDTH=256`（与 `B2_LONG` `±5%` 等参） | 关 | 无 / 无 | 固定 `1.0` | **`ep=12, WIDTH=256, hist=12, max_gap=24, batch=4, lr=3e-4, cos min=0.10, max_age=60`** (`seed 13`) | `dev8` + **条件进 `val25`** |
| `B2_LONG` | `WIDTH=256`（同上） | 开 | 开 / 开 | 开 | 同 `B1_LONG` (`seed 13`) | `dev8` + **条件进 `val25`** |

> **关键实现约束（务必检查）：**
> 1. `B1_LONG` 与 `B2_LONG` 的 `HISTORY=12` 需要将采样窗口 **`MAX_GAP` 同步设为 `24`**（若沿用 S22b 的 `12` 会导致 `rng.choice(1..12, 12)` 失去变步长效果），并在**训练、held-out `train32` 后缀标定及推理跟踪三处统一使用 `MAX_AGE=60`**。
> 2. 与 S22b 相同：所有学习变体在 **`WIDTH=128` 族内与 `WIDTH=256` 族内分别校对可训练参数量差 `<= ±5%`**；所有新建训练组只在 **`train32` 留出尾部 `::8` 序列最后 128 帧**上按精确 `3×3×3` 网格（`GRID_WEIGHTS=(0.25,0.40,0.55) × GRID_HIGH=(0.35,0.43,0.51) × GRID_LOW=(0.30,0.36,0.42)`, `low <= high`）独立标定，**绝不触碰 `dev8` 或 `val25`**。
> 3. **复用 `S22b` `seed 13` 资产前必须执行不可变完整性核对：** 读取 `runs/s22b_scheme_x_vit_vda_v2_20261207/` 的 `B1_WHOLEBOX_VIT` / `B2_VDA_MASK_ONLY` 末轮权重与 `train32/dev8` token 缓存，核对其 `SHA256` 与 S22b 权威报告完全一致；`S22b seed 13` 在 `dev8` 沿用已验收结果（禁止改动），在 Stage D 使用同权重与标定 `(0.25, 0.35, 0.30)` 新跑 `val25`。

---

## 3. 6 卡过夜自主推进矩阵（Stages A–E）

严格限定物理 GPU **`1,2,3,4,6,7`**（按协议锁定 UUID 顺序并设 `CUDA_DEVICE_ORDER=PCI_BUS_ID`），**永久禁用 GPU 0 与 GPU 5**。预计总耗时 `~4.0–5.5h` 墙钟 / `~18–25 GPUh`，与 10 小时过夜窗口匹配充裕。

| Stage | 执行动作与并发调度（禁用 GPU0/5） | 硬通过门槛 / 路由规则 |
|---|---|---|
| **A** | ① 验证磁盘剩余 `>= 50 GiB`、6 卡健康、`S21 YOLOX_MOT17CH_TRAIN32_CLEAN` 检测权重 SHA256 及 `S22b` `train32/dev8` 资产与 `seed 13` 权重 SHA256；② 用冻结 S21 检测器（`conf>=0.10, nms=0.70`, 零 GT）**6 卡异步**抽取 `DanceTrack val`（25 段 / 25,508 帧）检测缓存；③ 用同权重 `ViT_B_16_Weights.IMAGENET1K_V1`（SHA256 `c867db91...`）**6 卡异步**抽取 `val25` `7×7×768` float16 token；④ 实现 `scripts/s23_*.py`、完成新变体 `100-step` finite smoke、`±5%` 参数对账及 `dancetrack0001` (`dev8`) + `sorted(val25)[0]` 的 `1..200` 前缀一致校验，锁定 `runtime_lock.json` | 0 GPU 错误、0 重叠、参数差 `<=5%`、前缀一致 → **自动进 B** |
| **B** | **Wave B1（6 卡全满单卡并发，`~0.6–0.8h`）：** GPU1=`B1(37)`, GPU2=`B2(37)`, GPU3=`B1(73)`, GPU4=`B2(73)`, GPU6=`B2_MASK_POOL_UNIFORM_MEM(13)`, GPU7=`B2_QMEM_ONLY_WHOLEBOX(13)`；<br>**Wave B2（2 卡并发 `LONG` + 空闲卡并行标定 Wave B1，`~1.4–1.8h`）：** GPU1=`B1_LONG(13)`, GPU2=`B2_LONG(13)`（`12ep, WIDTH=256, HIST=12, MAX_AGE=60`），同时 GPUs `3,4,6,7` 完成 Wave B1 的 CPU 零差重载核对与 `train32` 后缀标定；Wave B2 结束后立即完成其重载核对与 `train32` 后缀标定 | 8 组全步数有限、0 GPU 错、CPU 重载 `diff=0`、全在 `train32` 标定完成 → **自动进 C** |
| **C** | **6 卡并发完成 `dev8` 闭环验证、消融拆解与 `LONG` 门控裁决：** 跑通 `B1(37,73)`、`B2(37,73)`、2 组消融、`B1_LONG(13)`、`B2_LONG(13)` 的 `dev8` 闭环并跑官方 `TrackEval` + `CLEAR`。自动计算：<br>1. `13/37/73` 三种子汇总（均值/标准差、3/3 是否全部过门）；<br>2. `2×2` 组件分解矩阵（`Spatial Mask` vs `Quality Memory`）；<br>3. **`LONG` 晋级 `val25` 条件门（同时满足才把 `B1_LONG / B2_LONG` 送入 Stage D）：** `B2_LONG - B1_LONG >= +1.5 HOTA` 且 `>= +2.0 AssA`、**且** `B2_LONG >= 48.741 HOTA`（较 S22b `47.741` 净涨 `>= +1.0`）、且 `DetA` 降幅 `<= 0.5` | `8/8` `dev8` 完整、全精度导出与校验通过、确定性记录 `LONG_PROMOTED_TO_VAL25` 或 `LONG_NOT_PROMOTED` → **自动进 D** |
| **D** | **6 卡并发零调参盲测完整 `DanceTrack val`（25 段 / 25,508 帧）：** 在 `val25` 洁净缓存上严格在线零 GT 评测核心 8 臂：`B0_OCSORT_USEBYTE`、`B1a_VIT_STATIC_BYTE`、`B1_WHOLEBOX_VIT (13, 37, 73)`、`B2_VDA_MASK_ONLY (13, 37, 73)`；仅当 Stage C 门通过时加跑 `B1_LONG(13)` 与 `B2_LONG(13)`。对首段 `val25` 序列做 `1..200` 物理截断字节级因果核验，计算完整 25 段 `TrackEval`、`CLEAR` 错因剖析及多种子统计 | `25/25` 段 `25,508` 帧 100% 完整、0 调参、前缀全部通过 → **自动进 E** |
| **E** | 生成完整可提交小体积报告包至 `reports/feasibility/s23_b2_confirm_and_scale_20261208/`，更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` | 全部一致性核验 PASS | **停在 E；严禁触碰 `test35`/外部数据集；不自动 commit/push** |

---

## 4. Stage E 强制交付清单与资源安全红线

- **必须回传的 Git 可读报告包（`reports/feasibility/s23_b2_confirm_and_scale_20261208/`）：**
  1. `README.md`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`；
  2. `aggregate_metrics.csv`（同时含 `dev8` 与 `val25` 全部条件/种子的全精度指标）、`per_sequence_metrics.csv`（涵盖所有条件在 `dev8` 8 段 + `val25` 25 段的全部逐段全精度结果，注意 `B0/B1a/B1/B2` 均需列出）；
  3. `seed_summary.csv`（`13/37/73` 的均值、标准差、最小/最大配对差值）、`ablation_decomposition.csv`（`dev8` `2×2` 组件拆解全精度表）、`calibration.csv`、`clear_breakdown.csv`、`learning_curves.json`、`checks.json`、`diagnostics.json`、`audit_summary.json`。
- **资源红线与故障响应：**
  - 目标 `<= 8.5h` 墙钟 / `<= 50.0 GPUh`；**硬上限 `11.0h` 墙钟 / `65.0 GPUh`**（确保在 10 小时夜跑预算内干净闭环或安全收敛停机）。
  - 新增数据盘占用 `<= 35.0 GiB`，且始终保持剩余空闲 `>= 50.0 GiB`。
  - 兼容性修复上限 `2` 次；遇任何新 `Xid`、PCIe 掉线、GPU 失踪或训练 `NaN/Inf` 立即停机并完整保留现场至 `failed_attempts/`。
