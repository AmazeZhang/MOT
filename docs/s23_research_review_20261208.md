# S23 离线归档复核与 `val25` 高交叠 `IDSW` 成因定位（2026-12-08）

> **性质：** 纯本地只读归档复算（`0` GPU 作业、未触碰 `test35` 或外部数据集、未修改 [S23 报告包](../reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) 原始产物）。
> **复核来源：** [aggregate_metrics.csv](../reports/feasibility/s23_b2_confirm_and_scale_20261208/aggregate_metrics.csv)、[per_sequence_metrics.csv](../reports/feasibility/s23_b2_confirm_and_scale_20261208/per_sequence_metrics.csv)、[clear_breakdown.csv](../reports/feasibility/s23_b2_confirm_and_scale_20261208/clear_breakdown.csv)、[seed_summary.csv](../reports/feasibility/s23_b2_confirm_and_scale_20261208/seed_summary.csv)、[ablation_decomposition.csv](../reports/feasibility/s23_b2_confirm_and_scale_20261208/ablation_decomposition.csv)、[calibration.csv](../reports/feasibility/s23_b2_confirm_and_scale_20261208/calibration.csv)、[cases.jsonl](../reports/feasibility/s23_b2_confirm_and_scale_20261208/cases.jsonl)、[export_s23.py](../scripts/export_s23.py)、[run_s16_b1.py](../scripts/run_s16_b1.py)、[s23_track.py](../scripts/s23_track.py)、[s22b_track.py](../scripts/s22b_track.py)。

---

## 1. 核心发现：对原生 `B0` 高交叠 `IDSW +187` 源自检测输出覆盖率差异，而非 `B2` 掩码机制失效

在 `clear_breakdown.csv` 中，精确口径定义来自 `export_s23.py#L97-L102`：
- `after_gap`：`gap_unmatched_frames > 0`；
- `continuous = idsw - after_gap`：`gap_unmatched_frames == 0`（连续匹配帧切换）；
- `high_overlap`：`max_neighbor_gt_iou >= 0.30`；`non_high_overlap = idsw - high_overlap`；
- `newborn_after_gap`：`after_gap and tracker_first_seen_this_frame`；`both = newborn_after_gap and high_overlap`。

在相同洁净 `S21 YOLOX_MOT17CH_TRAIN32_CLEAN` 检测输入下，把 `B0` 与使用同一套 `s22/s23` 在线输出管线的三组（`B1a`、`B1`、`B2`）并列可见：

| 拆分 | 条件 | HOTA | AssA | FP | FN | IDSW | 连续帧 `cont` | 缺口后 `after_gap` | 高交叠 `HO` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev8` | `B0_OCSORT_USEBYTE` | 43.168 | 25.915 | 3,380 | 8,882 | 1,127 | 244 | 883 | 805 |
| `dev8` | `B1a_VIT_STATIC_BYTE` | 42.426 | 24.795 | 4,361 | 6,658 | 1,347 | 636 | 711 | 973 |
| `dev8` | `B1_WHOLEBOX_VIT` (均值) | 44.189 | 26.819 | 4,666.3 | 6,597.7 | 1,388.0 | 675.3 | 712.7 | 1,015.3 |
| `dev8` | **`B2_VDA_MASK_ONLY` (均值)** | **46.721** | **29.875** | 4,711.7 | 6,578.3 | 1,332.7 | **597.0** | 732.3 | **945.7** |
| `val25` | `B0_OCSORT_USEBYTE` | 53.541 | 37.064 | 7,640 | **16,259** | 2,177 | **593** | **1,584** | 1,454 |
| `val25` | `B1a_VIT_STATIC_BYTE` | 52.699 | 36.185 | 10,975 | 12,024 | 2,717 | 1,543 | 1,174 | 1,791 |
| `val25` | `B1_WHOLEBOX_VIT` (均值) | 55.509 | 39.675 | 11,532.3 | 11,783.7 | 2,662.7 | 1,468.0 | 1,194.7 | 1,739.7 |
| `val25` | **`B2_VDA_MASK_ONLY` (均值)** | **57.810** | **42.811** | 11,689.0 | **11,651.0** | **2,518.7** | **1,364.7** | **1,154.0** | **1,641.0** |

**两项直接事实结论：**
1. **覆盖率与续命结构差（`B0` vs `B1a/B1/B2`）：** 即便零训练参数的静态余弦组 `B1a_VIT_STATIC_BYTE`，在 `val25` 上也已相对 `B0` 少 **`4,235`** 次漏检 `FN`、多 **`3,335`** 次误检 `FP`，`cont` 连续切换从 `593` 跳至 `1,543 (+950)`、`HO` 从 `1,454` 跳至 `1,791 (+337)`，同时 `after_gap` 降至 `1,174 (-410)`。原因对照源码可定位为：`B0`（`OCSort`, `iou_threshold=0.30`）未展开高阶段 `IoU >= 0.05 | dist <= 1.25` 宽松门及低阈值持续输出，在拥挤遮挡帧直接断轨变成 `FN`（`16,259`）；而 `s23_track.py` 家族在保留高/低置信续命匹配并降低 `FN` `-4,608` 的同时，把密集帧的连续切换暴露到了 `cont` 与 `HO` 计数上。
2. **在全部同覆盖基线（`B1a`、`B1`）内部，`B2` 的身份切换与高交叠切换均为最低：** 相对 `B1a`，`B2` 在 `val25` 总 `IDSW -198.3`、高交叠 `HO -150.0`、连续 `cont -178.3`，同时 `HOTA +5.111 / AssA +6.627`；相对等参数 `B1`，总 `IDSW -144.0`、高交叠 `HO -98.7`、连续 `cont -103.3`，`HOTA +2.301 / AssA +3.136`（`18/25` 胜出，3/3 种子全部为正）。且即便看固定 `(0.25, 0.35, 0.30)` 标定（完全消除 `w_app` 差异）的 `seed 13`，`B2` 仍在 `val25` 胜过 `B1` `+1.567 HOTA / +2.088 AssA / -177 IDSW / -101 HO`。

---

## 2. 重点序列复核（`0041`、`0063`、`0026` 及 `val25` 7 个 `B2 < B1` 序列）

1. **`dancetrack0041`（对 `B0` `dHO=+46.7, dCont=+106.7, dGap=-31.0, dFN=-644`）：**
   - `B2` 均值为 `38.43 HOTA`，大幅胜过 `B0 (32.82, +5.61)`、`B1a (35.71, +2.72)` 和 `B1 (34.49, +3.93)`；且 `B2` 对 `B1` 的 `IDSW (-27.3)` 和 `HO (-21.0)` 均为净减少。此段多出的 `HO` 纯属 `B0` 漏掉 644 帧引起的基准分母不同。
2. **`dancetrack0063`（对 `B0` `dHO=+40.7, dCont=+195.3, dGap=-51.3, dFN=-380, dFP=+1,308`）：**
   - `B0` 本身在本段仅 `DetA=50.39 / HOTA=24.22 / FP=2,694`；所有 `s23` 外观/续命追踪器均使 `FP` 暴增约一半至 `3,780..4,002`（`B1a=22.02, B1=23.64, B2=22.59`），连续切换从 `99` 飙至 `265..294`。这直接印证：`train32` 512 帧标定全部踩死最低边界 `(high_min=0.35, low_min=0.30)`（`calibration.csv` 中 8/8 新组无一例外选 `0.35 / 0.30`），在极高误检/同质人群段会持续放出低分伪轨框。
3. **`dancetrack0026`（`B0=54.87, B1a=49.77, B1=49.73, B2=50.50`, `dHO=+21.0 vs B0`）：**
   - `B2` 胜过 `B1 (+0.77 HOTA, HO -4.0)` 与 `B1a (+0.73)`，但 `s23` 宽松几何门 + 低阈值使外观组整体落后纯运动 `B0`。
4. **另外 7 段均值劣于 `B1` 的分布边界：** 除 `0063 (-1.05)` 与 `0073 (-0.91)` 外，其余 5 段主要是不同种子或标定 `w_app`（`13: 0.25` vs `37/73: 0.40`）引发的方差：`0018`（仅 `seed 37` -9.28，`13/73` 均 +0.18 达 `88.74`）、`0004`（`s13 +10.52`, `s73 -12.42`）、`0010`（`w=0.25` 仅 -0.24，升 `w=0.40` 掉 1.75–4.60）、`0097`（`B2 74.00` 略低于 `B1 76.3..80.3`，仍大幅领先 `B0 54.09` `+19.9`）。

---

## 3. 研究端结论与唯一精准下一步选择

- **机制主张收口：** `S23` 在零重新调参的条件下，已在 `dev8`（3 种子 `+2.532 HOTA / +3.056 AssA`）、`2×2` 消融（邻域 VDA 空间掩码单贡献 `+2.770 HOTA / +3.339 AssA`）及 `val25` 全量 25 段（3 种子均胜过同配置 `B1 +2.301 HOTA / +3.136 AssA / -98.7 HO_IDSW`、`B1a +5.111 HOTA`、`B0 +4.268 HOTA`）闭环验证了 **`B2_VDA_MASK_ONLY` 核心机制成立**。
- **是否需要补一项 `train32` 可验证的单点修订：**
  - **边界清晰，无需再开结构微调或重训：** `B2` 相对于同覆盖对照（`B1a`, `B1`）本身已经**同步降低了 `HO_IDSW` 与总 `IDSW`**；相对 `B0` 多出的 `187` 次高交叠切换源于 `s23_track.py` 标定边界踩死 `(0.35, 0.30)` 及允许低分/宽中心距输出（`-4,608 FN / +4,049 FP`）。
  - **推荐路线（进入 S24 收官泛化阶段，按两选一执行）：**
    1. **直接推进 S24（最推荐，论文主干效率最高）：** 冻结当前 `B2_VDA_MASK_ONLY`（`seeds 13, 37, 73`）为主方法，在 S24 中做：**① `DanceTrack test35` 官方评测**（可同时用已冻结权重跑一版**严格带全覆盖一致基准 `B0_BYTE_FULL` 与仅在 `train32` 加上 FP/切换正则惩罚重标定阈值（不重训）** 的轻量推理消融来补齐“覆盖对齐下的 IDSW 对比”）；**② 第二公开基准泛化验证（如 `SportsMOT`）**，直接完成硕士论文全部跨基准实证章节。
    2. **若严格希望先在 `val25` 闭环压低相对 `B0` 的高交叠 IDSW 门槛后再进 `test35`：** 仅需**零重训**（直接复用 S23 三对权重）：在 `train32` 标定目标中加入误检/切换惩罚（打破 `0.35/0.30` 边界锁死）或收紧低阶段输出门控（`<=1h` GPU 推理评估），但不应再改网络架构或陷入多轮 `dev8` 调参。
