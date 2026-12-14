# 03 · 论文核心插图蓝图与制图指南

一篇能稳过 `IEEE TCSVT / WACV / IEEE SPL` 或优秀硕士答辩的论文，通常需要 **6–8 张信息密度高、一眼看懂核心故事的插图**。下面把所有建议插图按**“本地 Git 数据立即可画”**与**“需服务器原图/权重补充出图”**清晰拆分：

---

## 一、本地现有 Git 仓库 CSV 即可直接绘制的定量图（5 张，0 GPU 需求）

| 图号 | 图名与图表形式 | 数据来源（仓库已齐） | 传达的核心论点 |
|---|---|---|---|
| **Fig. 1** | **整体框架图（Architecture Diagram）**：`YOLOX-X PAFPN (7×7×256)` → 邻域相对几何跨注意力 → `+129` 参数 `7×7` 空间可见性头 → 质量加权时序记忆 → 成对匹配 | [01_method_and_architecture.md](01_method_and_architecture.md) + `scripts/s26_trackers.py` | 10 秒看懂“零外挂主干、单次前向、`+129` 参数去遮挡”的极简美感 |
| **Fig. 2** | **DanceTrack `val25` 精度–速度–显存 Pareto 气泡图**：横轴 `GPU 1 FPS (1–23)`，纵轴 `HOTA (30–66)`，气泡大小=额外参数/显存 | [tables_master.csv](tables_master.csv)（含 `B0 / B1 / B2_PAFPN_RT / B2_VIT / MOTIP_V2 / SAM2_ONLINE / CVPR 2026 FDTA`） | **全论文最具视觉冲击力的一张图**：直观展示 `B2_PAFPN_RT` 稳坐右上角轻量实时 Pareto 拐点，速度为 CVPR 2026 `FDTA` 的 `1.83×` 且 `IDSW` 少 `585` 次 |
| **Fig. 3** | **三基准增益单调梯度图（双子图）**：左图为三库 `B2 − B1` 的 `ΔHOTA` 与 `ΔAssA` 柱状+3 种子误差棒（DanceTrack `+2.54` → SportsMOT `+1.40` → MOT17 `+0.39`）；右图为 `MOT17` 7 序列静态 vs 移动相机增益对比 | `three_benchmark_summary.csv` + `s32/per_sequence_metrics.csv` | 直观证明“外观越同质、运动越非线性、遮挡越密，结构可见性路由净收益越大，且线性场景无负迁移” |
| **Fig. 4** | **`2×2` 组件交互消融与 SportsMOT 分项目图**：左图展示“仅质量记忆 `-0.67` → 仅空间掩码 `+2.77` → 完整协同 `+3.17`”；右图展示篮球 `+3.28` / 足球 `+0.45` / 排球 `-0.84` | `s23/ablation_decomposition.csv` + `s30v2/README.md` | 揭示为什么质量记忆必须建立在空间去遮挡之上，并诚实呈现排球边界 |
| **Fig. 5** | **第 4 章机理边界双联图**：左图 `S30 v2` 离线可见度 `AUROC (0.668→0.961)` vs 闭环 `HOTA (59.61→59.12)` 解离对照；右图 `S33` `Train→Val25` 边际触发率漂移柱状图（Part A `11.6%→22.8%`，Part B1 `11.5%→48.5%`） | `s30v2/README.md` + `s33/aggregate_metrics.csv` | 用两张极具洞察力的反直觉图撑起第 4 章深度讨论 |

---

## 二、需要服务器用原视频帧 + 权重生成的定性可视化图（3 张，★ 小论文必补 P0！）

> 当前 Git 仓库内仅有指标 CSV/JSON，**没有保存原图帧与可视化 `.png`**（符合 `AGENTS.md` 不向 Git 提交大媒体文件规范）。在定稿前，需要让服务器按以下规格导出 **3 组高清精选图（总计 < 5 MB）**：

| 图号 | 定性可视化内容 | 建议抽样序列与帧段 | 需展示的视觉元素 |
|---|---|---|---|
| **Fig. 6** *(P0 必补)* | **`7×7` 预测空间可见性热力图对比** | DanceTrack `val25` 密集交叉帧（如 `dancetrack0019`、`dancetrack0041` 中存在明显前后遮挡的双人框） | 同一检测框四联图：① 原图+邻域框；② `B1` 均匀权重（全 `1.0`）；③ **`B2_PAFPN_RT (Y2)` 预测的 `7×7` 热力图**（清晰压低被前人遮挡的格子、高亮可见头部/躯干）；④ `S30 v2 SAM2` 蒸馏版热力图（对比揭示其把背景边界也压低导致 `det_quality` 整体缩水） |
| **Fig. 7** *(P0 必补)* | **拥挤交错身份保持定性对比（时序 4 帧）** | DanceTrack `val25` 上 `B2` 明显胜出 `B0/B1` 的代表段（从 `s27/per_sequence_metrics.csv` 挑增益前 3 段，如 `dancetrack0041` 等）+ `MOT17-11-FRCNN` 移动相机拥挤段 | 上中下三行分别画 `B0_OCSORT`、`B1_PAFPN_RT`、`B2_PAFPN_RT` 在交叉前→完全遮挡→交叉离开 4 帧上的带 ID 颜色框，用红箭头标出 `B0/B1` 换号点与 `B2` 稳定保号 |
| **Fig. 8** *(P1 选补)* | **典型失败案例诚实剖析（2 帧）** | DanceTrack `dancetrack0014`（`B2` 最差段 `-4.10`）或 SportsMOT 排球过网远景小目标帧 | 客观呈现极端重叠/小框场景下 `7×7` 网格分辨率与框几何先验的物理极限，极大增强论文可信度 |


---

## 三、已落地 10 张 300-DPI 论文高清图总清单（`docs/thesis_paper_pack/figures/`）

> 所有插图均已生成并验收落盘（Phase 1 6 张由 S34 生成；Phase 2 4 张由 S38 Stage P 生成，其中 `fig7_v2 / fig8_v2` 为本地后校验修正版，移除了原 `fig7` 中未核实的 Phase 1 `B2` `test35` 分项柱并优化了 `fig8` 标签防遮挡；原 `fig7 / fig8` 保留不动以维持 S38 审计 SHA-256 不可变）。

| 论文使用文件名 | 所属章节 | 大小 | 推荐中文图注摘要 |
|---|---|---:|---|
| [fig_pareto_efficiency_val25.png](figures/fig_pareto_efficiency_val25.png) | 第 3 章 | 317 KB | DanceTrack `val25` 跨 7 范式精度–速度–显存 Pareto 对比（`B2_PAFPN_RT` `19.40 FPS / 0.755 GiB`） |
| [fig_three_benchmark_gradient.png](figures/fig_three_benchmark_gradient.png) | 第 3 章 | 241 KB | `B2_PAFPN_RT` 跨 DanceTrack / SportsMOT / MOT17 三基准单调增益梯度与 MOT17 移动相机分解 |
| [fig_vis_heatmap_comparison.png](figures/fig_vis_heatmap_comparison.png) | 第 3 / 4 章 | 1.38 MB | 拥挤交叉帧 `7×7` 空间可见性热力图对照（原图 / `B1` / `B2_Y2` / `S30 SAM2` 蒸馏） |
| [fig_qualitative_dancetrack_crossover.png](figures/fig_qualitative_dancetrack_crossover.png) | 第 3 章 | 1.21 MB | DanceTrack 密集交叉 4 帧定性身份保持对比（`B0` vs `B1` vs `B2_PAFPN_RT`） |
| [fig_qualitative_mot17_11_crossover.png](figures/fig_qualitative_mot17_11_crossover.png) | 第 3 章 | 2.16 MB | `MOT17-11-FRCNN` 移动相机拥挤商场交叉保号定性对比 |
| [fig_failure_case_honest.png](figures/fig_failure_case_honest.png) | 第 4 章 | 1.10 MB | 极端小目标与排球俯拍场景下 `7×7` 框几何先验的物理边界案例 |
| **[fig7_phase1_vs_phase2_frontier_v2.png](figures/fig7_phase1_vs_phase2_frontier_v2.png)** *(论文推荐用 `v2`)* | **第 5 章** | 177 KB | Phase 1 vs Phase 2 DanceTrack `val25`（同冻结 `train40 YOLOX-X` 3 种子）与盲测 `test35` 官方 CodaBench 对比（文献值斜纹标示，未核实分项显式留空） |
| **[fig8_amodal_m3_cross_domain_ablation_v2.png](figures/fig8_amodal_m3_cross_domain_ablation_v2.png)** *(论文推荐用 `v2`)* | **第 5 章** | 240 KB | 左：S38 `motion_dev8` 6 档 `TMS+CoI` 加性消融机理边界；右：`12K M3` 在 DanceTrack (`+2.91`) 与 SportsMOT 零样本 (`+4.88`) / 域内 (`+5.11`) 普适增益 |
| [fig9_sportsmot_three_sports_resolution.png](figures/fig9_sportsmot_three_sports_resolution.png) | **第 5 章** | 129 KB | SportsMOT `val45` 总体与篮球 / 足球 / 排球三层对比：Phase 2 彻底治愈 Phase 1 排球俯拍负增益（`74.55 → 80.18 / 81.60`） |
| [fig10_st_idc_mechanism_and_causality.png](figures/fig10_st_idc_mechanism_and_causality.png) | **第 5 章** | 163 KB | `0f` 在线到 `W ≤ 60f` 有界因果连轨（`0` 截断误差）在 DanceTrack（同质舞服）vs SportsMOT（异队服）上的 `IDF1 / AssA` 机制对比 |
