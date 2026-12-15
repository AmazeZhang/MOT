# 03 · 论文插图选择与图注

S34 和 S38 已导出插图。旧版文件保留用于核对哈希。下表是素材索引，图内文字与当前口径冲突时须重绘后再投稿。

- 正文先放 B2 的共享特征和局部权重，再放 M3 的可见框、修正框和标注框。不要将掩码热力图当成真实深度。定性图说明挑选规则、帧号、训练种子及隐私与许可边界。
- Fig. 7 的 v2 留空外部方法分项，现可依据[校正表](02_master_metrics_and_tables.md)另行排版。Phase 1 测试分项仍缺。加注 A5 最多 60 帧前视，A3 未提交。验证集固定参照只运行一次。
- Fig. 8 的六个配置来自同一开发集。Fig. 9 只展示 SportsMOT 本阶段同底座结果。Fig. 10 展示指标变化，不能证明所有输入都满足最坏时延。
- ICML 首图建议对照同一轨迹的 A0/A2，画出匹配阈值、框与 ID 不变量。成功、无变化和损害并列，标明匹配由评测器重新计算。现有图尚不能充当这种逐帧证据。

## 素材清单

| 论文使用文件名 | 所属章节 | 大小 | 推荐中文图注摘要 |
|---|---|---:|---|
| [fig_pareto_efficiency_val25.png](figures/fig_pareto_efficiency_val25.png) | 第 3 章 | 317 KB | DanceTrack `val25` 跨配置精度–速度–显存 Pareto 对比（`B2_PAFPN_RT` `19.40 FPS / 0.755 GiB`） |
| [fig_three_benchmark_gradient.png](figures/fig_three_benchmark_gradient.png) | 第 3 章 | 241 KB | `B2_PAFPN_RT` 跨 DanceTrack / SportsMOT / MOT17 三基准增益差异与 MOT17 移动相机分解 |
| [fig_vis_heatmap_comparison.png](figures/fig_vis_heatmap_comparison.png) | 第 3 / 4 章 | 1.38 MB | 拥挤交叉帧 `7×7` 空间可见性热力图对照（原图 / `B1` / `B2_Y2` / `S30 SAM2` 蒸馏） |
| [fig_qualitative_dancetrack_crossover.png](figures/fig_qualitative_dancetrack_crossover.png) | 第 3 章 | 1.21 MB | DanceTrack 密集交叉 4 帧定性身份保持对比（`B0` vs `B1` vs `B2_PAFPN_RT`） |
| [fig_qualitative_mot17_11_crossover.png](figures/fig_qualitative_mot17_11_crossover.png) | 第 3 章 | 2.16 MB | `MOT17-11-FRCNN` 移动相机拥挤商场交叉保号定性对比 |
| [fig_failure_case_honest.png](figures/fig_failure_case_honest.png) | 第 4 章 | 1.10 MB | 选定的失败片段，不能代表总体失效率 |
| **[fig7_phase1_vs_phase2_frontier_v2.png](figures/fig7_phase1_vs_phase2_frontier_v2.png)** *(论文推荐用 `v2`)* | **第 4–5 章** | 177 KB | Phase 1 vs Phase 2 DanceTrack `val25`（同冻结 `train40 YOLOX-X` 3 种子）与盲测 `test35` 官方 CodaBench 对比（文献值斜纹标示，未核实分项显式留空） |
| **[fig8_amodal_m3_cross_domain_ablation_v2.png](figures/fig8_amodal_m3_cross_domain_ablation_v2.png)** *(论文推荐用 `v2`)* | **第 4–5 章** | 240 KB | 左：S38 `motion_dev8` 6 档 `TMS+CoI` 加性消融机理边界；右：`12K M3` 在 DanceTrack (`+2.91`) 与 SportsMOT 零样本 (`+4.88`) / 域内 (`+5.11`) 在所测条件的增量 |
| [fig9_sportsmot_three_sports_resolution.png](figures/fig9_sportsmot_three_sports_resolution.png) | **第 4–5 章** | 129 KB | SportsMOT `val45` 总体与篮球 / 足球 / 排球三层对比：Phase 2 的排球组同底座结果（`74.55 → 80.18 / 81.60`） |
| [fig10_st_idc_mechanism_and_causality.png](figures/fig10_st_idc_mechanism_and_causality.png) | **第 4–5 章** | 163 KB | `0f` 在线到 `W ≤ 60f` 有界因果连轨（抽检前缀差异为 0）在 DanceTrack（同质舞服）vs SportsMOT（异队服）上的 `IDF1 / AssA` 机制对比 |
