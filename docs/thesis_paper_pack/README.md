# 多目标跟踪论文材料索引

更新于 2026-12-15。先读[研究审查与双线行动计划](06_thesis_and_icml_review_20261215.md)。本目录汇编已归档实验、文献对比和写作建议。原始结果以各批次报告为准，测试成绩以里程碑中的用户回报为准。院校要求、论文全文和第三方独立复现仍待核实。

> [ICML 评测方向查新与取舍](../research/s41_icml_evaluation_novelty_20261215.md)提出 S41 假设。当前只有数学构造，实际视频换配频率未知。S40 的毕业论文结论不变。

## 两条路线各自交付什么

| 路线 | 研究问题 | 写作主证据 | 完成边界 |
|---|---|---|---|
| 硕士毕业论文 | 遮挡下怎样选择可见特征、恢复完整框、连接片段？ | B2 三基准、S34 消融、M3 两域、A3/A4/A5 对照与盲测 | 已具备成稿基础。按院系要求完成全文、引用、答辩材料和个人贡献说明，不依赖新增实验或 ICML 决定 |
| ICML 2027 探索 | 冻结跟踪器后，哪些低维信息足以修正可见框与全身标注的偏差？ | 固定 ID 的 A0→A2、迁移的 M3、IDSW 反例 | [S40 复核](06_thesis_and_icml_review_20261215.md) 五项均未通过。停止 M3 机制路线，保留定位与身份评测问题 |

## 阅读顺序

1. [方法与源码对应](01_method_and_architecture.md) 覆盖 B2、M3 及有界连接，区分整体效果与单因素证据。
2. [指标与对照表](02_master_metrics_and_tables.md) 汇总 S21–S40。表 13 单列开发集简单对照。表 3 的最终架构消融、表 8–9 的强对照和身份代价优先用于正文。
3. [插图与图注](03_figures_and_story_guide.md) 列出现有图片、旧版限制及替换建议。
4. [收尾清单](04_missing_gaps_and_server_supplement_list.md) 区分已完成、待核实与独立投稿工作。
5. [服务器备份说明](05_server_backup_specification.md) 用于查找历史资产。服务器清单不等于本机已验证备份。
6. [审查报告](06_thesis_and_icml_review_20261215.md) 汇总创新边界、主要审稿风险、进度表、继续和停止条件。

## 引用与复核

- [Phase 1 机读表](tables_master.csv) 为历史选录。单次运行的标准差留空，测试行的测速来自本地验证。最终 PAFPN 消融另见 [S34](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/ablation_2x2_and_k.csv)。
- [S37 DanceTrack](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/yolox_val25_3seed_aggregate.csv) 和 [SportsMOT](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/sportsmot_val45_aggregate.csv) 的固定参照只计一次。验证集已多次用于研究，种子主要改变新增模块。SportsMOT 仅修正头零样本迁移，检测器已在目标域精调。
- [Phase 1 盲测](../milestones/dancetrack_test35_codabench_20261209.md) 仅有 HOTA。[Phase 2 盲测](../milestones/dancetrack_test35_s36_rev2_codabench_20261213.md) 的 A2 为 0 帧前视，A5 最多前视 60 帧，A3 未提交。两阶段的学习方法均只引用 seed 73 的测试回报。
- [S39-rev2](../../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/README.md) 在开发集触发止损，SAM 3.1 有独立许可和 15 帧确认延迟。仅作边界分析。发布前分别核实代码、权重、数据集、图片的许可和匿名要求。
