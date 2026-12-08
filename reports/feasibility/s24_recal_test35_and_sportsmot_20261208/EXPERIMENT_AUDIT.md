# S24 实验完整性审计

2026-12-08，GPT-6.2-Sol ultra 从独立上下文执行只读语义审阅，属同家族暂定裁决 **`WARN`**。另以归档源执行确定性核验。评测、训练和推理未独立复现。[结构化审计](EXPERIMENT_AUDIT.json) · [检查](checks.json)

| 项目 | 裁决 | 核查证据 |
| --- | --- | --- |
| A. GT 与因果边界 | PASS | 155 个有标签 GT 文件的哈希与归档一致。线上推理只读图像或检测和特征，轨迹生成后才做正式评分。264 对 RECAL/STRICT 确定性关联日志逐字节相同，覆盖 8 个条件的 dev8 和 val25。58 份新闭环首段截断收据与输出对账。[跟踪](../../../scripts/s24_track.py) · [评分](../../../scripts/export_s24.py) |
| B. 指标口径 | PASS | HOTA、DetA、AssA、IDF1、MOTA 以 TrackEval 原值乘 100，CLEAR 计数保持整数。360 个标定候选的代理分数与选型规则已复算。Sports COCO 门为有标注逐帧静态检测诊断。[评分转换](../../../scripts/run_s15_motip.py#L681) · [候选表](phase1_and_sportsmot_calibration.csv) · [检测器门](sportsmot_detector_selection.json) |
| C. 结果与覆盖 | PASS | 110 行聚合、1,500 行逐段共 14,490 个正式指标字段与源评分对象完全一致。另核对 14,085 个 TrackEval 原始明细字段和 49 份正式汇总、1,236 个有标签新轨迹文件哈希。九份 ZIP 的 315 个轨迹成员及 9 个测试前缀通过核验。[指标](aggregate_metrics.csv) · [逐段](per_sequence_metrics.csv) · [ZIP 清单](test35_submission_manifest.json) |
| D. 执行与重试 | PASS | 6 组 Sports 末轮权重和 6 份复用权重哈希一致。Sports 全训练记录共 164,520 个有限连续步。124 个 GPU 守护收据全部通过。首次磁盘门及兼容重试各有归档。重试锁保存原检测、选型、源码及父尝试哈希。[运行清单](run_manifest.json) · [学习曲线](sportsmot_learning_curves.json) |
| E. 范围与对照 | WARN | val25 为预写的策略选择范围，val45 参与预写的检测器选择。两个 Sports 路径共用带 MOT17 和 DanceTrack 来源的 S21 检测器。原生 OC-SORT 走原输出规则，同管线的纯运动对照仍可产生不同覆盖。B2 实际包含空间掩码及质量记忆，B1/B2 的阈值可因各自训练段标定而不同。域内排球一致退步。[结论范围](CLAIMS_FROM_RESULTS.md) · [SportsMOT 竞赛规则](https://mcg-nju.github.io/SportsVideo/SportsMOT.html) |
| F. 评测类型 | PASS | 本地 TrackEval 与 CLEAR 分层使用真实 GT。train32 与 train45 标定使用显式身份代理。test35 属无标签打包核验，在线评分状态为 `NOT_SUBMITTED`。[时序检查](../../../scripts/s24_track.py#L183) · [ZIP 清单](test35_submission_manifest.json) |

首轮存储偏差保留在 `failed_attempts/sports_storage_v1/`，内存兼容版复用了此前检测与方案。配对表的划分标识在导出验收时统一，原 CSV 已按哈希留档。数值与原始 TrackEval 输出保持一致。[表头核对](report_scope_reconciliation.json) · [证据清单](artifacts.json)
