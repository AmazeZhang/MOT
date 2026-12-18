# S51 v1.2 VisRoute 邻框消融与公开对照

**COMPLETED / NEIGHBOR_INCREMENT_SUPPORTED**。
完成 7/7 组拟合、189/189 组标定、9/9 组正式评分。累计 7.668 GPUh。

[运行清单](run_manifest.json) · [验收](checks.json) · [证据索引](artifacts.json) · [完整性审阅](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)

K=3 相对 K=0 的三种子均值差为 +2.103 HOTA、+2.960 AssA、+2.517 IDF1，IDSW 平均变化 -138.67。同种子 HOTA 与 AssA 双正为 3/3。
逐段先对种子取均值，HOTA 胜、平、负分别为 18、0、7 段。
[冻结门](evidence/gates.csv) · [三种子消融](ablation_2x2_and_k0_3seed.csv) · [同检测流公开对照](public_tbd_same_det.csv) · [总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv)

四配置的三种子均值保持预期排序。逐种子排序在 13、73 保持，在 37 发生反转。HOTA 和 AssA 描述性交互均值分别为 −0.559、−0.992 点，原单种子正向交互未在三种子均值上复现。
同检测流下 VisRoute 三种子均值为 59.607 HOTA，ByteTrack 为 49.183，原生 OC-SORT 为 55.263。VisRoute 的原始 IDSW 均值为 2,104.67，两个公开对照分别为 1,748 和 1,686。比较采用公开实现的原生默认阈值和输出策略，跟踪器的发射数量和检测准确率均有差异。

三个种子均使用复用的 DanceTrack val25。在线推理只读取冻结检测和当帧与历史信息。GT 用于 train40 拟合与标定，以及封存后的正式评分和离线 CLEAR 案例。
K=3 复用 S34 严格重标的 seed 13 和 S27 的 seed 37、73，K=0 为本轮从头训练。比较覆盖允许邻框内容和相对几何的整套训练及在线跟踪改动。三个种子的统计量为描述性结果。
九个病例的匹配 IoU 来自离线 CLEAR 回放。报告保留了阈值、身份切换与旁观者上下文，在线打分未留档。 [案例](cases.jsonl) · [诊断](diagnostics.json)

`r3` 因 SciPy 版本不符停在 A0。`r4` 在 B 通过后因 CPU 基线脚本使用了资产清单的外层字典停在 C。`r5` 重验 A0、A1 并逐项核对 r4 的七组 B 权重、标定和预测，随后执行 C 及唯一一次正式评分。两个正式对照在 CPU 上运行。可选 Deep-OC-SORT 的本地嵌入实现依赖 CUDA，未纳入。 [兼容修复](evidence/compatibility_repair.json) · [公开基线配置](evidence/public_baselines_config.json) · [数值复算](evidence/technical_replay.json)

研究端下一步核对表 1、表 4 和主张边界后归档。本轮到 R 停止。
