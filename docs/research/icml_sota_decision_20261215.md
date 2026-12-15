# ICML 2027 与 DanceTrack 冲榜决策备忘录

2026-12-15 · 依据本地 `baf446e` 和已复核的 S41-B。本文是事后研究判断。[S42 任务草案](../a2a/S42_ASSOCIATION_VALUE_TASK.md)未下发，未产生新成绩。

## 建议押注什么

**主攻 DanceTrack 的身份关联，SportsMOT 验证迁移，毕业论文按现有证据收尾。** 若只有一次投入机会，先让跟踪器在短窗内重新决定哪些观察属于同一个人，学习一次接轨在已有身份历史上能挽回或毁掉多少正确关联。保留零延迟 A2 作独立参照。成绩目标设为官方 test35 **76.5 HOTA**，它是内部目标，动态总榜第一须另行核实。论文成立还需要同底座学习贡献和可复现的外部验证。

### 把差距算清

| DanceTrack test35 | HOTA | DetA | AssA | IDF1 | 证据和可比性 |
|---|---:|---:|---:|---:|---|
| 本项目 A0 | 69.6 | 79.4 | 61.2 | 73.5 | 冻结 YOLOX-X 与 SAM 2.1，在线 |
| 本项目 A2 | 72.8 | 83.8 | 63.4 | 74.3 | M3，仅改输出框，在线 |
| 本项目 A5 | 73.5 | 83.6 | 64.7 | 76.7 | M3 加拆分接轨，最长前视 60 帧 |
| [MOTIP2-X](https://arxiv.org/pdf/2610.10391) | 74.8 | 84.3 | 66.5 | 78.7 | 端到端论文结果，第一档目标 |
| [SAM2MOT 表 1](https://arxiv.org/html/2504.04519v1) | 75.8 | 79.7 | 72.2 | 83.9 | Grounding-DINO-L，另有 Co-DINO-L 75.5 |
| [SAMTrack 作者仓库](https://github.com/Zqingy/SAMTrack) | 76.1 | 未列 | 72.8 | 83.9 | 仓库自报，未独立复现，证据级别低于论文表 |

本项目数据来自[用户归档的 CodaBench 回执](../milestones/dancetrack_test35_s36_rev2_codabench_20261213.md)，学习头仅 seed 73，A3 未提交。[官方说明](https://github.com/DanceTrack/DanceTrack)指向 [CodaBench](https://www.codabench.org/competitions/14885/)；本次无法核验实时总榜。各方检测器、数据、延迟和训练条件不同，只能作系统级目标。A5 超过某个端到端模型不能推导出我们的算法在同条件下更优。已知 test35 成绩用于此次决策，下一次提交要披露历史。

A5 对 SAM2MOT 的 DetA 高 3.9，AssA 低 7.5，IDF1 低 7.2。A0→A2 的 +3.2 HOTA 来自只改框的干预，A2→A5 仅 +0.7。按 [TrackEval](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py) 的 19 阈值定义，HOTA 为各阈值几何平均的算术平均。柯西不等式给出 `HOTA² ≤ 平均 DetA × 平均 AssA`，三项都用百分制。在 A5 的舍入值上做必要条件估算如下。

| 目标 HOTA | DetA 维持 83.6，至少需 AssA | AssA 维持 64.7，至少需 DetA |
|---:|---:|---:|
| 74.8 | 66.93 | 86.48 |
| 75.8 | 68.73 | 88.80 |
| 76.1 | 69.27 | 89.51 |
| 76.5 | 70.00 | 90.45 |

所以追到 76.1 需约 **+4.57 AssA**，冲 76.5 需约 **+5.30**。达到下界仍可能落后。两个指标会联动，改 ID 也会改变匹配与 DetA。不能把不同切分的收益相加，也不能用 val/test 的历史分差预测新测试分。

## 用已有结果排除低回报路线

[复算脚本](../../scripts/audit_icml_sota_decision.py) 用 Python 3.9+ 标准库执行 `python3 scripts/audit_icml_sota_decision.py`。核对 [S37](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/README.md) 六份 CSV 的清单哈希（内存恢复 CRLF），A2–A5 三种子 13/37/73 的 312 + 552 行，逐段覆盖、帧数、FP/FN/IDSW 加和，以及各组六项汇总种子均值。保留原文件。下表 Δ 取官方 COMBINED_SEQ 后跨种子平均。胜平负先对同一视频取种子平均再配对，平局容差 1e−6 HOTA 点。

| 数据和比较 | ΔHOTA | ΔAssA | ΔIDF1 | HOTA 胜/平/负 | 逐视频差中位数 |
|---|---:|---:|---:|---:|---:|
| Dance A3 运动学 − A2 | +1.555 | +2.851 | +3.127 | 18/4/3 | +0.319 |
| Dance A4 学习链接 − A3 | −0.154 | −0.184 | +0.303 | 7/6/12 | 0 |
| Dance A5 拆分链接 − A3 | −0.090 | −0.202 | −0.150 | 9/5/11 | 0 |
| Sports A4 − A3 | +0.560 | +1.032 | +1.116 | 24/5/16 | +0.020 |

**事后做一次理想选择。** 每段提前知道答案，在 A3/A4/A5 里挑三种子均值最高者，减固定 A3 后对 Dance 25 段等权平均，只赚 0.305。0014 单段占总收益约 64%，去掉它仅余 0.114。加入 A2 也只有 0.312。Sports 以 A4 为基线为 0.219。这只限制当前几套输出间的整段选择，不能限制局部重组或新观测，亦非官方总分上界。Dance 0014 的 A3 DetA 81.12、AssA 32.58，运动学接轨反降 1.35 AssA。0063 的 DetA 49.88、AssA 24.45，双项都差。二者用于解释异质性，不据此调参。val 已多次使用，Sports 45 段有重复来源，种子共享上游，不作独立显著性推断。

- [S40](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/README.md) 的单标量 MIX 在 dev8 达 63.123，M3 61.927，但 IDSW 从 814 增至 925。MIX 还没和纯检测框回退、相同接轨下的 M3 完整对齐，更没有 test35 成绩。将其作为不可绕开的对照，避免把框质量归功于身份学习。
- [S35-rev2b](../../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/README.md) 已做闭合换号与双向岛，整体失败；[S38](../../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/README.md) 新记忆策略均低于 61.927；[S39-rev2](../../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/README.md) 的 person 提示路线失败。不能外推为所有分割底座失败。保留 [S41-B](s41_icml_evaluation_novelty_20261215.md#s41b-review) 的 0/36,154 作为边界，停止前段换配主张。

## 三种押注及选择依据

| 方向 | 支持理由与弱点 | 资源与决策 |
|---|---|---|
| 1. 用历史身份质量决定接轨、重分配或新建 | 直接打最大的 AssA 缺口。现有连接器主要看端点，持续输出错误身份时可选机会有限。新方法允许同一个原始 ID 在相邻块中改归属。若上游已丢人或特征也被污染，就可能失败 | 首选。复用已有逐帧框、分数和 256 维 SAM 指针，CPU 一轮验证可学习性。强对照胜出就停止方法主张 |
| 2. 独立视觉证据恢复遮挡后身份 | 交叉前后从独立单帧图像取得人体部件或姿态证据，检验历史记忆是否把两人特征同化。相似舞服和同步动作可能使新证据无效 | 仅当同图诊断有空间而现有特征无力、并有错误归因证据时考虑。需额外图像前向、许可和代价评估。未立项 |
| 3. 接入更强的现成身份底座，保留框输出策略 | [SAMTrack 入口](https://github.com/Zqingy/SAMTrack/blob/main/run.py) 可见，作者报告有选择记忆、寿命管理和深度信息。可复现性、检测配置、深度依赖与授权均待核。[SAM2MOT 官方库](https://github.com/TripleJoy/SAM2MOT) 本次仍只见说明和资产 | 冲榜备选。换底座后应同时报告原封不动的上游分数、简单框对照及方法增量。无法锁定上游就放弃。即使超过 76.1 也可能只有工程价值 |

**为什么把第二数据集放在迁移验证。** [Selective Mask Propagation v3 表 3](https://arxiv.org/pdf/2606.13033v3) 报 SportsMOT test 87.2，包含球衣、队伍信息和全局接轨。我们的 78.630 是 val45，不能直接相减。现有 A4 在 Sports 有增益，在 Dance 反向，恰好可以检验同一种学习目标是否跨域稳定。历史 [S37](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/README.md) 花 21.727 GPUh、7.797 小时，涉及多项工作，不作新任务报价。现有机器历史为 4090 D 平台，允许物理卡 1/2/3/4/6/7，当前空闲未知。首轮无需探测或动用任何卡。

## 真正可能构成论文的部分

已有 [Multicut](https://arxiv.org/abs/1608.05404)、[Split and Connect](https://ieeexplore.ieee.org/abstract/document/9672670)、[半在线纠错](https://ieeexplore.ieee.org/abstract/document/10509691)、[FC-Track](https://arxiv.org/abs/2603.12758) 和 [Selective Mask Propagation](https://arxiv.org/abs/2606.13033v3) 覆盖图分组、拆接、遮挡后修正和困难窗换号。[Maksai 与 Fua](https://openaccess.thecvf.com/content_CVPR_2019/papers/Maksai_Eliminating_Exposure_Bias_and_Metric_Mismatch_in_Multiple_Object_Tracking_CVPR_2019_paper.pdf) 已学习接近 IDF 的轨迹评分，[MOTIP2](https://arxiv.org/abs/2610.10391) 已按空间距离改变身份错误代价。以上是定向检索，不能断言首创。

**候选问题**　相似度相同的两次接轨，造成的长期损害可能不同。能否只在训练时借助身份标签，教模型识别这种差异，在推理时用可见前缀做整组分配，并在证据不足时新建身份？

固定前缀内的逐帧对应，设轨迹 p 的预测行数为 P，真实身份 g 的总观察数为 Gg，两者匹配次数为 nₚg。令 Φ(p) = Σg nₚg²/(P + Gg − nₚg)。由 TrackEval 的 AssA 计数公式，若两个片段 p、b 没有共同帧，合并相对分开的分子变化恰为 U = Φ(p∪b) − Φ(p) − Φ(b)。在同一固定状态下，一对一分配中不共享片段的边可加，未接边收益为零。新块到来后状态改变，贪心解没有全片最优保证。采用逐帧 IoU 匹配的 U 是训练代理，实际 TrackEval 会全片重新匹配。单靠这个代数式不能宣称直接优化官方 HOTA。

**最值得提前推翻自己的检验**　若片段纯净、无错漏且覆盖对应身份的全部历史，长度 a、b 的同人合并收益为 2ab/(a+b)，异人合并为其相反数。长度 90 和 10 的两段对应 ±18。此时一个普通同人概率加解析长度权重就够了。只有在部分覆盖、错配、夹杂他人的片段上，额外学习才可能有价值。要保留长度对照和相同架构的同人打分器，核查收益是否真的来自这些情况。这个可证伪的退化条件比再加一个注意力模块更有说服力。

## 决策窗口

- **12 月 15–20 日**　仅建议审定[第一轮设计](../../manifests/protocols/s42_association_value_v1_20261215.yaml)。若下发，先过基线回放与解析单测，再做 CPU 开发筛选。相对最强既有/简单系统需 HOTA ≥ +1.50、AssA ≥ +2.50、IDF1 ≥ +1.00，且相对同结构最强对照 HOTA ≥ +0.50。详见任务书的全门。未过即停，不追逐某个视频。
- **12 月 21 日至 1 月 5 日**　只有首轮通过才另立第二轮确认协议。优先检验 Dance 三种子相对最强匹配对照的稳定增益、Sports 迁移、两种上游身份来源、实际延迟与计算量。需在第二轮前锁定唯一提交模型，保留所有失败。把约 71 HOTA 的 Dance val 当作冲榜预算参考，不作 test 换算。没有外推或简单规则打平，就下调 ICML 期待，保留毕业成果。
- **1 月 6–12 日内部决定**　看到独立闭环收益、作用机制和跨域证据后才建议冲主会。仅系统分数上升时优先形成可信的工程报告。若方法跨域可靠，即使未获榜首，仍可考虑方法论文。[ICML 2027 贡献类型](https://icml.cc/Conferences/2027/ContributionTypes) 中以 General 为优先，按实际贡献选。
- [官方征稿](https://icml.cc/Conferences/2027/CallForPapers) 列出两阶段评审、正文 8 页、建议 12 月 31 日 AoE 前创建 OpenReview 账号。摘要和全文分别截至 2027 年 1 月 14、22 日 23:59 AoE，对应北京时间 **1 月 15、23 日 19:59**。投前复核最新规则、匿名材料和作者义务。

当前无服务器指令、无新盲测。下一个决定只有一个，是否给 S42 一轮 CPU 预算。现有材料足以支撑严肃的学位论文实验章节，校方要求与答辩结论另行判断。
