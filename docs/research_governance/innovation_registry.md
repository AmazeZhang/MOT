## 2026-12-19 · S53 v1 低分观测的状态更新 · 设计冻结，未运行

[任务书](../a2a/S53_STATE_UPDATE_TASK.md) · [动机和查新](../research/after_s52_20261219.md)。在当前匹配及输出相同时，分开改变运动与外观状态，用后续 32 帧跨窗身份配对监督在线决策。检验相对原生更新、常数、置信度、短期与可加模型的闭环增量。训练时一次干预与部署时反复介入有分布差异，未证实方法有效、首创或泛化。

## 2026-12-19 · S52 邻框取值 · STOP，原邻框复核通过

[研究复核](../research/s52_review_20261219.md)确认 D 主臂相对 HYBRID 基线 −1.353 HOTA，固定标定 −1.766，F 跳过。保留原始邻框方法，P 两套策略平均收益成立，未识别特定路径的独立贡献。

### 2026-12-18 · 原设计

[夜间任务](../a2a/S52_NEIGHBOR_VALUE_TASK.md)从 [S51 已有邻框对照](../research/s51_review_20261218.md)出发，分开检验完整邻框寻址和主体框外内容读取。V_OUT 是唯一主臂，K_OUT、KV_OUT、V_ROT 排除替代解释，V_HALF 仅测强度敏感性。外侧格不等于干净人体像素。P 单独核验原始邻框贡献，不能替代新模型门。无提分、首创、泛化或实时性结论。

## 2026-12-18 · S50 复核归档 · STOP

[研究复核](../research/s50_review_20261218.md)确认五个新头均未达到 HYBRID 系统门。FULL 对 LOCAL 提高 0.536 点 HOTA，配对性能条件过 4/8。固定权重与标定，关掉新增在线得分后 HOTA 提高 0.794 点、IDSW 多 18 次。训练附加监督的独立收益未识别，不作为论文已证实贡献。

## 2026-12-18 · S50 共享特征上的局部身份监督 · 设计冻结

[研究决策](../research/s50_direction_20261218.md)将原 B2 的可见性池化扩展为对历史轨迹的逐位置投票。固定主体和替换区域、切换两个来源，比较区域内外来源偏好变化。以 LOCAL 控制逐格监督、BAG 控制面积标签、POOL 控制容量和池化方式，HEAD 无新增标签。系统收益与配对增量分别裁决。局部表示、局部替换已有先例，尚无真实训练、提分或首创证据。

## 2026-12-18 · S49 时间尺度复核归档

[研究复核](../research/s49_temporal_review_20261218.md)确认六门通过五项。相对 S4 的跨窗增量为 +1,649.8125 行人帧，相对 MATCH 为 +327.0625，后者仅 3/8 段受益。保留整段身份匹配与切换次数的反例，未证实特定位置选择有独立贡献，不推进 S50。

## 2026-12-17 · S49 复核 STOP，逐人独立切换的增量未获支持

[研究复核](../research/s49_review_20261217.md)确认实际读取 8/8，ROBUST 通过 12/34 项，三组机制对照的九项性能门全部失败。SELF 只作为事后开发参照，较 S4 的 HOTA +2.0547、IDSW +70。MATCH 按 ROBUST 配额清除，未隔离 SELF 的清除量。A1 严格验收不完整，不追加同线试验。

[SELF 补充分析](../research/s49_self_audit_20261217.md)给出同状态下 MATCH 对 SELF 清除位置的覆盖下界 97.55%。MATCH 继承 JOINT，且按 ROBUST 配额补足。普通清除、清除量和特定位置的贡献尚未分离。对 S4 的全局身份匹配增加与局部切换代价并存，无法通过两者的整段回退同时满足五胜与切换不增。

[时间尺度判断](../research/s49_temporal_decision_20261217.md)区分切换数、逐帧可匹配容量、窗内与跨窗约束。0033 和 0037 相对 MATCH 的宽松匹配差额缩小，0086 扩大。分窗评测有既有文献，不能据此主张首创。真实分窗结果未知，方法立项暂缓。

## 2026-12-17 · S49 空间记忆写入假设冻结时的记录

[研究备忘录](../research/s49_direction_20261217.md)区分所有人同步移除长期锚与每人独立移除。固定写入集合和两路分数时，最坏组合可精确判定像素归属是否稳定。数学判定已用合成输入检验。只有真实闭环超过历史强参照、同步切换、本人切换及等量清除，才值得下一步讨论方法贡献。尚无实测收益或首创结论。

## 2026-12-17 · S48 B 补证已复核，暂不续跑原单步检验

[复核](../research/s48_b_review_20261217.md)发现 S2−S0 在 0037 和 0086 的共同检测连续性与 IDF1 方向相反。历史写入标记没有覆盖额外长期锚的读取年龄。保留同状态对照思路，后续只考虑能验证动作写回后整段关联质量的设计。B 不能直接否定尚未执行的 G/D，未获得新增方法成绩。

## 2026-12-17 · S48 v1 研究问题冻结时的记录

[任务书](../a2a/S48_IDENTITY_DIAGNOSTICS_TASK.md)先补齐历史身份诊断。新增检验询问，在相同 S2 状态上，若额外锚点改变检测归属，整帧切换能否胜过两种恒定读取策略。门槛同时约束相对两者的净增次数与视频覆盖。即使通过，也只支持研究端审议新闭环方案，当前无新增跟踪成绩。

## 2026-12-17 · S47 v2 已归档，长期记忆的条件性收益是待验证线索

[研究复核](../research/s47_v2_review_20261217.md)与[逐段配对表](../research/s47_v2_paired_20261217.csv)显示，S4 在开发集相对 MK3 的 HOTA +0.1833 点，AssA 与 IDF1 均略低。11/18 项数值门通过，身份诊断未完成，维持 INCONCLUSIVE。固定出生和碰撞选项时，打开长期记忆在 0037 的四种组合下均降低三项指标，在 0020、0086 均提高。该事后观察可用于提出风险识别问题，尚无证据确认跨目标干扰、独立方法贡献或测试集增益。停止本轮。

## 2026-12-17 · S47 v2 完整消融计划冻结时的记录

[任务书](../a2a/S47_ONLINE_LIFECYCLE_V2_TASK.md)沿用原版全部十段科学配置，扩展正式推理预算并修复资源判断及失败留证。v1 与 v1.1 均未进入 B，本版仍为首次科学比较。全 18 项通过只支持研究端评估独立确认的必要性。计时、数值对齐及过往单段输出不构成新跟踪成绩。

## 2026-12-17 · S47 v1.1 通过单段 S0 复现，资源门停止，科学证据不足

[研究复核](../research/s47_v1_1_review_20261217.md)核对多锚点配对记录及 0020 历史输出。闭环 0/88。没有可归给出生、记忆或仲裁的指标或交互效应。资源外推对视频负载敏感，仅作工程成本复核。保持 S46 关闭，不自动进入新一轮。

## 2026-12-16 · S47 v1 首轮证据不足，v1.1 仅恢复已冻结设计

[研究复核](../research/s47_a1_review_20261216.md)确认首轮在 S0 历史一致性检查处中止，正式闭环 0/88。出生、长期记忆及碰撞仲裁均无可供比较的成绩。多目标记忆干扰仍是待检验假设。[v1.1 交接](../a2a/S47_ONLINE_LIFECYCLE_RESUME_V1_1.md)保留原科学门与累计上限，仅一次工程纠偏获准，待下发。以下为首版设计。

## 2026-12-16 · S47 v1 在线身份管理，研究设计冻结，尚无实验结果

[任务书](../a2a/S47_ONLINE_LIFECYCLE_TASK.md) · [协议](../../manifests/protocols/s47_online_lifecycle_v1_20261216.yaml)。以既有方法启发的出生、长期参考和运动仲裁做闭环系统消融。三项主效应、交互及简单出生对照用于筛选后续研究问题。没有独立的初始化后查重效应，不能把组合收益归给单个组件。只允许一轮开发比较。相对三个参照全部达标才讨论一次独立确认。

多目标之间通过检测分配及空间互斥影响长期身份的假设保留为候选，尚未立项。仅有分数交互或 IDSW 共现不足以支持因果机制或原创主张。2026-12-31 内部复盘时将学位论文、系统性能、原创方法分别判断。

## 2026-12-16 · S46 历史观测的交互，STOP_CURRENT_METHOD

[研究复核](../research/s46_round1_review_20261216.md)。训练侧同状态探针通过 4/6，FULL 对 DIRECT 降低 0.002836 nat/查询，全体净多答对 6 条。双人同候选子集中互换仍为 18 次。只保留局部预测证据，关闭四格交互路线，不进入闭环。以下为首次设计。

[研究依据与重叠风险](../research/phase4_icml_sota_reset_20261216.md) · [候选任务](../a2a/S46_MEMORY_INTERACTION_TASK.md) · [协议](../../manifests/protocols/s46_memory_interaction_v1_20261216.yaml)。固定当前检测，交叉两时刻的两名候选。检验四格交互能否提供独立于行列均值、简单乘积、正常传播及已有指针的身份信息。高重合风险，尚无新颖性或提分结论。首轮仅 train32 局部检验，通过后最多另议一轮闭环。S45 不重新启动。

## 2026-12-16 · S45 原生轨迹子集的联合选择，STOP_TRAIN

[研究端结案](../research/s45_round1_review_20261216.md)。联合求解相对同权重独立选择高 0.326 HOTA，落后整段选择 0.511，B 门 2/5，未进入 C。保留对照结论，关闭双向轨迹后处理路线。以下为原方案。

[研究依据](../research/s44_review_and_s45_decision_20261216.md) · [任务书](../a2a/S45_NATIVE_PATH_CUT_TASK.md) · [协议](../../manifests/protocols/s45_native_path_cut_v1_20261216.yaml)。固定匹配下用母轨迹分母构造非负成对贡献，学习后用最小割联合选择。主对照 SPLIT 分摊同一收益，FLAT 保留各轨总权重。图割已有先例，固定匹配的数学界不能代替真实 HOTA 证据。先过 CPU 五门再做一次 dev8 九门。未通过即关，全过仅另议一次确认。

## 2026-12-16 · S44 轨迹交换的整轨边际收益监督，STOP_CAL

[回传复核](../research/s44_review_and_s45_decision_20261216.md)确认五头均选 OFF，四项门槛全未通过。0057 精确组中按边际符号组合反而使固定匹配 Q 降低 652.63。关闭该实现，以下保留原方案。

[研究决策](../research/s44_icml_decision_20261215.md) · [任务书](../a2a/S44_EXCHANGE_CREDIT_TASK.md) · [v1 设计](../../manifests/protocols/s44_exchange_credit_v1_20261215.yaml)。冻结正放输出，以倒放跟踪提供另一套连接。检验在合法连接组合中按排列平均整轨收益的监督是否胜过局部、单端、双端及独立随机组合监督。双向跟踪、交替匹配与 Shapley 采样已有先例，未确立首创或性能。严格离线。首轮先过标定门，再要求 dev8 同时超过 MK3 和最强对照等九项条件。任何科学门失败关闭，仅全过可另议一次确认。

## 2026-12-15 · S43 观测共享的身份置换决策，A 阶段 STOP_SUPPORT

[研究端复核](../research/s43_round1_review_20261215.md)确认 train32 GT 辅助机会门仅过 1/3，HOTA +1.211、AssA +2.300，IDSW +36。关闭当前置换方案。共享视图的独立贡献尚未评测，不能声称有效或无效。以下为原设计。

[研究判断](../research/phase3_icml_identity_recovery_20261215.md) · [任务书](../a2a/S43_SHARED_VIEW_CYCLES_TASK.md) · [v1 协议](../../manifests/protocols/s43_shared_view_cycles_v1_20261215.yaml)。检验同一观测在原配和新配共用视图时，最坏相对收益能否在固定 MK3 行下筛出更可靠的身份置换。闭合换号、DINOv2 和动态规划均有先例。主张限于这项约束的增量与外推性，尚无证据证明首创或达标。固定对照含单视图、独立边、同步、均值、等面积移位和逐切点等量改动。仅首轮设计，八项门槛联立，失败关闭，成功仅允许评议确认方案。S42 保持关闭。

## 2026-12-15 · S42 边际关联收益回归，004 完成，FAIL_CLOSE_S42_NO_RETUNE

[原研究判断](../research/icml_sota_decision_20261215.md) · [首次停机](../research/s42_round1_return_review_20261215.md) · [004 交接](../a2a/S42_STAGE_B_RESUME_004_TASK.md) · [最终复核](../research/s42_resume_004_review_20261215.md)。24 维 VALUE 在 dev8 seed 73 的 HOTA 为 62.087，低于 MK3 63.527 和 KEEP 63.123，八项门槛只通过 DetA。GT 代理在相同状态下对 KEEP 的 164 个变更块为 74 正、90 负。保留解析特例和负消融，关闭现有实现，不扩跑，不主张边际收益学习有效或已达 SOTA。

## 2026-12-15 · S41-B 已完成，主门 0/3，STOP_PREFIX_CLAIM_NO_RETUNING

[研究端复核](../research/s41_icml_evaluation_novelty_20261215.md#s41b-review)主比较严格换配 0/36,154，0/8 段，前段诊断 AssA −0.004668 点。按以下原方案停止，不进入第二轮。

[查新与推导](../research/s41_icml_evaluation_novelty_20261215.md) · [任务](../a2a/S41_HOTA_PREFIX_AUDIT_TASK.md) · [协议](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)

固定前半段输出和全部预测 ID，后半段改框是否会引起有实质影响的前段 HOTA 换配？已知 HOTA 全局依赖，候选差异是前段匹配审计和后段几何变化下的逐边稳定条件。未验证真实频率和覆盖率，不能声称已改变排名。A 只补交旧材料。另行下发的 B 须同时达到主比较 ≥1‰ 严格换配、≥4 段出现、前段诊断 AssA 绝对差 ≥0.10 点，方可复核是否值得设计第 2 轮。任一未过停止。禁止据此扩展 S40 或认定跟踪方法晋级。

## 2026-12-12 · S33 执行收口（`COMPLETED_NEGATIVE_PRIMARY_GATES_NOT_MET / CLOSE_S33_POST_HOC_VG_FSCA_ROUTE` · 审计 `WARN` · 主张 `PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`）

- [权威报告](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/README.md) · [实验审计](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/CLAIMS_FROM_RESULTS.md) · [任务书](../a2a/S33_VG_FSCA_FAST_SLOW_AND_FDTA_SOTA_TASK.md) · [协议](../../manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml)。
- **Part A (`B2_PAFPN_RT seed73 + SAM 2.1 Large` · DanceTrack `val25`)**：`A0_B2_PAFPN_RT_FAST = 60.246217 HOTA @ 19.124 FPS / 0.755 GiB`；黑盒 `A1_SMP_MARGIN_ONLY_CTRL = 60.120159 @ 12.734 FPS`（`val25 SAM2 24.224%`）；`A2_B2_VG_FSCA_SAM2L = 60.145807 @ 13.060 FPS / 4.463 GiB`（`val25 SAM2 22.754%`, `61` 次纠偏），净负 `-0.100410 HOTA`，未过晋级门（条件 `5%/10%` Pareto 未触发）。
- **Part B1（CVPR 2026 `FDTA` `DanceTrack.pth` 零泄漏审计 + 插件）**：① 强制审计确认 `B0_FDTA_ORIG = 64.638019 HOTA / 55.763865 AssA / 2,694 IDSW @ 10.433 FPS`（干净 `train-only` 区间 `[63.0, 74.5]`）；② 纯协议切换 `B1_FDTA_HUNGARIAN_CTRL = 64.918709 HOTA / 56.315762 AssA / 2,531 IDSW`（`+0.280690 HOTA / -163 IDSW @ 10.510 FPS`）；③ 事后硬遮蔽+余弦重连 `B2_FDTA_VG_HYGIENE = 63.094282 HOTA / 3,244 IDSW`（`-1.543737` vs `B0`）与 `B3_FDTA_VG_FSCA_SAM2L = 63.012350 HOTA @ 6.818 FPS`（`val25 SAM2 48.518%`, `288` 次纠偏）均未过门，`test35` `NOT_TRIGGERED`。
- **第 5 章实证止损与登记**：确证**“分布内边距阈值向未见拥挤 `val` 漂移（`11.5%–11.6% → 22.8%–48.5%`）”**与**“事后硬零化特征掩蔽破坏端到端时序解码器注意力”**两项跨范式负结果；登记为 `CLOSED_NO_FURTHER_TUNING`（不做 `val25` 事后微调），总耗 `6.815h / 8.481 GPUh / 7.257 GiB`（`61/61` 次受保护启动排除 GPU `0/5`、`1,872` 单元格零误差、`independent_reproduction: NOT_RUN`）。

## 2026-12-11 · S32 执行收口（`PARTIAL_PART1_COMPLETED_PART2_BLOCKED` · Part 1 `MOT17` 三基准满贯达成 · Part 2 `TripleJoy/SAM2MOT` 上游无源码阻断）

- [权威报告](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/README.md) · [实验审计](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/CLAIMS_FROM_RESULTS.md) · [三基准汇总](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/three_benchmark_summary.csv) · [任务书](../a2a/S32_MOT17_CLOSURE_AND_SAM2MOT_FAST_SLOW_SOTA_TASK.md) · [协议](../../manifests/protocols/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211.yaml)。
- **Part 1 `MOT17-val-half`（`PASS / ACCEPTED`，`0.266h / 1.028 GPUh / 1.731 GiB`）**：纯 `PolicyTracker` 完成 `14/14` 组，干净 `bytetrack_ablation` 域内 3 种子 `B2_PAFPN_RT` 达 `62.713 ± 0.143`（胜 `B1 62.322` **`+0.391 HOTA / +0.735 AssA`，`3/3` 正**，胜 `B0_OCSORT 61.798`）；迁移组 `62.683` 胜 `B1 62.497`（`+0.185`）。与 DanceTrack（`+2.544`）、SportsMOT（`+1.404`）共同完成第 3 章三基准满贯，且明确仅适用于 `B2_PAFPN_RT_Y2`（与已拒的 S30/S31 变体严格隔离）。
- **Part 2（`BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）**：已拉取 `TripleJoy/SAM2MOT@7bdae12` 与 `sam2.1_hiera_large.pt`，核实上游含 `0` `.py` 文件（仅 `README/LICENSE/assets`），全部 5 组条件明确标 `BLOCKED_NOT_RUN`、`test35` `NOT_TRIGGERED`；待研究端择路另立 S33。

## 2026-12-11 · S31部分执行归档收口（`STOPPED_PARTIAL / NO_PROMOTION`，用户决定不补跑 MOT17）

- [权威报告](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md) · [实验审计](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/CLAIMS_FROM_RESULTS.md) · [任务书](../a2a/S31_HYBRID_MOTION_OCC_MECHANISM_AND_MOT17_TASK.md) · [协议v2](../../manifests/protocols/s31_hybrid_motion_occ_mechanism_and_mot17_20261210.yaml)。Track1/2已执行，不能再标DESIGN_READY_NOT_RUN；全S31未完成。
- Track1 Dance Hybrid `60.270590 ± 0.722408`，vs Y2 `+0.663263`，未过`60.40 / +0.80`门；Sports vs Y2 `−0.820730`。零参数组合属于自定义Hybrid整包，非官方Hybrid-SORT复现或全球SOTA证据；原PolicyTracker已共享native ORU，ORU不是本轮新增缺失组件。无晋级/test35新包。
- Track2 OCC vs剪影Dance `−0.538514 HOTA / −0.741290 AssA`，Sports `+0.168876 / +2.110472`，共同主门失败；恢复预测质量尺度不足以确证det_quality唯一根因。OCC仍为SAM2伪标签，不是真实前后深度GT。
- Track3 MOT17数据/ablation权重可用，但迁移Hybrid标定非有限Kalman预测停机，`0/26`官方评分，域内训练未启动；第三基准主张证据不足。原执行`3.853813h / 14.168567 GPUh / 14.537 GiB`，无自动重置过期墙钟预算。两路独立只读审阅已完成（审计 `WARN`，主张 `NO_PROMOTION`），**用户决定本轮就此归档、不补跑 MOT17**，仅作研究端复核与新方向转向。

## 2026-12-10 · S30 v2 复核收口（`COMPLETED_STAGE_E` · 审计 `PASS` · 剪影蒸馏 `NO_PROMOTION / STOP_ROUTE` · 同步确认 `B2_PAFPN_RT` SportsMOT 3 种子 `+1.404`）

- 见 **[S30 v2 报告](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/README.md)** · **[S30 v2 审计 `PASS`](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/EXPERIMENT_AUDIT.md)** · **[主张边界](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/CLAIMS_FROM_RESULTS.md)**（`7.19h / 33.78 GPUh / 0.64 GiB`，GPU `0/5` 零触碰）：
  1. **机理与闭环解离确证**：11 段留出 `val` 离线像素可见性对齐 `PASS`（`L1 0.4626 -> 0.1142`、`AUROC 0.6676 -> 0.9605`），但因剪影去背景将预测均值从 `0.804` 压至 `0.396` 扭曲了粗粒度 `7×7` 池化与 `det_quality`，导致 `B2_SAM2_DISTILL` 在 DanceTrack `val25`（`59.121` vs `Y2 59.607`）与 SportsMOT `val45`（`58.944` vs `Y2 59.575`，排球 `66.735` vs `67.389`）均弱于原 `B2_Y2`，剪影蒸馏增效主张登记为 `REJECTED`；
  2. **同步确认 `B2_PAFPN_RT`（原 `Y2` 单次前向 `356K` 版）SportsMOT 3 种子正增益**：`59.575 ± 0.500` 胜等参 `B1 (58.171 ± 0.445)` **`+1.404 HOTA / +2.510 AssA / +1.693 IDF1 / -174 IDSW`**（篮球 `+3.275`、足球 `+0.448`）；
  3. **最小零 GT 在线 `SAM 2.1` 基线 `TEACHER_YOLOX_SAM2_REF`（25 段）**：实测 `30.346 HOTA / 83,115 IDSW @ 1.642 FPS / 5.114 GiB`。

## 2026-12-10 · S30 v1（`STOPPED_PARTIAL` · 审计 `PASS` · 工程门停机）

- 见 **[S30 v1 报告](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/README.md)** · **[S30 v1 审计](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/EXPERIMENT_AUDIT.md)**（状态仍 `NOT_SUPPORTED_BY_PROVENANCE`，下游 Stage B–D 全部 `NOT_RUN`）。已实证隔离 `SAM 2.1` 环境可用且 5 段诊断视频质量 4/4 通过（无遮挡 `0.472`、高遮挡 `0.310`、对比 `-0.162`、显存 `1.16 GiB`、`y2` L1 分歧 `0.516` 且排球最高 `0.537`）。

## 2026-12-10 · S29单轮收口：NO_PROMOTION / STOP_CURRENT_VARIANT

全联合MOTIP+零初始化VDA残差整包在seed13复用val25未过冻结门。主协议VDA-BASE +0.298 HOTA/+0.304 AssA；副协议-0.809 HOTA，主协议总/高交叠IDSW+65/+105。研究端核查曲线确认 `residual_ratio` 膨胀至 `0.716`（`out_proj_norm=2.58`）且对非遮挡帧无条件叠加、两臂 `native_id_loss` 几乎无差，正式关闭该变体并登记为 `REJECTED`（仅限当前 S29 全联合 Adapter 变体）。[报告](../../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)

# 创新主张台账

**2026-12-09 · 立项 S29（方向 A 过夜主战：全联合端到端 `MOTIP + 零初始化解耦遮挡可见性适配器 VDA-Adapter`，`DESIGN_READY_NOT_RUN`）：**
- 见 **[S29 任务书](../a2a/S29_E2E_MOTIP_VDA_ADAPTER_TRAIN40_TASK.md)** 与 **[S29 协议](../../manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml)**（状态 `NOT_SUPPORTED_BY_PROVENANCE`）。基于本机已验 `MOTIP@ffc0e905` 与官方 `train40`-only 权重（S16 `val25 = 64.520 HOTA`，其中 `63.7%` IDSW 为同帧高交叠竞争），将我们的 `B2` 邻域条件空间可见性掩码封装为单次前向多尺度 DETR 编码器特征 `7×7×256` 零初始化残差适配器（`VDA-Adapter`，`<=3%` 新增参数，严禁缩放 2D 坐标/box 通道），以 6 卡 `bf16` 全联合端到端对等微调 `E2E_MOTIP_BASE_FT` vs `E2E_MOTIP_VDA_FT`（+ 冻结 `E2E_MOTIP_OFFICIAL_ZERO_FT` 参照），检验能否在 `val25` 突破 `>= 65.5 HOTA`（双对照净增）以晋级 S30 冲刺官方 `test35 70+`。

**2026-12-09 · S28 复核关闭冻结 `PAFPN + MOTIP` 支线，同步归档 `B2_PAFPN_RT` 官方 `test35` `61.80` 阶段里程碑：**
1. **`B2_PAFPN_RT`（单次前向共享 `PAFPN` 特征 + 邻域条件空间可见性掩码）登记为 `REALTIME_PARETO_DOMINANT_3SEED_AND_TEST35_CODABENCH_CONFIRMED`：** 同冻结 `train40 YOLOX-X`（`DetA 82.595`）底座上，仅 `356K` 关联参数在 `val25` 3 种子达 **`59.607 ± 0.583 HOTA / 44.345 AssA / 59.716 IDF1 @ 19.40 FPS / 0.755 GiB`**（`+2.544` vs `B1_PAFPN_RT`、`+5.337` vs `B0_KALMAN_MATCHED`、`+5.061` vs `B0_OCSORT`），在官方 `DanceTrack test35` CodaBench 盲测（`seed 73`，用户回报，见 [阶段成果汇总](../milestones/dancetrack_test35_codabench_20261209.md)）取得 **`B0 56.60 → B1 60.00 → B2 61.80 HOTA`（`+5.20` vs `B0`、`+1.80` vs 等参 `B1`）**，且在同底座横评中全面优于 86M 外挂 `ViT-B/16`（`59.371 @ 16.62 FPS`）与 S28 18.6M 冻结 `MOTIP`（`58.969 @ 16.95 FPS`）。
2. **S28 冻结 `PAFPN + MOTIP v2` 正式登记为 `CLOSED_FROZEN_BACKBONE_OVERFIT`（停止冻结检测器接 MOTIP）：** [S28 报告](../../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md) 证实修复轨迹列对齐与 6 层辅助监督后 1 轮即收敛（`CE 0.2147 / 0.1847`, `top-1 93.7% / 95.4%`），但 18.6M 解码器在冻结 `PAFPN` 特征上于 10 轮后达 `99.5%–100%` 训练记忆过拟合，`val25` 最高仅 `BASE_V2 = 58.969 HOTA`（`3,264 IDSW`）、`OUR_V2 = 56.106`（`-2.862`，含质量缩放影响坐标编码及 `nb_th=0.55` 因素）。由此确立：冲击 `70+` 端到端天花板必须脱离冻结 `PAFPN`（转向全联合端到端主干、基础视频分割/表征模型或强多线索范式）。

**2026-12-09 · S27 复核归档（Part 1 `B2_PAFPN_RT` 3 种子与 `test35` `PASS` 封板；Part 2 定位列对齐与 100 步过短缺陷）与 S28 收官立项（`YOLOX-VDA-MOTIP v2` 轨迹列对齐探针，`DESIGN_READY_NOT_RUN`）：**
1. **`B2_PAFPN_RT`（单次前向共享 `PAFPN` 特征 + 邻域条件空间可见性掩码）正式升级为 `REALTIME_PARETO_DOMINANT_3SEED_CONFIRMED_TEST35_PACKAGED`：** S27（[报告](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md)）在冻结 `train40 YOLOX-X`（`DetA 82.595`）底座上确认 3 种子（`13/37/73`）均值 **`59.607 ± 0.583 HOTA / 44.345 ± 0.901 AssA / 59.716 ± 1.029 IDF1 @ 19.40 FPS / 0.755 GiB / 356K` 参数**（`seed 73 = 60.246 HOTA`），相对 `B1_PAFPN_RT (57.064)` 净增 `+2.544 HOTA / +3.587 AssA / -214.3 IDSW / -130.7 高交叠 IDSW`（`3/3` 全正，`17/0/8` 胜），相对 `B0_KALMAN_MATCHED (54.270)` 净增 `+5.337`，相对 `B0_OCSORT_USEBYTE (54.547)` 净增 `+5.061` 且高交叠 IDSW 差仅 `+14.3`；7 份官方 `test35`（`35` 段 / `38,551` 帧）CodaBench ZIP 核验就绪（`READY_NOT_SUBMITTED`）。
2. **S27 Part 2（100 步 CE `4.92 -> 3.97`）归因为 `TRAIN_COLUMN_ALIGNMENT_AND_SHORT_SMOKE_BUG`：** 代码审计 `scripts/s27_v2_train.py` 证实训练历史张量按每帧原始检测序拼接导致同列混杂不同舞者（违背 `TrajectoryModeling` 与 `OnlineV2` 的同轨列对齐契约），叠加关闭 6 层 `use_aux_loss`、单 clip 无 warmup 及 10 秒 100 步衰减过短。
3. **立项 S28（`s28_yolox_vda_motip_v2_aligned_20261209`，状态 `DESIGN_READY_NOT_RUN`）：** 见 **[S28 任务书](../a2a/S28_YOLOX_VDA_MOTIP_V2_ALIGNED_TASK.md)** 与 **[S28 协议](../../manifests/protocols/s28_yolox_vda_motip_v2_aligned_20261209.yaml)**。零检测重训复用 S26 冻结 `PAFPN` 缓存，对等修复列对齐、6 层 `use_aux_loss=True`、`G=4` 并行词槽重排与 warmup，经 1-epoch 收敛与在线代理硬门（`CE < 1.00`, `top-1 >= 75%`, `OnlineV2 640-frame proxy >= 40.0`）后运行 24 轮受控 `seed 13` 评测，作为冻结 `PAFPN + MOTIP v2` 的最终裁决轮。

**2026-12-09 · S26 复核归档（`B2_PAFPN_RT` 全面反超 `ViT-B/16`，`MOTIP v1` 定位接口缺失）与 S27 立项（零检测重训：`PAFPN_RT` 3 种子封板 + `test35` + `MOTIP v2` 修复探针，`DESIGN_READY_NOT_RUN`）：**
1. **`B2_PAFPN_RT`（单次前向共享 `PAFPN` 特征 + 邻域条件空间可见性掩码）升级为 `REALTIME_PARETO_DOMINANT_SEED13_PENDING_3SEED`：** 在 S26（[报告](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md)）同冻结 `train40 YOLOX-X`（静态 `DetA = 82.595`, `22.51 FPS`）底座上，`B2_PAFPN_RT`（`59.473 HOTA / 44.037 AssA / 59.268 IDF1 / 89.773 MOTA / 2,072 IDSW / 1,384 高交叠 IDSW / 19.40 FPS / 0.755 GiB / 356K 参数`）**全方位反超外挂 `ViT-B/16` 版 `B2_VIT_T40`**（`59.371 / 16.62 FPS / 1.064 GiB / 2,339 IDSW`），相对 `B1_PAFPN_RT` 净增 `+2.535 HOTA / +3.556 AssA / -186 高交叠 IDSW`，相对原生 `B0 (54.547)` 净增 `+4.926 HOTA / +6.371 AssA` 且高交叠 IDSW 仅 `+5`（仅单 `seed 13` 距 `60.0` 硬线差 `0.527` 形式记作未过门）。
2. **S26 `YOLOX-VDA-MOTIP v1`（`13.977/15.253 HOTA, 201,137 IDSW`）归因为 `IMPLEMENTATION_INTERFACE_DEFECT`（非路线证伪）：** 代码复核实锤 `s25_association.py` 未给 `IDDecoder` 注入归一化 2D 框坐标编码 `[cx/W, cy/H, w/W, h/H]`、未接上游 `TrajectoryModeling` 且将历史压成 `T=1` 稀疏 4 帧单步监督，致使交叉熵卡死 `2.02`；即便如此 `OUR` 仍凭邻域相对几何比 `BASE` 高 `+1.276 HOTA / 19/25 胜`。
3. **立项 S27（`s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209`，状态 `DESIGN_READY_NOT_RUN`）：** 见 **[S27 任务书](../a2a/S27_PAFPN_RT_MULTISEED_TEST35_AND_MOTIP_V2_TASK.md)** 与 **[S27 协议](../../manifests/protocols/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209.yaml)**。零检测重训复用 S26 冻结底座，同步执行：① `B2_PAFPN_RT` vs `B1_PAFPN_RT` `seeds 13/37/73` 确认（+ `B0_KALMAN_MATCHED`）及 7 份官方 `DanceTrack test35` CodaBench ZIP 打包；② 对等修复上述三项接口缺陷的 `YOLOX_MOTIP_BASE_V2` vs `YOLOX_VDA_MOTIP_OUR_V2` 单轮 `seed 13` 受控验证（带 Stage A `100-step CE < 1.20` 冒烟门与 GPU 1 真机测速）。

**2026-12-08 · S25 归档止损（`DETECTOR_GATE_NOT_MET`，备份 `PASS`）与 S26 立项（路线 B + `YOLOX-VDA-MOTIP` 融合，`DESIGN_READY_NOT_RUN`）：**
1. **S25 `DEIM D-FINE-L 640×640` 底座配置登记为 `STOPPED_AT_DETECTOR_GATE`：** `12` 轮 `train40`（`4.465h / 20.456 GPUh`）在 `val25` 静态 `DetA` 仅 `78.582 < 79.5`（`DEIM_OCSORT_BYTE = 52.294 HOTA, FN 30,678`，拥挤段因 `640×640` 压扁和缺 CrowdHuman 预训练漏检翻倍），按预设硬门及时停机未耗 Stage C 算力；Stage A0 二次备份两包（`719 MB` / `2.40 GB`）全部核验通过。[S25 报告](../../reports/feasibility/s25_deim_vda_motip_e2e_20261208/README.md)
2. **立项 S26（`s26_yolox_train40_realtime_and_motip_20261209`，状态 `DESIGN_READY_NOT_RUN`）：** 见 **[S26 任务书](../a2a/S26_YOLOX_TRAIN40_REALTIME_AND_MOTIP_TASK.md)** 与 **[S26 协议](../../manifests/protocols/s26_yolox_train40_realtime_and_motip_20261209.yaml)**。将已验证的 `S21 YOLOX-X (800×1440, MOT17+CrowdHuman 初始化)` 升级至完整 `DanceTrack train40`（零 `val25/test35` 重叠），同冻结检测底座下一次跑清 **分支 1（共享 `PAFPN` 实时 `B2`）**、**分支 2（复用 `s25_association.py` 的 `YOLOX-VDA-MOTIP` 端到端）** 与 **分支 3（满血 `train40 ViT-B/16` 上界）**，并实测物理 GPU 1 端到端 FPS 与峰值显存。

**2026-12-08 · 立项 S25（路线 A 第 1 轮：`DEIM-VDA-MOTIP` 端到端实时 SOTA 冲击 + Stage A0 二次备份，`DESIGN_READY_NOT_RUN`）：**
- 在 S21–S24 完成轻量 TbD 插件线全闭环后，结合 [S22 架构调研](../research/s22_arch_e2e_vit_dit_survey_20261207.md) 与开源仓库核查（`FDTA` 基于慢速 R50-DETR 且已有 SA、`MOTIP2` 未开源而 `DEIM` 已开源），立项 **[S25 任务书](../a2a/S25_DEIM_VDA_MOTIP_E2E_TASK.md)** 与 **[S25 协议](../../manifests/protocols/s25_deim_vda_motip_e2e_20261208.yaml)**：① Stage A0 纯 CPU 按 [备份清单](../backup_archive_plan_20261208.md) 打包 S21–S24 核心权重与 `test35` ZIP；② Stage B 在完整官方 `DanceTrack train40` 用 6 卡 DDP 精调 COCO 预训练 `DEIM (D-FINE-L)`（硬门 `val25 DetA >= 80.5`，止损 `< 79.5`）；③ Stage C 冻结 `DEIM` 检测器，等参配对训练 `E2E_BASE (DEIM-MOTIP)` vs `E2E_OUR (DEIM-VDA-MOTIP)`（单次前向编码特征 `7×7 RoIAlign` 接入 `B2` 邻域空间可见性掩码，零逐框 ViT 裁剪），评测完整 `val25` 指标与单卡真实 FPS/显存。严格遵守 1–2 轮止损并预留路线 B 作为组合后手。

**2026-12-08 · S24 已完成。** `STRICT_HIGH_EMIT` 通过预先规定的 val25 策略门，B2 对配对 B1 增加 2.845 HOTA、3.967 AssA，高交叠切换仍高于原生 OC-SORT。SportsMOT 迁移和域内复训对配对 B1 的总体 HOTA 均为三种子正增量，均值差为 +0.877 和 +0.742。域内排球 HOTA 为三种子负增量。证据支持共享 S21 检测器下的有限配对收益，公开 test35 分数仍待评测。[确认结果](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md) · [结论范围](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/CLAIMS_FROM_RESULTS.md)

**2026-12-08 · S23 确认归档（`dev8` 三种子与 `2×2` 消融成立，`val25` 配对通过）与 S24 立项：**
1. **`B2_VDA_MASK_ONLY` 机制主张正式升级为 `MECHANISM_CONFIRMED_VAL25_PAIRED_PASS`：** 在 S23（[报告](../../reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) / [复核](../s23_research_review_20261208.md)）完成三项验证：① `dev8` `seeds 13/37/73` 平均 `+2.532 HOTA / +3.056 AssA / -69.7 HO_IDSW`（3/3 正提升）；② `2×2` 正交消融确立主要增益源于邻域条件空间可见性掩码（单贡献 `+2.770 HOTA / +3.339 AssA / -91 HO_IDSW`），而仅在未掩码特征加质量记忆反而 `-0.670 HOTA`；③ 完整 `DanceTrack val25` 零调参评测对配对 `B1 +2.301 HOTA / +3.136 AssA / 18/25 胜出 / -98.7 HO_IDSW`（对 `B0 +4.268 HOTA / -430 缺口后切换`，唯一因输出覆盖率 `+4,608` 帧引起对 `B0 HO_IDSW +187` 暂记未过完整门）；`LONG` 扩展组（`46.341`）未过 `48.741` 门槛停在 Stage C。
2. **立项 S24（`s24_recal_test35_and_sportsmot_20261208`，状态 `DESIGN_READY_NOT_RUN`）：** 见 **[S24 任务书](../a2a/S24_RECAL_TEST35_AND_SPORTSMOT_TASK.md)** 与 **[S24 协议](../../manifests/protocols/s24_recal_test35_and_sportsmot_20261208.yaml)**。按“先 2 后 1”顺序执行：**Stage B** 零重训补充 `B0_KALMAN_MATCHED` 与 `RECAL_PENALIZED / STRICT_HIGH_EMIT` 收口 `val25` 覆盖与切换权衡；**Stage C** 生成完整 `DanceTrack test35` CodaBench 官方提交包；**Stage D** 在 `SportsMOT` 上同时跑 DanceTrack 零样本迁移与 `train45 → val45` 三种子同配方复训。

**2026-12-07 · S22b 复核裁决（`B2_VDA_MASK_ONLY` 全部过门晋级，正式弃用 `X_OUR_FULL` 偏移头）与 S23 确认协议立项：**
1. **`X_OUR_FULL`（预测边界框中心偏移 `shift_head` 分支）登记为 `REJECTED`（停止继续投入）：** S22b（[报告](../../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) / [边界](../../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/CLAIMS_FROM_RESULTS.md)）引入切贴合成遮挡与零偏移正则后，推理侧仍有 `48,262 / 82,239`（`58.7%`）检测框触发 `shift`，反使 `X_OUR_FULL (45.694)` 低于 `B2_VDA_MASK_ONLY (47.741)` `-2.047` HOTA 且高交叠 `IDSW` 多于 `B1`。后续版本冻结保留无偏移的 **`B2`** 路线。
2. **`B2_VDA_MASK_ONLY` 晋级为 `CANDIDATE_DEV8_SEED13_PROMOTED`：** 跨两套视觉底座均相对等参数 `B1` 净胜 `+3` 点以上 HOTA（S22 `PAFPN`: `+3.080`；S22b `ImageNet-1K ViT-B/16`: **`+3.168 HOTA / +3.885 AssA / +4.513 IDF1`、`7/8` 胜出、高交叠 `IDSW 1,000 -> 924`**，超过 `B0=43.168` `+4.572`）。暂保持待确认标签直至补充多种子、`2×2` 组件拆解及未触碰 `val25` 证据。
3. **立项 S23（`s23_b2_confirm_and_scale_20261208`，状态 `DESIGN_READY_NOT_RUN`）：** 见 **[S23 任务书](../a2a/S23_B2_CONFIRM_AND_SCALE_TASK.md)** 与 **[S23 协议](../../manifests/protocols/s23_b2_confirm_and_scale_20261208.yaml)**。在 10h 过夜多卡预算内一次完成：`seeds 13/37/73` 确认、`B2_MASK_POOL_UNIFORM_MEM` vs `B2_QMEM_ONLY_WHOLEBOX` 组件消融、`B1_LONG / B2_LONG`（`WIDTH=256, HIST=12, MAX_AGE=60`）尺度门槛，以及完整 `DanceTrack val25` 零调参盲测（严禁触碰 `test35`）。

**2026-12-07 · S19 结案退出（MOTIP 轨迹记忆包关闭）与 S20 路线一立项 + 路线二储备：**
1. **S16–S19 MOTIP 轨迹记忆包正式登记为 `REJECTED`（关闭当前变体，禁止再调超参重跑）：** S19 六轮充分收敛对照（[报告](../../reports/feasibility/s19_converged_warm_motip_20261205/README.md) / [审计](../../reports/feasibility/s19_converged_warm_motip_20261205/EXPERIMENT_AUDIT.md) `WARN`）显示 `M_BASE_CLEAN` 从 S18 3 轮的 `40.192` 追至 `48.421`（`+8.229`），`M_OUR_CLEAN` 仅 `47.347 -> 49.457`（`+2.110`），净差距缩至 **`+1.036 < 1.5` HOTA / `+1.310 < 2.0` AssA**（触发 `STOP_AT_FROZEN_NUMERIC_GATE`），且仍远低于 `T2_TH040 = 57.572`（受限 `R50-DETR` `DetA ~ 64` 底座）。同步暂停基于该包的 `Route A` 跟进。

**2026-12-07 · S22 复核归档（`PROMOTION_GATE_NOT_MET`，审计 `WARN`）与 S22b（方案 X 第 2 轮收官修复：`ImageNet-1K ViT-B/16` + 校准 `VDA`）立项：**
1. **S22 第 1 轮归档（[报告](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/README.md) / [审计](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/EXPERIMENT_AUDIT.md) `WARN` / [边界](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/CLAIMS_FROM_RESULTS.md)）：** 在 `S21` 洁净缓存上消耗 `1.216h / 3.607 GPUh`。因服务器按“缺乏 LVD-142M 图像级排除证据”拒掉 `DINOv2` 改用单类 `YOLOX PAFPN` 特征，且训练过拟合 `t-1` 真值框（`assoc=0.0012`）与 `row_null` 多类 logits 未校准直接拉垮简单序列（`0053` 从 `B1a 22` 次飙到 `B1 1,034` 次 IDSW）、无条件 `shift` 将 `0024` 从 `76.50` 拉崩至 `66.44`，完整组 `X_OUR_FULL (40.962)` 低于 `B1a (44.453)` 与 `B0 (43.168)`（仅高于 `B1` `+0.762`）；但在此环境下 **`B2_VDA_MASK_ONLY (43.281)` 仍相对等参数 `B1 (40.201)` 净胜 `+3.080 HOTA / +3.328 AssA`、`7/8` 胜出、减 `1,237` IDSW**。
2. **激活 S22b（方案 X 收官第 2 轮，状态 `NOT_SUPPORTED_BY_PROVENANCE` / `DESIGN_READY_NOT_RUN`）：** 见 **[S22b 任务书](../a2a/S22B_SCHEME_X_VIT_VDA_V2_TASK.md)** 与 **[S22b 协议](../../manifests/protocols/s22b_scheme_x_vit_vda_v2_20261207.yaml)**。直接针对 S22 四处硬伤做唯一一轮收官修复：① 使用 **2012 年 ILSVRC `ImageNet-1K` `vit_b_16`（早于 DanceTrack 10 年，时间线上 100% 零暴露可自证）** 6 卡并发抽取 `224×224` 框裁切 `7×7` token；② 训练改用变步长 `1..12`、框抖动、`cut-paste` 遮挡与 `L_shift_null`，打分改为 `train32` 留出尾部标定的 **几何 + 余弦 + 有界残差**；③ `shift` 严格仅在高遮挡/重叠门限内启用。若仍未过门则永久止损方案 X（禁止 `S22c`），立刻切往方案 Y 或 `CAMEL+2B/2A`。
3. **保留候补梯队：** 若方案 X 收官轮 S22b 未达门，按 [12-01 调研第八节](../research/mot_literature_datasets_methods_metrics_20261201.md#八2026-12-07-增补衔接-s20s21-后的架构级候选汇总方案-x--y--z) 快速切换：① 候补 1（强洁净关联基座 + 轻量 `2B/2A`）；② 候补 2（方案 Y：`DEIM / FDTA / LA-MOTR` 解耦端到端）；③ 候补 3（方案 Z：`1–2` 步 `Consistency/DiT`）。

**2026-12-07 · S21 洁净底座双臂过门（`FOUNDATION_GATE_MET`，审计 `PASS`）归档：**
- `bf16 (batch=24)` 6 卡完成双臂（`6.962h / 34.032 GPUh`）：`YOLOX_MOT17CH_TRAIN32_CLEAN` 在 `0.30` 达 `76.493`（拥挤 `69.974`、`7/8` 胜 S17 `+9.274`）、`0.60` 达 `75.711/68.665`，纯 COCO `YOLOX_COCO_EXT24_CLEAN` 在 `0.30` 也达 `75.261/68.167`（均过门）。选定 `MOT17CH` 组并已归档完整 `train32` 与 `dev8` 洁净缓存。

**2026-12-07 · S20 复核（历史基建记录）：** 纯 COCO 起步 `12` 轮 `train32`（`18.666 GPUh`）在 `0.30` 达 `DetA=72.953`（拥挤 `65.859`，`7/8` 胜出 S17 `67.219`），虽微弱未过门，已由 **S21** 升级达标。
- （注：原 S21 前路线二 `2A / 2B` 储备继续保留：`2B` 已吸收升级进上述 S22 方案 X，`2A` 跨缺口拓扑重锚定保留作正交备选。）

**2026-12-05 · S18 复核（3 Epoch 整包达门且审计干净，但基线疑似欠收敛）与 S19 6 Epoch 充分收敛立项。** S18（[报告](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/README.md) / [审计](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/EXPERIMENT_AUDIT.md) `WARN` 无 `FAIL`）移除空间查询混入后在 3 epoch 上实现 `HOTA 40.192 -> 47.347 (+7.154)`、`AssA +9.121`、`8/8` 全胜，且 `Route A` 个体冲突差异率达 `96.56% / 97.33%`。但 3 epoch 时 `M_BASE_CLEAN` 仅 `40.192`（尚远低于 MOTIP 10-epoch 正常区与 `T2_TH040 = 57.572`），仍不能排除“前期收敛加速”因素，故整包主张暂维持 **`PROVENANCE_INSUFFICIENT`**，正式立项 **[S19 任务书](../a2a/S19_CONVERGED_WARM_MOTIP_TASK.md)**（[协议](../../manifests/protocols/s19_converged_warm_motip_20261205.yaml)）开展 **`6 epochs`（`33,306` 步、`milestones=[4,5]`）** 对称充分收敛校验；若过门再转 `S20`（`Route A` + 组件消融 + 多 seed）。

**2026-12-04 · S17 复核归档与 S18 温启动纯净记忆对照立项。** S17（[报告](../../reports/baselines/s17_clean_detr_foundation_20261203/README.md) / [审计](../../reports/baselines/s17_clean_detr_foundation_20261203/EXPERIMENT_AUDIT.md) `WARN`）在无 `dev8` 重叠 `motion_train32` 跑满 20 epochs（`46.056 GPUh`），使 `dev8 DetA` 从 `55.893` 提至 `67.219`（`+11.326`，8/8 胜出；非拥挤五段均值 `82.407`，`0012` `74.860`），因极端密集 `0020`（`53.405`）与 `0044`（`49.943`）拖累整体均值未达 `72.000`，忠实归档为 `FOUNDATION_GATE_NOT_MET`。保留该判定与权重 `epoch20.pth`（SHA256 `8438540d...cd6e`）作为共享底座，正式立项 **[S18 任务书](../a2a/S18_CLEAN_WARM_MOTIP_MEMORY_TASK.md)**（[协议](../../manifests/protocols/s18_clean_warm_motip_memory_20261204.yaml)，状态仍 `NOT_SUPPORTED_BY_PROVENANCE`）：① 先补 5 分钟 `S17` 阈值敏感性扫描；② **彻底移除 `S16 c_v3` 未声明的 `unknown_features += mixture @ memory` 空间混入**并对齐训练槽位条款；③ 在温启动底座上纯净对比 `M_BASE_CLEAN` vs `M_OUR_CLEAN`（3 epochs），并附带 CPU `Route A` 差异率预检。

**2026-12-03 · S16 C v3 研究端复核（`AUDIT_FAIL` / 暂缓晋级）与 S17 检测底座立项。** S16 C v3 虽然五项增量指标达标（`41.553 -> 43.537` HOTA），但研究端核对源码与逐视频拆解后确认：① `M_OUR_TIER1` 状态仍为 `PROVENANCE_INSUFFICIENT`（训练时额外硬编码 `softmax(-distance/0.02)` 注入当前查询特征未写入协议且疑似在 `0012/0020` 拉跌 `AssA`/`HOTA`，同时协议文本与 MOTIP 原生 GT 槽位对齐边界冲突）；② `COCO-only` 起步仅反传 `4/30` 帧 DETR 3 epochs 使两臂 `DetA` 均滞留 ~64。正式立项 **[S17 任务书](../a2a/S17_CLEAN_DETR_FOUNDATION_TASK.md)**（[协议](../../manifests/protocols/s17_clean_detr_foundation_20261203.yaml)，基建先行，无新方法创新主张），先在严格无 `dev8` 重叠的 `motion_train32` 上建好共享 `Deformable-DETR` 检测底座后再推进 `S18`。

**2026-12-03 · S16 C v3 整包观察。** seed 13、train32 → dev8 的两臂比较五项数值达标。完整性复核发现训练历史由 GT 匹配的槽位组织，查询侧还使用了未明确冻结的运动加权融合。整包观察留档，预测输入机制与组件归因待研究端裁定，晋级暂缓。[闭环报告](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md) · [完整性审计](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/EXPERIMENT_AUDIT.md)

**2026-12-02 · S16 B2 离线交互探针。** 两个 FM 解算器均未通过相对 DET 的预设晋级门。本轮停止该采样分支，确定性对照保留作参照。结果覆盖 8 个开发视频的 9,216 个离线候选窗口，其中 4 个为自然断标。Stage C 双尺度记忆仍待独立检验。[B2 报告](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/b2/README.md)

**2026-12-02 · S16 GPU5 事故隔离、六卡 v2 修订与 Stage A 安全门：**
1. 事故前七卡 100-step Stage A 工程摸底在结束边界触发物理 GPU5 `PCIe Link Down / Card not present / Xid 79`，随后全节点 `Xid 154 / Node Reboot Required`；该 attempt 标记为 `INVALID_HARDWARE_CONTAMINATED_ENGINEERING_PROBE`，不构成科研结果，也不得用于训练配方投影。证据与边界见 [事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)。
2. S16 科学问题、两条主张、对照、数据边界和晋级门不变；资源方案修订为物理 GPU `1,2,3,4,6,7` 六卡对称 DDP，GPU0/GPU5 禁用。用户批准后，固定 UUID 白名单连续完成 10-step smoke、100-step 全微调和 100-step 冻结 DETR 工程门，三次新增内核 GPU 错误均为 `0`。全微调/冻结 100-step 分别 `166.995s / 160.613s`，均无法在原 10 epoch 双臂预算内完成，故按预写自适应分支锁定 Stage C 为冻结 DETR、两臂各 1 epoch。该工程门不支持任何 S16 创新主张，当前仍为 `NOT_SUPPORTED_BY_PROVENANCE`。

**2026-12-01 · S15 结案与 S16（MOTIP 可训练双尺度记忆 + 交互 DiT/FM 探针）立项：**
1. **S15（[报告](../../reports/feasibility/s15_motip_branch_evidence_v1/README.md) / [CLAIMS](../../reports/feasibility/s15_motip_branch_evidence_v1/CLAIMS_FROM_RESULTS.md)）登记为 `REJECTED`（仅限冻结权重有限双分支启发式）：** `MIX`（`72.152` HOTA）与 `PREFIX` `8/8` 逐字节相等（增量 `0.0`），全 `dev8` 仅触发 `26/592,042` 对、在 `0012/0020` 零干预（二者与 `0044` 合计占 `574/692` IDSW）、机理门 `0/0`，`STOP_CURRENT_METHOD`。
2. **S16 原始立项（历史 v1，执行已因硬件事故暂停，状态仍 `NOT_SUPPORTED_BY_PROVENANCE`）：** 详见 [S16 任务书](../a2a/S16_MOTIP_TRAINABLE_MEMORY_AND_DIT_PROBE_TASK.md) 与 [历史 v1 协议](../../manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261201.yaml)：① 首次将官方 MOTIP 锚定至完全未见过的 `DanceTrack val`（25 段）并量化 `newborn` 断片 vs 交叉互换结构；② 在 `gap=2..15` 多智能体遮挡缺口上严格比对 `FM_INTERACT`（DiT + Flow Matching）vs 等构 `DET_INTERACT`；③ 在无 `dev8` 重叠的 COCO 初始化上洁净比较 **`M_BASE_CLEAN` vs `M_OUR_TIER1`**。当前资源与执行状态以 2026-12-02 v2 为准。

**2026-11-30 · Route C（S15），待验。** 目标是在固定 MOTIP 上用屏蔽争议写入的共同历史核验两个候选分支。保留候选和独立分支记忆已有直接先例。仅当共同评分优于校准原生、普通双分支和共同历史单独评分且闭环门通过，才进入确认。[先例比较](../research/s15_motip_identity_hypotheses_20261130.md) · [任务](../a2a/S15_MOTIP_TASK.md)

**2026-11-30。** S13 校准后最优 N3 的 HOTA 57.519，未过 T2 和预设晋级门，当前 CAMEL 局部修补已关闭。S14 的已执行严格缺测实现中，train32 为 SINGLE/ACCUM4 均选择 0.10，dev8 两者均 0 swap、官方指标与 T2 相同且错误身份观测均为 18，全部门失败；但审计发现 80 次缺测终止中 79 次同一底层 ID 后续重现，偏离原任务的物理轨迹终止语义。故实现状态为 `STOP_CURRENT_METHOD`，主张状态为 **`INCONCLUSIVE_DUE_TO_EXECUTION_DEVIATION`**，不能登记为已证伪，也禁止同集直接修补重跑。证据见 [S14 报告](../../reports/feasibility/s14_online_id_recovery_v1/README.md)与[审计](../../reports/feasibility/s14_online_id_recovery_v1/EXPERIMENT_AUDIT.md)。下列记录按原日期保留。

更新日期：2026-11-28。本表是主张级别的单一事实源；报告文案不得超过本表状态。

> **项目终极定位与防陷入规则：** 本项目服务于**研究生毕业论文工作量（原创方法创新 + 权威全量基准稳定提点）**，参见 [AGENTS.md](../../AGENTS.md)。每条主张最多给 **1–2 轮决定性验证**，过门立即扩向多 seed（`13/37/73`）与官方 `val`/`test`，否则果断止损切换路线。

**2026-11-28 S12 复盘与 S13（标尺校正 + 缺检拒识 + 早锚双时间尺度抗污染记忆）登记：** S12（[权威报告](../../reports/feasibility/s12_camel_pairwise_edge_and_assignment_20261127/README.md)）在物理 GPU 1 完成全部 A–E 阶段（`8.871 GPUh`、`checks.json` 10/10 全通过）：
1. **已否定子项（登记为 `REJECTED` 仅限 S12 所测局部形式）：** 纯推理未标定 `B1/B2` @ `0.40`（`55.919 / 54.356` vs `T2_TH040 57.572`）、`M2` 额外 DOA 与同域自注意偏置（`-0.363` vs `M1`，`val/loss 0.2020 vs 0.1398`）及 `M3` 训练边际/未匹配全推低损失（`52.025`，损害 `val/sim_auroc 0.9933 -> 0.9877`）。
2. **部分正向但尚不足以替代基线的机制（`PROVENANCE_INSUFFICIENT`）：** `M1_C_KIN_EDGE`（`+146k` 参数）相对等条件更大容量节点对照 `M0_NODE_CAP_CTRL`（`+266k` 参数）净增 **`+2.854` HOTA / `+4.031` AssA / `+5.063` IDF1**（`val/loss` 降 `-36.3%` 至 `0.1398`、`onset_cross` 降 `-36.2%` 至 `95` 例、`2-cycle` 降 `34 -> 20`）；但总体 `57.033` 仍落后 `T2_TH040`（`57.572`）`-0.539` HOTA，并暴露两项关键发现：**① 标尺漂移盲区**（`delta_s` 将 `val/computed_sim_threshold` 推升至 `0.6869`，导致 `0.40/0.50` 严重偏低且 `M1+B1` 零拒识）；**② 缺检误抓与长尾级联**（残余 `95` onset 中 **`60.0%` (`57/95`) 真目标框缺检**，`post_switch_cross` 反增至 `40,570` 帧，`dancetrack0024` 仅 6 IDSW 即跌 `-8.22` 而 `M1+B1` 可立即恢复至 `94.292`）。
3. **S13 整合立项（`DESIGN_READY_RUNTIME_LOCK_PENDING` / `NOT_RUN`，状态 `NOT_SUPPORTED_BY_PROVENANCE`）：** 起草 [S13 任务书](../a2a/S13_CAMEL_CALIBRATION_AND_DUAL_MEMORY_TASK.md) 与 [S13 协议](../../manifests/protocols/s13_camel_calibration_and_dual_memory_20261128.yaml)，先以极低成本（`<= 0.7 GPUh`）在已有 `M1` 上做 `0.55–0.68` 标尺校准扫阈及 `M1+B1` 同步 Dustbin 校准与 `0024/0053` 错例解剖（矫正 S12 盲区），随后做收敛型 3 臂消融：**`N1` 标尺零锚定 `C'` → `N2` 遮挡删帧抗误抓监督 → `N3` 早锚双时间尺度自纠偏记忆（Anchor-Recent Dual Memory + 近期污染注入训练）**。设定**硬晋级门**：若在 `dev8` 上稳定突破 `>= 59.1 HOTA`（`>= +1.5 HOTA` & `+2.0 AssA` vs `T2_TH040`）则直接升至 multi-seed `13/37/73` + 官方完整 `val`/`test` 确认；否则果断停掉当前局部关联线，切换至“在线轨迹级交叉后重锚定（Route B）”或更高 SOTA 基线（Route C，如 MOTIP/可见性遮挡新范式）。

**2026-11-27 S11 复盘与 S12（`C' + A'`）立项登记：** S11（[权威报告](../../reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/README.md)）已完成全部 A–E 阶段并确认 **Situation 2**：① `T2_TH040`（`0.40`）将 `T_TWOSTAGE` 标定基线提升至 **`57.572` HOTA / `40.845` AssA / `60.117` IDF1 / `832` IDSW / `4,642` FN**；② `149` 例真实 onset 解剖揭示 `74.5%` 为 `gap==1`、`89.9%` 伴 `IoU>=0.30`、`63.1%`（`94/149`）真目标框缺检却误抓重叠邻框、`74.5%` 双向 `margin < 0.10`（`-margin` 离线 AUROC `0.9432`）、`22.8%`（`34/149`）为 `2-cycle` 互换，且 `anchor_reid_dist` 在 `31,791` 帧后切换尾段获 `0.7062` AUROC；③ 纯写库侧门控 `G1–G4`（`43.380–48.686` HOTA）均因拥挤区 `~42%` 误拒写致 `FN` 飙升（`8,055–9,759`）而全部劣于 `T_TWOSTAGE_TH050`（`54.443`）与 `T2_TH040`（`57.572`），对应纯写库端门控分支登记为 `REJECTED`。研究端已冻结 [S12 任务书](../a2a/S12_CAMEL_PAIRWISE_EDGE_AND_ASSIGNMENT_TASK.md) 与 [S12 协议](../../manifests/protocols/s12_camel_pairwise_edge_and_assignment_20261127.yaml)（`DESIGN_READY_RUNTIME_LOCK_PENDING` / `NOT_RUN`），在同初始化（S09 C1 TE）及单节点容量对照（`M0`）与零重训分配对照（`B1/B2`）约束下检验 **`C'`（GAFFE 成对运动外推残差 + DOA 式方向遮挡/前后序边偏置）** 与 **`A'`（双向竞争边际/未匹配防误抓训练损失与分配解歧）**；两项主张当前状态为 `NOT_SUPPORTED_BY_PROVENANCE`，且显式保留不与 [DOA-SORT](https://arxiv.org/abs/2609.22706)、[HyperSSM](https://arxiv.org/abs/2604.12665)、[VLA-ReID](https://arxiv.org/abs/2607.17157)、[C-TWiX](https://arxiv.org/abs/2403.08018)、[SLAck](https://arxiv.org/abs/2409.11235)、[HDST-GNN](https://arxiv.org/abs/2606.05587)、[MM-Tracker](https://arxiv.org/abs/2407.10485) 混淆的首创边界。

**2026-11-27 S10 复盘与 S11 登记：** S10（[权威报告](../../reports/feasibility/s10_camel_anticontamination_20261127/README.md)）已完成并证伪当前 `B'_takeover`（`C2` HOTA `48.210`）与 `B'_consistency_gate`（`C3` HOTA `49.781`、真实跨 ID 写入全局 AUROC `0.5002`）局部滑窗合成接管假设（状态更新为 `REJECTED` 仅限该局部合成接管机制，不扩展 multi-seed）；同时 Stage B `D2_SKIP_ONLY`（`gt_injected_on_miss=0`）证实纯拒写脏特征写入存在 `+9.338` HOTA（`+13.236` AssA，`54.443 -> 63.781`）真实空间，且 Stage D 揭示 `31,791/31,940` 跨 ID 污染源于 `149` 例首次切换 onset（模型原生 `1-sim` 对其达 `0.8512` AUROC）。研究端已下发零重训过渡任务 [S11 任务书](../a2a/S11_CAMEL_ONSET_AND_CONFLICT_GATE_TASK.md)（[协议](../../manifests/protocols/s11_camel_onset_and_conflict_gate_20261127.yaml)，已由 S11 执行完毕）。

**2026-11-27 S09 复盘与 S10 候选登记：** 审阅 S09 (`f8c6dc3`) 后确认：① 阈值 `0.1→0.50` 仅将 `T_SCRATCH` AssA 提至 `37.900`；② 两阶段 TE 预训练将 `T_TWOSTAGE_TH050` IDSW 减半（`1333→786`）但 AssA 仍为 `36.704`；③ D2 `v3`（AssA `80.063`）同时包含“阻止 1,108 异主 + 1,319 FP 写入”与 `else:` 分支“GT 强制补写漏配帧（≥1,247 次）”。已制定 [S10 任务](../a2a/S10_CAMEL_ANTICONTAMINATION_TASK.md) 与 [2026-11-27 复盘](../research_status_review_20261127.md)，通过 `D2_SKIP_ONLY`、`C0_SIMPLE_WRITE_GATE`（`0.60/0.65`）、`C1_MATCHED_IID_SWAP`（配平交换率）严格检验 `B'_takeover`（`C2`）与 `B'_consistency_gate`（`C3`）。当前状态仍为 `NOT_SUPPORTED_BY_PROVENANCE`（未执行，不得宣称 S10 机制成立或否定）。

**2026-11-26 S08 复盘与 S10 候选更新：** 基于 S08 `d662023` 闭环结果与最新联网文献窄查重（见 [2026-11-26 复盘](../research_status_review_20261126.md)），整理三个待 S09 实证裁决的 S10 候选方向：`A'`（训练目标-全局二分分配边际对齐与动态拒识边界，须区分 [SLAck](https://arxiv.org/abs/2409.11235)、[HDST-GNN](https://arxiv.org/abs/2606.05587)、[MM-Tracker](https://arxiv.org/abs/2407.10485)）、`B'`（抗闭环自相关污染训练与一致性去污，受限于 [MOTIP2](https://arxiv.org/abs/2610.10391)、[MOTRv3](https://arxiv.org/abs/2305.14298)、[HMP](https://www.mdpi.com/2079-9292/15/11/2357)、[TCEI](https://arxiv.org/abs/2603.21629) 高重合，仅在 S09-D2 证实历史污染主导时启动）、`C'`（CAMELTrack GAFFE 显式成对运动学残差与方向性遮挡边偏置，桥接 [DOA-SORT](https://arxiv.org/abs/2609.22706)/[HyperSSM](https://arxiv.org/abs/2604.12665) 与多线索 Transformer）。三者当前均处于未实验、未立项状态（`NOT_SUPPORTED_BY_PROVENANCE`），待 [S09 任务](../a2a/S09_CAMEL_CALIBRATION_AND_ATTRIBUTION_TASK.md) 标定与归因后单选其一。

**2026-11-25 S07 更新：** [补充体检复盘](../research_status_review_20261125.md)确认同 epoch Context 有固定样本回归优势，但开发动作一致率未超过 always-M，结果后动作类型均值对照的 MSE 更低。保留原 S06 单 seed 闭环数值，不升级 V1/V2，不把 22 个分量中的一例差异解释为显著否定所有上下文/风险方法。当前稀疏分歧双头选择器建议结束；下一研究平台优先成熟学习关联基线，具体创新主张尚待确定。C1–C5 与其他停止判定不变。

**2026-11-24 证据更新：** S05/S06 已完成，见 [最新复盘](../research_status_review_20261124.md)。S06 当前 Context-risk 冻结门 2/8，通过数不足，按协议停止；V2 的当前实现没有得到支持，不等于所有风险建模被否定。Context 无额外风险对 M/V 有单 seed 的描述性官方汇总收益，但对 V 为 2 胜/2 负/4 平，且 Local/Context 选中 epoch5/30、有效容量不匹配、Local 本身也使用竞争 margin；尚不足确认 V1 的机制。V1/V2 状态继续为 `NOT_SUPPORTED_BY_PROVENANCE`（主张所需证据不足，并非没有任何真实结果）。不升级 C1–C5 或恢复旧停止路线。下列 11 月 23 日文字是候选登记时的历史记录。

## 2026-11-23 视觉决策候选（尚未运行）

S01 支持固定深度 EMA 基线在复用开发集上的收益；S03/S04 不支持继续当前错配后冻结记忆机制。既有 C1–C5 与 R1 停止判定不变。新候选来自 [S05/S06 建议](../a2a/NEXT_ROUND_20261123.md)，不是原 R1 结果升级。

| ID | 待验主张 | 最近先例与风险 | 必须的证据 | 状态 |
|---|---|---|---|---|
| V1 | 同一合法候选集合中，竞争上下文比只看动作自身的局部线索更能改善自然闭环关联 | CAMELTrack 已有目标间关系和多线索学习；Deep OC-SORT/DeconfuseTrack 已涉及自适应线索与混淆处理；高重合 | Context 对 Local、固定 M/V、近邻学习基线；冻结输入与预算，完整序列/多 seed，排除候选集变化 | `NOT_SUPPORTED_BY_PROVENANCE` |
| V2 | 对完整匹配分量显式预测损伤并保留不干预，可改善新增正确与破坏原正确的权衡 | 与本项目 R1、既有关联决策/保守选择思路重合；不能宣称风险建模首次 | 相同 checkpoint 的风险/无额外风险代价对照、所有受影响身份与全序列指标，跨视频和种子复核 | `NOT_SUPPORTED_BY_PROVENANCE` |

新颖性边界：仅做定向先例复查，未完成方法级排重；“上下文关联网络”本身不能成为新贡献。候选架构、损失或停止门在实现前修改须修订协议，不得事后选择性报告。2026-11-23 未运行 S05/S06，没有新方法结果。

## 历史主张与阶段记录

本日阶段复盘补充：P1 确定性模型已通过三 seed 离线开发门，但历史由 GT 对齐，且 gap16–31 IoU 退化。该证据支持自然闭环尝试，不涉及分布相对确定性的优势，也不支持 FM 或关联监督的必要性，故 C1–C5 状态不变。执行顺序见 [阶段复盘](../experiment_review_20261112.md)；C4 的 `dominance verdict=no` 表示未建立主导性，不能解释为已证明运动因素无效。

2026-11-13 补充：P1 三 seed 在自然闭环冻结门得到 `NO_GO`，平均 HOTA/AssA 同时低于 B0 和恒速对照，且每个 seed 的恢复减损伤均为负。离线预测改善没有转化为稳健身份关联；恒速虽为最强对照，仍损伤 20/81 成功事件。该结果不支持升级 C1–C5，也不授权 Gaussian、MDN 或 FM。下一步只允许一次有界机制诊断及至多一个由诊断明确支持的确定性修正。

同日机制诊断补充：831 个固定事件的同 B0 状态比较中，learned 相对恒速的注册几何/中心误差/门控/即时匹配劣势全部未触发，且单步聚合反而更优；这没有解释真实闭环中 learned 更差的原因，也不证明反馈/history/lifecycle 机制。按预先冻结的资源规则，当前 learned-motion 分支停止，获准修正数为 0。C1–C5 继续不升级，Gaussian、MDN、FM 与 official val 均不获授权。

## 状态定义

2026-11-13 新候选登记（不是 C1–C5 升级）：R1“同状态成对短程回放监督的关联改动收益/损伤选择”，当时状态为 `NOT_SUPPORTED_BY_PROVENANCE`，当时只有 [研究路线建议](../research_route_proposal_20261113.md)。最近先例包括 Learning to Track、MARLMOT、DeconfuseTrack、Sentinel；宽泛的决策学习/置信度门控存在高重合风险，拟采用的动作和监督组合尚未完成新颖性认证。R1 不恢复已停止的 P1 或授权 FM 训练。

2026-11-18 R1 更新：阶段 A 的动作和短程代理标签工程验收通过；阶段 B 在 24 段 fit、8 段训练内留出比较未来标签线性选择器、即时标签选择器、简单 IoU 规则与随机对照。预定阶段 C 门槛 `FAIL`：未来选择器在 83 次固定覆盖动作上的净身份正确帧差 +168，简单 IoU 规则 +239；逐视频仅 1/8 严格胜出。审计为同系列临时 `WARN`，未发现改变门槛判定的错误。**当前线性选择器路线按注册停止规则结束**；不能把“未来监督优于即时监督/随机”提升为“未来监督优于强简单规则或改善自然闭环”。R1 的广义研究问题未被普遍否定，但本轮没有可升级的主张。证据见 [阶段 B 报告](../r1_stage_b_report_20261118.md)与[完整性审阅](../audits/r1_stage_b_20261118/EXPERIMENT_AUDIT.md)。C1–C5 状态不变。

- `ALIGNED`：表述与已核验文献或项目证据一致。
- `OVERSTATED`：有一定证据，但表述超过证据边界。
- `NOT_SUPPORTED_BY_PROVENANCE`：尚无真实实验或可核验来源支持，不得当作结论。
- `PROVENANCE_INSUFFICIENT`：有结果线索，但配置、数据、代码或评测记录不完整。
- `REJECTED`：已被文献或实验明确否定，不再作为项目主张。

## 台账

| ID | 待审主张 | 创新重合风险 | 最近先例 | 必须的项目证据 | 对应实验 | 当前状态 |
|---|---|---|---|---|---|---|
| C0 | 未检出与“真实候选集关联损失经 CFM 实际采样链改变运动生成器＋匹配 stop-gradient/joint/直接分类对照”完全相同的工作 | 高；只是“未检出” | DiffuTrack、DMMTracker、Constraint-Aware FM | 方法定稿后再做窄检索；不得改写为绝对首创 | 无 | `ALIGNED` |
| C1 | 运动分布比同编码器确定性回归更能改善自然缺失后的闭环关联 | 中；概率运动 MOT 已有 | TrajE、DiffMOT、DiffuTrack | 自然视频、固定检测、配对输入、多视频/种子的 AssA/HOTA/恢复差异 | G3 P1–P4；G4 motion | `NOT_SUPPORTED_BY_PROVENANCE` |
| C2 | 关联监督必须改变生成器才能获得额外闭环收益 | 高；身份导向运动和下游导向 FM 已有 | DMMTracker、Constraint-Aware FM | joint 相对 detach/motion 的稳定配对改善；覆盖/能量分数与延迟不产生无法解释的恶化 | G4 joint/detach/direct classifier | `NOT_SUPPORTED_BY_PROVENANCE` |
| C3 | FM 相对 Gaussian/MDN 在同延迟或同训练预算下有额外价值 | 高；FM 不自动优于轻量分布 | TrajE、MoFlow、TrajFlow、DiffMOT | 同历史编码、同数据暴露、同调参预算和延迟曲线；闭环而非只有 oracle | G3 P2/P3/P4；K/S 切片 | `NOT_SUPPORTED_BY_PROVENANCE` |
| C4 | 当前主要错误来自运动分布不足，而不是观测偏移、检测缺失或历史 ID 污染 | 高；已有直接竞争解释 | OA-SORT、DOA-SORT | D1/D2/D3 分开诊断，自然失败/成功事件对照，影响范围和不明确映射单列 | G2 D1--D5 已完成；D4 无恢复，D5 为构造性压力测试；dominance verdict=`no` | `NOT_SUPPORTED_BY_PROVENANCE` |
| C5 | 当前最有可辩护性的贡献是梯度路径与因果式对照，不是“FM 用于 MOT” | 中；取决于后续窄检索和实验 | DiffuTrack、DMMTracker、Constraint-Aware FM | C0 继续成立，且 C2 获得支持；若 C2 失败则收缩到评价/负结果 | G4 完整机制对照 | `NOT_SUPPORTED_BY_PROVENANCE` |

## 升级与降级规则

1. 计划中的实验不是 provenance；只有可复查的完整 run 才是。
2. C1–C5 任一主张准备升级时，先填写决策记录，列出最强负结果、方差和未解释异常。
3. 发现完全先例时，C0 立即降级为 `OVERSTATED` 或 `REJECTED`，C5 同步重新评估。
4. MDN 与 FM 相当、直接分类器更好、只有人工缺失改善或只有 oracle 改善，都必须保留并触发主张收缩。
