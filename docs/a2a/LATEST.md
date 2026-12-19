# Latest Experiment Handoff

## 当前 · 2026-12-19 · S53 v1 低分观测的运动与外观更新 · 待用户下发

[正式任务书](S53_STATE_UPDATE_TASK.md) · [正式协议](../../manifests/protocols/s53_state_update_v1_20261219.yaml) · [学生网络](../../scripts/s53_student.py) · [公式与判门](../../scripts/s53_design.py) · [CPU 检查](../../scripts/s53_check_handoff.py) · [研究依据](../research/after_s52_20261219.md)

用户下发后从任务书第 2 节开始。服务器实现独立运行入口并锁定命令。从 A 工程验收自动推进至 B 四分支教师与三组学生训练 → C 两策略 30 组闭环 → D 一次 CPU 评分 → R 回传即停。B 空事件或 32 帧标签全零直接回传。只复用 S52 r3 D 的 BASE_s73，禁止使用 train40 关联权重。仅 dev8，不启动第二轮。

预算自首次领取起 8 小时、24 GPUh、新增 30 GiB，末 30 分钟留给报告。物理 0/5 禁用且禁止探测，按允许 UUID 定向验卡。等义兼容修复在总预算内自行完成，保留失败与恢复依赖。测速等辅助项不阻断评分，科学条件和安全边界见任务书第 7 节。

设计已冻结。仅有 CPU 合成与仓库校验，尚无运行锁、真实训练或权威成绩。预定报告目录 `reports/feasibility/s53_state_update_v1_20261219/`。S52 已结案，所有草案均非执行入口。

## 历史 · 2026-12-19 · S52 v1.1 邻框取值与跨策略复核 · `COMPLETED`（`D` 关闭新设计，`P` 双策略复核通过）

[权威回传](../../reports/feasibility/s52_neighbor_value_v1_1_20261219/README.md) · [运行清单](../../reports/feasibility/s52_neighbor_value_v1_1_20261219/run_manifest.json) · [冻结门](../../reports/feasibility/s52_neighbor_value_v1_1_20261219/evidence/gates.csv) · [配对摘要](../../reports/feasibility/s52_neighbor_value_v1_1_20261219/evidence/paired_summary.csv) · [v1.1 任务书](S52_NEIGHBOR_VALUE_V1_1.md) · [v1.1 协议](../../manifests/protocols/s52_neighbor_value_v1_1_20261219.yaml)

`s52_v11_r4` 在服务器 `tmux` 完成 `A0 → A1 → D(复用 r3 拟合/标定/推理 + 4 组测速 + TrackEval) → P → V → R`。完成 `12` 次拟合（6 次复用于 `r3` + 6 次新 `P` 拟合）、`24` 组 `AUTO` 标定、`40/70` 总体与 `626/1376` 逐视频正式分数（`metric_export_max_abs_error = 0.0`、`artifacts.json` `35/35` 文件 SHA-256 验证通过，本地独立复算 `s52_design.evaluate` 逐项精确吻合）。`v1.1` 耗时 `120.6 min`、`7.903 GPUh`（含 `r3` 复用前序 `6.242 GPUh` 合计 `14.145 GPUh`），物理卡 `0/5` 零探测、零硬件故障。

- **Stage D (`dev8`) · `{'reference': 'HYBRID', 'passed': False}` → `F = NOT_RUN / GATE_STOP`：** `V_OUT/HYBRID/AUTO` 为 `57.837 HOTA`（AssA `39.644`、IDF1 `57.283`、IDSW `568`），低于同轮 `BASE/HYBRID/AUTO`（`59.190`、AssA `41.415`、IDSW `601`）及 `KV_OUT`（`58.852`）、`V_ROT`（`58.214`）；`FIXED` 下亦负向（`ΔHOTA = -1.766`）。按框几何裁剪邻框 `V` 值的提案在 `D` 按门关闭，未启动 `F`。 [测速记录](../../reports/feasibility/s52_neighbor_value_v1_1_20261219/evidence/speed_profile.json)
- **Stage P (`val25`, 独立三种子) · `{'PLAIN': True, 'HYBRID': True}`：** 同轮 `BASE`（K=3）相对 `K0` 在 `PLAIN/AUTO` 下三种子均值 `+2.103 HOTA`、`+2.960 AssA`、`+2.517 IDF1`（3/3 双正，18/25 段胜，固定 `BASE` 阈值同为 `+2.103 / +2.960`）；在 `HYBRID/AUTO` 下均值 `+0.991 HOTA`、`+1.528 AssA`、`+1.245 IDF1`（2/3 双正，14/25 段胜，固定 `BASE` 阈值 `+0.908 / +1.333`）。两套策略 `10/10` 项冻结门全部通过，支持“邻框（K=3 相对 K=0）增量在 `PLAIN` 与 `HYBRID` 两套策略下均成立”（注：`val25` 已反复开发、三种子仅作描述）。 [诊断](../../reports/feasibility/s52_neighbor_value_v1_1_20261219/diagnostics.json) · [案例](../../reports/feasibility/s52_neighbor_value_v1_1_20261219/cases.jsonl)

**研究复核完成**　[核验与结论](../research/s52_review_20261219.md) · [含固定标定的逐种子差值](../research/s52_paired_20261219.csv)。服务器原始评分与导出 5,994 个值一致。PLAIN 与 S51 同种子完全复现，HYBRID 种子 73 两项负向。D 关闭、F 按门跳过、P 接受。下一步由论文主笔保留 PLAIN 主表，附录补 HYBRID 两种标定及逐种子差异。路径讨论稿未下发，服务器无待执行任务。

## 历史 · 2026-12-19 · S52 v1 邻框取值与跨策略复核 · `FAILED / INCONCLUSIVE`（止于 Stage D 测速，已由 v1.1 接续）

[停机报告](../../reports/feasibility/s52_neighbor_value_v1_20261218/README.md) · [运行清单](../../reports/feasibility/s52_neighbor_value_v1_20261218/run_manifest.json) · [正式任务书](S52_NEIGHBOR_VALUE_TASK.md) · [冻结设计](../../manifests/protocols/s52_neighbor_value_v1_20261218.yaml) · [拟合汇总](../../reports/feasibility/s52_neighbor_value_v1_20261218/evidence/fit_summary.csv)

通过 SSH 在 `mot-gpu` 拉取 `51bc601` 后执行至 `r3`（`r0`/`r1` 止于 A0，0 GPUh；`r2` 止于 A1 空张量对拍，0.001 GPUh；`3/3` 兼容修复额度已用尽）。`r3` 在 `tmux` 会话 `s52_r3` 内通过 `A0`（65 份缓存、零 GT）与 `A1`（GPU 1 全部对拍、7×12 步梯度并集与 `32.50 GPUh` / `400.1 min` 投影），并在允许物理卡 `1,2,3,4,6,7` 上完成 **Stage D 全部 6 组 6 轮拟合（33,366 步/组）、12 组标定（324 候选）及 22 组 `dev8` 盲态推理（176 段 + 200 帧截断）**，累计 `6.242 GPUh`、`76.0 min`，`dev8` 与 `val25` GT 均为 0 读取。

于 `01:21:07+08:00` 在 GPU 1 `d_prof_BASE_PLAIN`（`dancetrack0012` 第 603 帧）因 `s52_online.py` 对实时 `StageBDetector`（PyTorch 2.6.0）与 S26 缓存（PyTorch 2.5）设置 `np.allclose(..., atol=1e-4, rtol=1e-4)` 停机（CPU 复核第 603 帧第 0 框 `y2` 差 `0.26 px`，相对差 `3.0e-4`）。`Stage R` 已导出 22 份报告文件并逐一核验 `artifacts.json` SHA-256；`0/70` 总体与 `0/1376` 逐视频均为 `NOT_RUN`。物理卡 0/5 零探测。

**研究复核 · 2026-12-19**　已在服务器只读校验 6 份末轮权重及步日志、12 份标定与 22 组推理回执。176 对轨迹及账本哈希一致，166,430 帧次重建 1,692,245 行逐段多重集完全一致。未见正式 D 盲锁和评分文件。仅能判定产物可供复用。详见[复核记录](../progress_log.md#s52-r3-review)。

**下一步**　由用户在执行端安排 v1.1 工程续跑，先记录新版本、尝试 ID、修复和时间预算，保留 r0..r3 与原报告。修复测速、D 判定路径和 V 目录冲突，通过合成测试后重新验哈希、生成 D 盲锁，按原科学门继续。原 v1 的 3 次修复额度已用完，原窗口截止 12:05:07 +08:00，不能自动顺延。本次研究复核未启动续跑。

## 历史 · 2026-12-18 · S51 v1.2 VisRoute 邻框消融 · `COMPLETED / NEIGHBOR_INCREMENT_SUPPORTED`

[权威回传](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/README.md) · [服务器任务书](S51_B2_PAPER_ABLATION_V12.md) · [冻结协议](../../manifests/protocols/s51_b2_paper_ablation_v1_2_20261218.yaml)

完成 7/7 拟合、189/189 标定、175 段学习臂和 50 段公开基线盲态推理。`r5` 重验 A0、A1 后复用 `r4` 的封存 B 产物，保留两个兼容失败现场，只执行一次正式 TrackEval。9 个总体、225 行逐序列结果与 CLEAR 核对一致，累计 7.668 GPUh。 [运行清单](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/run_manifest.json)

复用 DanceTrack val25 上，K=3 相对 K=0 三种子均值 +2.103 HOTA、+2.960 AssA、+2.517 IDF1，双正 3/3，邻框整体增量过冻结门。四配置均值排序保持，逐种子仅 2/3，HOTA 描述性交互均值 −0.559。VisRoute 为 59.607 HOTA，同检测流的 ByteTrack 为 49.183、原生 OC-SORT 为 55.263，VisRoute 原始 IDSW 高于两者。完整性审阅 `WARN` 主要涉及历史 K=3 锚点和报告导出留档。研究端下一步回填表 1、表 4，保留均值和逐种子差异，移除正向交互表述并归档。 [冻结门](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/evidence/gates.csv) · [完整性审阅](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/CLAIMS_FROM_RESULTS.md)

**研究端复核 · a1f4125**　[独立复算与论文边界](../research/s51_review_20261218.md) · [六项对比](../research/s51_contrasts_20261218.csv)。服务器原始评分表 4,680 个数值与导出一致，三对最终标定参数相同。接受邻框增量，保留完整性 WARN，S51 实验归档。下一步由论文主笔更新双语表 4、表 1 和论述，区分邻框收益、四配置交互与默认基线的原始切换代价。无新服务器任务。

## 历史 · 2026-12-18 · S51 v1.1 VisRoute / B2 小论文审稿闭环补证 · `FAILED / INCONCLUSIVE`

[服务器回传](../../reports/feasibility/s51_b2_paper_ablation_v1_20261218/README.md) · [服务器任务书](S51_B2_PAPER_ABLATION_TASK.md) · [冻结协议](../../manifests/protocols/s51_b2_paper_ablation_v1_20261218.yaml)

服务器同步 `3e2efd1`。A0 的 23 项静态锁通过。两次兼容修复处理了两份 S34 锚点表的工作区换行和 S26、S34 的原有离线依赖路径。`r2` 在运行期资产锁 JSON 导出时停止，原因是 `numpy.int64` 序列化失败。协议修复额度已用完，运行期资产锁未落盘。 [运行清单](../../reports/feasibility/s51_b2_paper_ablation_v1_20261218/run_manifest.json)

A1–D 未运行，0 GPUh，0/7 次学习拟合、0/189 次标定、0/225 段新闭环和 0/9 组 TrackEval。停机后的独立 CPU 验证确认 65 份实际缓存和 11 个历史锚点的资产锁可成功导出和读回。用户指定本次止于导出验证，未新增正式尝试。 [导出验证](../../reports/feasibility/s51_b2_paper_ablation_v1_20261218/evidence/exporter_validation/engineering_validation.json) · [完整性审阅](../../reports/feasibility/s51_b2_paper_ablation_v1_20261218/EXPERIMENT_AUDIT.md)

**研究端复核 · 5ca7253**　维持 FAILED / INCONCLUSIVE。核对 20 份报告文件、9 份服务器凭据和 234 项 NOT_RUN。三项论文判据均无新增评分。在服务器 CPU 复现旧版 A1 的 torch.arange 参数错误，已在 v1.2 修正。[复核记录](../progress_log.md)

## 历史 · 2026-12-18 · S50 局部身份来源监督 v1 · `COMPLETED / STOP`

[权威回传](../../reports/feasibility/s50_source_v1_20261218/README.md) · [服务器任务书](S50_SOURCE_TASK.md) · [冻结协议](../../manifests/protocols/s50_source_v1_20261218.yaml)

A0、A1、B、C、D 均完成。六次拟合各 33,366 步，189 次标定、64 个闭环和一次正式评分覆盖齐全。`r1` 使用两项兼容额度复用 `r0` 的权重、配置和预测，评分前复验 151 项盲态文件。使用 6.319 GPUh。 [运行清单](../../reports/feasibility/s50_source_v1_20261218/run_manifest.json)

HYBRID 为同预算最高参照，59.190 HOTA。FULL 为 56.141 HOTA、37.715 AssA、55.460 IDF1，对 HYBRID 分别差 −3.049、−3.700、−1.858 点。五个新头均未过系统门，裁决 `STOP`。只读审阅 `WARN`，已补齐跨臂病例上下文等报告项。范围为单种子复用开发集。研究端复核完成，接受 STOP，当前无待执行实验。 [冻结判门](../../reports/feasibility/s50_source_v1_20261218/evidence/gates.csv) · [完整性审阅](../../reports/feasibility/s50_source_v1_20261218/EXPERIMENT_AUDIT.md)

[研究复核](../research/s50_review_20261218.md) · [六组配对差值](../research/s50_paired_review_20261218.csv)。FULL 同权重同标定开启来源打分后 HOTA 下降 0.794 点，逐段仅胜 1/8。FULL_OFF 比 B2 高 2.029 点但标定不同，仅作线索。下一步研究端复核 VisRoute 的 S51 暂存方案及 S34 引用锁，不自动续跑或下发。

## 历史 · 2026-12-18 · S49 时间尺度核验已复核 · `COMPLETED / ARCHIVE_STOP`

[权威回传](../../reports/diagnostics/s49_temporal_audit_v1_20261217/README.md) · [服务器任务书](S49_TEMPORAL_AUDIT_DESIGN.md) · [冻结协议](../../manifests/protocols/s49_temporal_audit_v1_20261217.yaml)

A → B → R 已完成。`r0` 的测试模块导入路径问题通过唯一一次兼容重试解决。`r1` 核验 40/40 组、37,825 帧次和 6,800 行相位及全段记录。40 组整段 IDTP、FP、FN、IDSW 与旧评分对齐，S4 的 847 条切换保持与 S48 逐键一致。用量为 0 GPUh。 [运行清单](../../reports/diagnostics/s49_temporal_audit_v1_20261217/run_manifest.json)

32 帧主尺度下，SELF 相对 S4 的跨窗收益为 +1,649.8125 行人帧，正向 5/8 段。相对 MATCH 为 +327.0625，正向 3/8 段，低于四段门槛。冻结六门通过五项，裁决 `ARCHIVE_STOP`。完整性审阅 `WARN`，范围为单种子复用开发集的事后诊断。研究端已复核归档，原 S49 主实验维持 `STOP`。 [全量判门](../../reports/diagnostics/s49_temporal_audit_v1_20261217/gates.csv) · [完整性审阅](../../reports/diagnostics/s49_temporal_audit_v1_20261217/EXPERIMENT_AUDIT.md)

[研究复核](../research/s49_temporal_review_20261218.md)与[窗口起点表](../research/s49_temporal_phases_20261218.csv)确认 32 个起点下 SELF 相对 MATCH 均为同样三正、三负、两平。下一步在论文消融中并列 0033 和 0086。原像素清除路线关闭。

## 历史 · 2026-12-17 · S49 v1 已复核归档 · `COMPLETED / STOP`

[权威回传](../../reports/feasibility/s49_ownership_v1_20261217/README.md) · [服务器任务书](S49_OWNERSHIP_TASK.md) · [冻结协议](../../manifests/protocols/s49_ownership_v1_20261217.yaml)

A0 通过，A1 运行时标记通过但严格验收不完整。B 完成 32/32 个闭环、30,260 帧次。C 复验全部 160 项盲态文件后评分一次，回传 4 个总体、32 个逐视频分数和 56 个病例。ROBUST 通过 12/34 项冻结判门，8/8 段达成写后实际读取门。相对 S4，ROBUST 的 HOTA +0.057、AssA −0.026、IDSW +75，逐段 HOTA 胜 3/8。相对 JOINT、SELF、MATCH 的 HOTA、AssA、IDF1 增量九门均未通过。实验消耗 2.374 GPUh。 [判门](../../reports/feasibility/s49_ownership_v1_20261217/evidence/gates.csv)

结论限于复用的 `motion_dev8` 单种子开发实验。只读审阅为 `WARN`，A1 单独无额外锚同组复读未执行，严格工程验收标为 `INCOMPLETE`。[研究复核](../research/s49_review_20261217.md)及[逐段敏感性表](../research/s49_video_sensitivity_20261217.csv)已完成。SELF 相对 S4 提高 2.0547 点 HOTA，IDSW 多 70 次，仅保留开发参照。下一步归入论文闭环消融，不改主臂、不补跑、不升级。 [主张边界](../../reports/feasibility/s49_ownership_v1_20261217/CLAIMS_FROM_RESULTS.md) · [完整性审阅](../../reports/feasibility/s49_ownership_v1_20261217/EXPERIMENT_AUDIT.md)

[SELF 补充分析](../research/s49_self_audit_20261217.md)已完成。相对 S4 的 IDTP 增加 1,692，IDSW 增加 70。按 SELF 的状态，MATCH 候选至少覆盖 97.55% 的 SELF 清除位置。仅以两套 SELF/S4 既有整段输出保留五胜时至少多 9 次切换。四臂全表和 0053、0020 正负例可写入论文系统消融。

## 历史 · 2026-12-17 · S48 B 补证已复核

[权威回传](../../reports/diagnostics/s48_identity_diagnostics_b_completion_20261217/README.md) · [续跑任务](S48_B_COMPLETION_TASK.md) · [增补协议](../../manifests/protocols/s48_identity_diagnostics_b_completion_20261217.yaml) · [原轮停机档案](../../reports/diagnostics/s48_identity_diagnostics_v1_20261217/README.md)

用户授权 45 分钟 CPU 补证后，`b_completion_r0` 复用 88 行覆盖和 88 行锚龄/恢复表，补齐 88 行共同检测、32 行 A 配对、192 行残余画像、2,585 条 CLEAR 切换及持有时长，共 28 个案例。CLEAR 逐段计数与原评分一致。S47 分数和原轮停机记录保留。G/D 未启动，本次实用 0 GPUh。

四组 A 配对的共同检测连续性净变化依次为 −91、+9、−51、+36。[研究复核](../research/s48_b_review_20261217.md)与[32 行配对复算](../research/s48_b_paired_20261217.csv)已完成。连续性净数与 IDF1 变化有 13 行反向、1 行局部持平。G/D 未执行，没有判门结果。原时间窗已结束，增补仅覆盖 B。写回问题已转入独立的 S49 设计。 [配对表](../../reports/diagnostics/s48_identity_diagnostics_b_completion_20261217/evidence/acm_pairs.csv)

## 历史 · 2026-12-17 · S48 v1 `PARTIAL / INCONCLUSIVE`

[权威回传](../../reports/diagnostics/s48_identity_diagnostics_v1_20261217/README.md) · [任务书](S48_IDENTITY_DIAGNOSTICS_TASK.md) · [冻结协议](../../manifests/protocols/s48_identity_diagnostics_v1_20261217.yaml)

A 核验通过，复验历史 448 个文件、2,754 个官方数值及 81,099 个行人帧。首次 B 启动因自动审批额度用尽未执行。审批恢复后，`b_r0` 在累计 11,700 秒截止前完成 88/88 行覆盖和 88/88 行锚龄/恢复表，运行 28.27 秒后停止。两张表已按旧账本逐项复核。共同检测、四组 A 配对、CLEAR 画像与案例未落盘，G0/G1/D 均未启动，S48 用量为 0 GPUh。

下一步归档已有两张表。其余只读补证若仍需执行，须由研究端重新下发带有新截止时间的任务。 [停机与覆盖](../../reports/diagnostics/s48_identity_diagnostics_v1_20261217/evidence/stage_stop.json)

## 历史 · 2026-12-17 · S47 v2 已复核归档，维持 `PARTIAL / INCONCLUSIVE`

[权威回传](../../reports/feasibility/s47_online_lifecycle_v2_20261217/README.md) · [任务书](S47_ONLINE_LIFECYCLE_V2_TASK.md) · [冻结协议](../../manifests/protocols/s47_online_lifecycle_v2_20261217.yaml) · [完整性审计](../../reports/feasibility/s47_online_lifecycle_v2_20261217/EXPERIMENT_AUDIT.md)

A0 和 A1 通过，B 完成 88/88 个新闭环，C 完成一次正式 TrackEval，取得 34/34 个总体和 272/272 条逐段分数，四锚点 36 项核对精确一致。A1 日志序列化问题用完唯一一次兼容修复。C 的 CLEAR 残余诊断在首段分数索引处触发 `KeyError: dancetrack0012`，共同检测、错误画像及案例未完成持久化。依据冻结规则于 C 停止。

[研究复核](../research/s47_v2_review_20261217.md) · [配对表](../research/s47_v2_paired_20261217.csv) · [判门表](../../reports/feasibility/s47_online_lifecycle_v2_20261217/evidence/score_only_gates.csv)。`S4_MIX` 以 63.7104 HOTA 在 11 个 MIX 中数值第一，通过 11/18 项。三个对照的 HOTA、AssA 增量和 MK3 的 IDF1 增量均未达标。相对 MK3，HOTA +0.1833、AssA −0.0619、IDF1 −0.2360 点。长期记忆在 0037 与 0020、0086 的配对方向相反，仅为重复开发集上的探索性观察。

原任务停止，不启动多种子、val、test 或再次评分。保留已锁定的预测、缓存与盲态账本供独立的 S48 补证使用。

## 历史 · 2026-12-17 · S47 v1.1 研究复核完成，INCONCLUSIVE，单独补录安排已由 v2 取代

[权威回传 9b9f7ce](../../reports/feasibility/s47_online_lifecycle_v1_1_20261216/README.md) · [研究复核与只读补录指引](../research/s47_v1_1_review_20261217.md) · [八段工作量](../research/s47_v1_1_dev8_workload_20261217.csv)。0020 的 S0 历史三视图一致，S0 提前投影 12.2570 GPUh 超过 B 的 5.40 GPUh。S7 冒烟和完整投影未执行，失败记录的两项完成标记有误。汇总异常发生在资源门之后。正式闭环 0/88，无 W 或科学判门结果。原 v1/v1.1 停机，禁止自动再修、重跑或扩预算。

原计划按复核第 3 节用[只读脚本](../../scripts/collect_s36_dev8_timing.py)提取 S36 已有的 dev8 逐段计时。限一次、10 分钟 CPU、零 GPU 和 GT。缺失或不一致如实返回，不补跑。补录现已合并到 v2 A0。

## 历史 · 2026-12-17 · S47 v1.1 于 Stage A1 依资源门停机（`STOPPED` / **`INCONCLUSIVE`** · `S0` 历史 100% 恢复 · `0.089285 GPUh` · 零 Stage B/C）

[权威报告](../../reports/feasibility/s47_online_lifecycle_v1_1_20261216/README.md) · [实验审计](../../reports/feasibility/s47_online_lifecycle_v1_1_20261216/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s47_online_lifecycle_v1_1_20261216/CLAIMS_FROM_RESULTS.md) · [续跑任务书](S47_ONLINE_LIFECYCLE_RESUME_V1_1.md) · [增补协议 v1.1](../../manifests/protocols/s47_online_lifecycle_v1_1_20261216.yaml)

1. **执行摘要与安全/预算合规（`STOPPED` at `A1` -> **`INCONCLUSIVE`**）：** 经用户下发后，按 `9d2a84d` 实现独立隔离脚本 `scripts/s47r_*.py`（`12` 个文件，Stage A0 锁定后零修改；`s47r_recompute_from_table.py` 只读校验 `PASS`）。原 v1 源码、报告与运行目录完全只读未改。新增墙钟 `333.9936 s`（A0 `12.5662 s` + A1 `321.4274 s <= 29,580 s`）、允许物理卡 1 `0.089285 GPUh <= 1,793 s`、新增磁盘 `0.012643 GiB`；定向预检仅探测 `{1,2,3,4,6,7}`，物理 `0/5` 零探测零触碰；**零 Stage B rollout 与零 `dev8` GT 读取**。
2. **Stage A0（`PASS_TO_A1`，纯 CPU `12.5662 s`）：** 完成 v1 现存材料只读补录审计（登记 `r0` 独立预检被覆写及两处未保留前置导出工具源码缺失，逐字节核对旧 `S0_0020` NPZ `1..95` 帧与 `f96/tid38` 现场）；通过 `9/9` v1.1 锁、`28/28` 父锁、`8/8` `motion_dev8` `seqinfo.ini` + 全部 `7,565` 张有序 JPG 逐图 SHA-256（`ordered_images_manifest.csv`）及 `24/24` 历史哈希；全部通过 `s47_lifecycle_v1.json` 与 `s47_resume_v1_1.json` 验收（共享重提示 9 行真实路径、empty mask `logit=-0.5`、有界 ACM `t=1..1216` 等价性与 `<=5`/`<=2`/`0` 上界、NumPy `float32` 边界、`4` 组隔离合成导出、**评分前 1 字节篡改拒检**及 `STOPPED` 导出）。
3. **Stage A1（分步留证、`S0` 历史完全恢复、资源门提前停机）：**
   - `substep_01..04` 全过：`S36` 297 步（`0.0` mask diff）、`FP32` 24 组（全有限，最大差 `2.193e-05 < 1e-4`）、`BF16` 24 组（全有限，48 行写入 `parity.csv`）与 8 项运行时边界全部通过。
   - `substep_05`（`S0 dancetrack0020` 583 帧）：`f96/tid38`（`det_id=29`, `det_conf=0.610974`, `pre_ell=-0.392578125`）经共享重提示恢复为 `post_ell=19.625`、`post_box=[967.5, 464.0625, 1020.0, 645.46875]`；全段重现 **`18,423` 行**、`prefix200`（`6,399` 行）三视图完全一致，且 **`RAW`/`MIX`/`DET` 历史 SHA-256 三项 100% 精确吻合**。
   - **Stage B 预算超限依规停机：** `S0 0020` 端到端单卡耗时 **`206.0928 s`**（推理循环 `202.0050 s` = `2.886 fps`），远超 `90.7971 s` 红线（最低需求 `~6.42 fps`）；按未舍入公式 `1.5 * 206.0928387970198 * 83215 / 583 = 44,125.25 s`（**`12.2570 GPUh` > `5.40 GPUh` / `19,440 s` 上限**，且未计多卡初始化），依协议在 `S7` 前触发资源停机（`s47r_stage_a1.py:170` 随即便汇总 dict 时触发 `KeyError: 'S7'` 退出，前置证据与 `failure_record.json` 峰值显存 `4.3359`/`4.4027 GiB` 均已完整落盘，`additional_retries: 0` 未重试）。
4. **Stage B & C（严格 `NOT_RUN` · 没有工程证据的分支不作科学否定）：** 未运行 `S7` 冒烟，未启动 Stage B/C（`34` 总体与 `272` 逐段全 `NOT_RUN`），`dev8_gt_read = false`。**下一步：** 确认是否提交推送 v1.1 `INCONCLUSIVE` 档案；由研究端决定是否在可能的新版冻结协议（如 `S47 v2`）中先分析 `S0 0020` `202.0050 s` 耗时构成（同步点/账本开销 vs SAM2 前向）并据此决定零语义工程优化或重设 Stage B 算力预算。

## 历史 · 2026-12-16 · S47 v1.1 一次工程纠偏获准，待下发（已被上方 v1.1 Round 1 `INCONCLUSIVE` 归档取代）

[续跑任务书](S47_ONLINE_LIFECYCLE_RESUME_V1_1.md) · [增补协议](../../manifests/protocols/s47_online_lifecycle_v1_1_20261216.yaml) · [合成验收用例](../../manifests/fixtures/s47_resume_v1_1.json) · [研究复核](../research/s47_a1_review_20261216.md)。增补协议 SHA256 为 `16c17994064cb52ddeec27bc2aac7aacd94f49b20c33905d81c7bfc16d811aa1`。

## 历史 · 2026-12-16 · S47 v1 Round 1 于 Stage A1 依规停机（`STOPPED` / **`INCONCLUSIVE`** · `0.101760 GPUh` · 零 Stage B/C）

[权威报告](../../reports/feasibility/s47_online_lifecycle_v1_20261216/README.md) · [实验审计](../../reports/feasibility/s47_online_lifecycle_v1_20261216/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s47_online_lifecycle_v1_20261216/CLAIMS_FROM_RESULTS.md) · [任务书](S47_ONLINE_LIFECYCLE_TASK.md) · [协议 v1](../../manifests/protocols/s47_online_lifecycle_v1_20261216.yaml)

1. **执行摘要与硬预算合规（`STOPPED` at `A1` -> **`INCONCLUSIVE`**）：** 自 `09da760` 按 [S47 任务书](S47_ONLINE_LIFECYCLE_TASK.md) 与 [协议 v1](../../manifests/protocols/s47_online_lifecycle_v1_20261216.yaml)（SHA256 `5e5a59d2abbaa629d173558f6ae008d4d667d411955e2cf7f0ff5982c70e5e4b`）实现隔离脚本 `scripts/s47_*.py`（`11` 个文件，`scripts/s47_recompute_from_table.py` 只读校验 `PASS`）。总墙钟 `371.9847 s`（`0.1033 h <= 10.0 h`）、物理 GPU 1 `0.101760 GPUh <= 6.00 GPUh`、新增磁盘 `0.010540 GiB <= 25.0 GiB`；定向预检仅探测 `{1,2,3,4,6,7}` 并选中物理卡 `1`（`GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`），物理 GPU `0/5` 零探测零触碰。
2. **Stage A0（`PASS_TO_A1`，纯 CPU `5.648 s`，`gt_read = false`）：** 通过全部 `28/28` 仓库文件锁（`4/28` S40/S42 CSV 按 LF/`git HEAD` 校验）、SAM 2.1-L / `final.pth` / S40 mix（`alpha=0.9076528040395438`）/ TrackEval（`ffc0e905ac196a603027eca8d18fb0dff48c8bcc`）、`8/8` `motion_dev8` 序列（`7,565` 帧）S26/S36/`img1`、`s47_lifecycle_v1.json` 全部离线夹具及 `24/24` 历史 `S42-004` `MIX/DET/MK3` 哈希。
3. **Stage A1（`STOPPED` / **`INCONCLUSIVE`**，`0.101760 GPUh`，唯一允许兼容修复已耗尽）：**
   - `r0`（`38.6394 s`, `0.010733 GPUh`）因 PyTorch 2.5 `register_forward_hook(..., with_kwargs=True)` 4 参签名触发 `TypeError`，耗尽协议唯一允许的 `1` 次兼容修复（`repair_001`：4 参 hook + `sdpa_kernel(SDPBackend.MATH)` + `_r1` 覆盖标记，补丁哈希 `9152c25e...`）。
   - `r1`（`327.6973 s`, `0.091027 GPUh`）在控制流上越过 `run_s0_parity_suite`、`K={1,2,4,6}` FP32/BF16 多锚点与 `run_a1_edge_tests`（因提前退出未落盘 `parity_fp32_bf16.json`/`parity.csv`/`smoke.json`/`projection.json`），于 `scripts/s47_parity.py:348` 因 `S0 0020 smoke RAW sha mismatch` 退出（`62e6a77a...` vs `f2a9dc76...`）。
   - **纯 CPU 根因定位（`evidence/stage_a1_s0_0020_divergence.json`）：** `S0_0020_full.npz`（`18,476` 行）与 `S36 dancetrack0020.npz`（`18,423` 行）在 `1..95` 帧完全一致（且 `prefix200` 自洽），首次分叉发生在 **`frame = 96, tid = 38`**（`S47 ell = -0.392578125` vs `S36 ell = 19.625`），原因为 `scripts/s47_engine.py` 漏搬 `scripts/s36_engine.py:782-808`（当活跃已匹配高置信轨迹 `not has_mask` 即 `cur_ell <= 0.0` 时的 SAM 重提示逻辑）。因 `compatibility_repairs: 1` 已耗尽且修复属于跟踪逻辑而非兼容层，按协议就地停机，严禁第二次重跑。
4. **Stage B & C（严格 `NOT_RUN` · 没有工程证据的分支不作科学否定）：** `88` 次 rollout、`272` 条 `per_sequence_metrics` 与 `34` 条 `aggregate_metrics` 全标 `NOT_RUN`（`NOT_RUN_STOPPED_AT_STAGE_A1_INCONCLUSIVE`），`dev8_gt_read = false`。`C`、`A`、`M` 及所有对照均无工程证据支持或否定。
5. **双独立只读审阅与下一步：** 审计判定 `PASS_WITH_CAVEATS`（`independent_reproduction: NOT_RUN`），未自动 `commit/push`。**下一步：** 确认是否先提交推送 Round 1 `INCONCLUSIVE` 档案；由研究端决定是否在未来新版协议（如 `S47 v2`）中补回 `s36_engine.py:782-808` 重提示并在 `run_a1_edge_tests()` 后立即落盘 `parity_fp32_bf16.json` 后再从 `A0 -> A1` 重新下发。

## 历史 · 2026-12-16 · S47 v1 在线身份管理，设计冻结（已被上方 Round 1 `INCONCLUSIVE` 归档取代）

[服务器任务书](S47_ONLINE_LIFECYCLE_TASK.md) · [科学协议](../../manifests/protocols/s47_online_lifecycle_v1_20261216.yaml) · [合成夹具](../../manifests/fixtures/s47_lifecycle_v1.json) · [错误画像字段](../../manifests/fixtures/s47_residual_schema_v1.json)。协议 SHA256 为 `5e5a59d2abbaa629d173558f6ae008d4d667d411955e2cf7f0ff5982c70e5e4b`。

**原设计要点：** 限定重复使用的 `motion_dev8`，11 臂各自独立传播、MIX 唯一选 W，总计最多 10 小时、6 GPUh、1 次兼容修复。Round 1 已完成 A0 并于 A1 `r1` 依规停机，见上方正式回传。

## 历史 · 2026-12-16 · S46 研究端验收，STOP_CURRENT_METHOD

[回传 9ef736e](../../reports/diagnostics/s46_memory_interaction_v1_20261216/README.md) · [研究复核及门槛勘误](../research/s46_round1_review_20261216.md) · [逐段差异](../research/s46_full_vs_direct_20261216.csv) · [双人事件](../research/s46_shared_pair_transitions_20261216.csv)。C 通过 4/6，损失下降 0.002836 < 0.010，有真身时准确率仅提高 0.123 个百分点，未达 2 个百分点。整表净多判对 6 条。未运行任何闭环或 dev8。

S46 不再执行实验。首次失败的既有审计补录独立于 S47，不阻塞新任务。补录时单独放在 reports/diagnostics/s46_round1_evidence_addendum_v1/。附首次 B 失败尝试 JSON、脱敏日志、已有预检、s46_stage_b.py 修复差异和 r0 → r1 → C 关系，说明失败资源计入情况。无法恢复的材料逐项写明缺失。保留原包，不重跑、不启用 GPU、不启动第二轮。强在线参照规格见上方 S47。

## 历史 · 2026-12-16 · S46 v1 执行完成并按门停机（`STOP_CURRENT_METHOD` · `0.4863 GPUh` · 零 `dev8`/tracker rollout）

[权威报告](../../reports/diagnostics/s46_memory_interaction_v1_20261216/README.md) · [实验审计](../../reports/diagnostics/s46_memory_interaction_v1_20261216/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/diagnostics/s46_memory_interaction_v1_20261216/CLAIMS_FROM_RESULTS.md) · [任务书](S46_MEMORY_INTERACTION_TASK.md) · [协议 v1](../../manifests/protocols/s46_memory_interaction_v1_20261216.yaml)

1. **执行与资源合规（`motion_train32` 同状态信号筛选，零 `dev8`/`val25`/`test35`/tracker）：** 经用户下发后实施独立脚本 `scripts/s46_{common,events,sam,fit,stage_a,stage_b,stage_c,export,recompute_from_table}.py`，依次完成 **Stage A（`PASS_TO_B`, 纯 CPU `9.33 s`）** → **Stage B（`PASS_TO_C`, 允许卡 1 `GPU-767ac2de...` / RTX 4090 D `1,750.68 s` = `0.4863 GPUh <= 3.00` / 峰值显存 `2.1421 GiB <= 18.0 GiB`）** → **Stage C（`STOP_CURRENT_METHOD`, 纯 CPU `16.32 s`）**。累计墙钟 `1,776.33 s`（`0.4934 h <= 8 h`），物理 GPU `0/5` 零探测零触碰（首试 `stage_b_sam_reads` 在离线夹具 `c1 == 0.0` 笔误处退出 1 并保留原日志，`r1` 修正后一次通过）。
2. **Stage A & B 盲态锁定（`gt_read = false`）：** `6/6` 仓库锁、SAM 2.1-L 权重、`final.pth`、`train32_gt.npz`（仅哈希）与 `32/32` 序列 S26/S36/`img1`（`34,231` 帧）全部核对一致；Stage A 于 GT 前锁死 `5,901` 个重叠对事件 / `11,802` 条查询（覆盖 `32/32` 视频，四折事件 `1,451 / 1,632 / 1,553 / 1,265`）；Stage B 完成 `12,403` 帧骨干前向、`25,716` 次出生提示、`13,376` 次链式编码与 `66,635` 次记忆读取（首事件审计确认零 `S0` 写回且 `GRID` 绝不复用 `CHAIN` 记忆），并于 GT 前锁死 `11,802 × 120` 盲态特征表。
3. **Stage C 核心结果（7 臂 × 4 折 L-BFGS-B，`28` 折评估 / `24` 次拟合全部收敛 `max_grad_inf <= 6.616e-07`）：**
   - 样本类别：`n_cls0 = 2,845`（`2,684` `matched_outside_pair` + `161` `unmatched`），`n_cls1 = 6,439`，`n_cls2 = 2,518`（`n_pos12 = 8,957`）。
   - **Pooled OOF NLL（`nat/query`）：** `PRIOR = 1.007018`，`BASE = 0.227536`，`B* = DIRECT = 0.210544`，`ADD = 0.210867`，`SHAM = 0.210988`，`PRODUCT = 0.211189`，**`FULL = 0.207709`**；等视频均值 `DIRECT = 0.215245` vs `FULL = 0.212970`。
   - **Gate C `4/6` 通过 → `STOP_CURRENT_METHOD`：** 每折每类 `>= 25` 通过（最小 `550`）；`FULL` 在 `4/4` 折与 `21/32` 非空视频上严格胜出 `B*`；类 `0` 错认率差 `+0.001757 <= +0.005`（`0.103691 -> 0.105448`）；**但两项幅度硬门未过：** `loss(B*) - loss(FULL) = +0.002836 < 0.010` nat/查询，`pos12` Top-1 准确率仅 `+0.001228 < +0.020`（`0.945629 -> 0.946857`）。
   - **机理要点：** `BASE -> FULL` 总损失改善（`+0.019828`）的 **`85.7%`** 来自无交叉网格的 `BASE -> DIRECT`（`SINGLE + CHAIN`，`+0.016992`），`ADD`/`PRODUCT`/`SHAM` 相对 `DIRECT` OOF 均略退化；`FULL` 的未打乱 `I`（主要 `g2x2_ell_I` 秩 `#10/87`）虽捕获了稳定跨折弱信号并将同事件冲突从 `77 -> 62`（`/5,901`），但远不足以推动阈值或下游部署收益。
4. **双独立只读审阅与下一步：** `scripts/s46_recompute_from_table.py` 全概率/损失复算差 **`0.0`（`PASS`）**，[`EXPERIMENT_AUDIT.md`](../../reports/diagnostics/s46_memory_interaction_v1_20261216/EXPERIMENT_AUDIT.md) verdict 为 **`PASS_WITH_CAVEATS`**（`independent_reproduction: NOT_RUN`），[`CLAIMS_FROM_RESULTS.md`](../../reports/diagnostics/s46_memory_interaction_v1_20261216/CLAIMS_FROM_RESULTS.md) 已锁死主张边界。未自动 `commit/push`。**当前精确下一步：** 服务器待机不启动第二轮或 `dev8`；等待用户决定何时提交推送，由研究端据此推进不依赖该弱交互特征的后继方案（例如核查 `LiAM-SAM` 出生/长期锚/运动仲裁强对照与检测规格）。

---

## 历史 · 2026-12-16 · S46 研究候选（已完成首轮执行，见上）

[选题复盘](../research/phase4_icml_sota_reset_20261216.md) · [S46 任务书](S46_MEMORY_INTERACTION_TASK.md) · [协议 v1](../../manifests/protocols/s46_memory_interaction_v1_20261216.yaml)。

## 历史 · 2026-12-16 · S45 研究端已复核

[权威回传 e2e91de](../../reports/feasibility/s45_native_path_cut_v1_20261216/README.md) · [研究端结案](../research/s45_round1_review_20261216.md) · [逐段证据](../research/s45_cut_vs_flat_20261216.csv)。B 仅通过 2/5，维持 STOP_TRAIN，C 未运行。8,106 个选择复算一致。CUT 对 SPLIT 提升 0.326 HOTA，仍落后 VIDEO 0.511。关闭该路线，不续跑。上游观测盘点已写入页首复盘。

## 2026-12-16 · S45 v1 执行至 Stage B 按门停机（`STOP_TRAIN` · 纯 CPU `0.0000 GPUh` · Stage C `NOT_RUN`）

[权威报告](../../reports/feasibility/s45_native_path_cut_v1_20261216/README.md) · [实验审计](../../reports/feasibility/s45_native_path_cut_v1_20261216/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s45_native_path_cut_v1_20261216/CLAIMS_FROM_RESULTS.md) · [服务器任务书](S45_NATIVE_PATH_CUT_TASK.md) · [设计协议](../../manifests/protocols/s45_native_path_cut_v1_20261216.yaml)

1. **执行与资源收口（严格 CPU-only，零 GPU 使用，零 `dev8` 读取）：** 服务器落地独立脚本 `scripts/s45_{common,partition,features,cut,fit,stage_a,stage_b,stage_c,export,recompute_from_table}.py`，依次完成 **Stage A（`PASS_TO_B`, `222.79s`）** 与 **Stage B（`STOP_TRAIN`, `502.27s`）**，累计新墙钟 **`725.06s`（`0.201h` <= `5.5h`）**、新增 GPU **`0.0000 GPUh`**（`gpu_probed = false`，物理 GPU `0` 与 `5` 零探测零触碰，仅只读复用 S44 `train32` 原生反向缓存 `1.073448 GPUh`）、新增磁盘 `0.1781 GiB`、峰值 RSS `1174.87 MiB`。Stage C（`dev8` 反向推理与评测）**未执行（`NOT_RUN`）**，`11/11` `motion_dev8` 汇总行与 `88/88` 分序列行均标注 `NOT_RUN_STOPPED_AT_STAGE_B_STOP_TRAIN`。
2. **Stage A 与 Stage B 核心结果（`motion_train32`, 32 段 / 34,231 帧）：**
   - Stage A 通过 `18/18` S45 锁与 `23/23` S44 锁（`2/23` S42-004 CRLF CSV 按协议经 LF/`git HEAD` 匹配）、`40` F + `32` R 原生轨迹复现、`6` 整数割 + `3` 单轨夹具（`max_abs_err = 2.220446e-16`）、`300` 组 `Random(73)` 暴力对拍与 `6` 项边缘检查，并于读取 GT 前锁死 `train32_blind_bundle.pkl`（`257,910` 锚点、`1,158` 决策单元、`5,706` 对偶项）。
   - Stage B 事前 `32/32` 序列通过 `LB <= Q`（最小差 `0.0`）与 `Q(GT_CUT) >= max(Q(F), Q(R)) - quant_bound` 检查；4 折 OOF 300 系数二次岭回归（`299` 非截距系数、`0` 优化器步、`rank=201`、`df=195.66..196.52`、`train_mse=0.032006..0.039892`、`ho_mse=0.045515..0.071990`）于 TrackEval 前锁死 13 组 `train32` 预测（`F/R` 与 S44 `max_abs_diff = 0.000e+00`，`3,861` 落盘 CSV 单元反读差 `0.000e+00`，`scripts/s45_recompute_from_table.py` 复算 `PASS`）。
   - **官方 `motion_train32` TrackEval：** `VIDEO = 81.678116` > `R = 81.659102` (`73.860854 AssA / 764 IDSW`) > `GROUP = 81.615293` > `FLAT = 81.448185` > `F = 81.272388` > **`CUT = 81.166792`** (`72.797441 AssA / 1,253 IDSW`) > `SPLIT = 80.841070` (`72.051686 AssA / 1,637 IDSW`)；固定框 `ANCHOR_R (81.484848) > ANCHOR_F (81.011468) > ANCHOR_CUT (80.930495) > ANCHOR_SPLIT (80.660051)`；GT 上界代理 `GT_CUT = 85.818630` > `GT_SPLIT = 85.726780`。
   - **Gate B 仅 `2/5` 通过 → `STOP_TRAIN`：** `g3`（`CUT - SPLIT = +0.325722 >= +0.15`）与 `g5`（`30/32 >= 4` 混合序列）通过；`g1`（`CUT - R = -0.492311 < +0.25`）、`g2`（`CUT - R AssA = -1.063412 <= 0`）与 `g4`（`CUT - VIDEO = -0.511324 <= 0`）失败。机理拆解显示：`CUT` 相对 `SPLIT` 确有结构优势（`+0.325722` HOTA / `-384` IDSW，固定框锚点态仍保持 `+0.270444` HOTA / `-377` IDSW），但 300 系数二次岭回归在轨迹内部引入噪声与方向误判，导致同一最小割解算器在把轨迹内权重拉平为均值的 `FLAT`（`81.448185`）下即反超 `CUT` `+0.281394` HOTA（`+0.503004` AssA）。
3. **双独立只读审阅与下一步：** [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s45_native_path_cut_v1_20261216/EXPERIMENT_AUDIT.md) verdict 为 **`PASS_WITH_CAVEATS`**（`independent_reproduction: NOT_RUN`），[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s45_native_path_cut_v1_20261216/CLAIMS_FROM_RESULTS.md) 界定了严格主张边界。研究端已接收并复核，裁决见页首。

---

## 历史记录：S45 v1 研究设计交接（已完成执行，见上）

[服务器任务书](S45_NATIVE_PATH_CUT_TASK.md) · [设计协议](../../manifests/protocols/s45_native_path_cut_v1_20261216.yaml) · [夹具](../../manifests/fixtures/s45_native_path_cut_v1.json) · [S44 复核与 S45 推导](../research/s44_review_and_s45_decision_20261216.md)

用户下发 S45 后由实验端实现独立入口。A 在 CPU 核对 S44 原生正反向轨迹、分区和数学夹具。B 在 CPU 做四折交叉拟合和联合选择。仅当 CUT 对最佳原生方向 HOTA ≥+0.25 且 AssA 严格增加、对 SPLIT HOTA ≥+0.15、严格胜过所有全量对照的 HOTA 且至少四段实质混合，才自动重拟合并进入 C 的一次 dev8 评测。首次失败或 C 结束即归档停止。

总墙钟 ≤5.5 小时，只有 C 可用单卡 ≤1 GPUh，按允许 UUID 定向核验，禁止访问物理 0、5。不可重跑 train32 正反向跟踪、恢复 S44、读 val/test 或自动进入确认轮。预计报告目录为 `reports/feasibility/s45_native_path_cut_v1_20261216/`。

<!-- S44_RUNTIME_HANDOFF -->
## 历史记录 · 2026-12-16 · S44 Round 1 已结案（`STOP_CAL` · Stage C 标定终止 · `1.0776 GPUh`）

- **状态声明**：服务器端按 [`S44_EXCHANGE_CREDIT_TASK.md`](S44_EXCHANGE_CREDIT_TASK.md) 与 [`s44_exchange_credit_v1_20261215.yaml`](../../manifests/protocols/s44_exchange_credit_v1_20261215.yaml)（`8926fc1`）新建隔离脚本 `scripts/s44_{common,mk3,graph,utility,fit,sam_reverse,stage_a,stage_b,stage_c,stage_d,export}.py` 执行 **S44 Round 1**：完成 **Stage A（`PASS`）→ Stage B（`PASS_TO_C`）→ Stage C（`STOP_CAL`）** 与双独立只读审阅后已按门停机，**Stage D 严格 `NOT_RUN`（零 `dev8` 反向推理、零 `dev8` GT 读取）**。总墙钟 `4,803.4 s`（`1.334 h <= 10.50 h`）、单卡 **`1.0776 GPUh <= 3.70 GPUh`**（仅定向预检并用物理 GPU `1` `RTX 4090 D`，物理 `0/5` 零探测零接触）、新增运行磁盘 `0.422 GiB <= 16 GiB`、峰值 RSS `1,171.3 MiB <= 32 GiB`，未自动 `commit/push` 或开启第二轮。
- **Stage A & Stage B 工程与盲态结果（`PASS`）**：
  - **`Stage A`（`23.44s`, `0.0042 GPUh`）**：`23/23` 仓库锁（其中 `2` 份 S42-004 CSV 因工作区 CRLF 以 `git HEAD`/LF 归一化匹配）与全部上游缓存/权重通过；`40/40` `F`（MK3）与 S43 BASE（`264,279` 行）及 S42-004 MK3（`78,531` 行）逐字节哈希一致；`8` 夹具（`max_err = 4.44e-16`）、`100` `Random(73)`（`max_err = 2.22e-16`）与边缘单测全过；`dancetrack0001` 末尾 `703..608` 96 帧反向冒烟 `9.98 FPS`、`2.79 GiB` 显存、`dt0001` 检测/图像偏移哈希逐帧对齐；
  - **`Stage B`（`4,009.31s`, `1.0734 GPUh`, `gt_read=false`）**：`32/32` `train32`（`34,231` 帧）全片反向推理与构图锁定，产成 **`257,910` 锚点、`257,911` 短段、`680` 重叠丢弃 B 边、`1,350` 开关（含 `386` 真实跨缺口 `dt>=2` 候选）、`61` 弱连通分量（`max_weak_m = 251`）**，4 折均非空（`1113/890/1043/1004` 开关），盲包于 GT 读取前锁定。
- **Stage C（`770.70s`, 纯 CPU `0.0 GPUh`）核心结果与 Gate C（`0/4 -> STOP_CAL`）**：
  - **官方 `motion_train32` TrackEval `COMBINED_SEQ`（`21` 组唯一输出全评，`F` 复现 S43 BASE 差 `0.000e+00`，`6,237` 个落盘 CSV 单元反读差 `0.000e+00`）**：
    - `R`（离线原生反向 SAM 2.1 Large + MK3）：**`81.659102 HOTA (90.309924 DetA / 73.860854 AssA / 83.911677 IDF1 / 764 IDSW)`**（较 `F` `+0.386715 HOTA` / `-263 IDSW`，`16 胜 / 16 负`）；
    - `JOIN`（`#B > #F` 边数，仅切 `25` 开关 / `12,278` 行）：`81.389856 HOTA (73.362398 AssA / 1,018 IDSW)`（较 `F` `+0.117469`）；
    - `F`（前向基线 MK3）：**`81.272388 HOTA (90.401530 DetA / 73.091614 AssA / 83.240683 IDF1 / 1,027 IDSW)`**；
    - 全切 `B = 73.843586 HOTA (1,713 IDSW)`、`SMOOTH = 75.494957 HOTA`、`WITNESS`（GT 诊断 `PHI > 1e-9`，`412` 开关）`= 80.679363 HOTA (72.144043 AssA / 1,152 IDSW)`（`19 胜 / 2 平 / 11 负`，在 `dancetrack0066/0039/0057/0008/0051` 出现严重尾部塌缩）；
    - **5 组 4 折学习头（`587` 闭式系数 / `0` 梯度步）OOF 标定**：`EDGE (73.73–74.50)`、`SOLO (80.33–81.13)`、`END (80.31–80.90)`、`HALF (75.85–79.01)`、`PHI (79.89–80.93)` 在 `-0.10 / 0 / +0.10` 上**全部严格低于 `F`**，五头一致选定 **`OFF`（`= F`）**，`PHI != END` 为 **`0/32`** 视频 → **Gate C `0/4` 通过，依协议触发 `STOP_CAL`（禁止调参或启动 Stage D）**。
- **双独立只读审阅与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s44_exchange_credit_v1_20261215/EXPERIMENT_AUDIT.md) = **`PASS_WITH_CAVEATS`**（`artifacts.json` SHA-256 精确通过、`max_abs_diff = 0.000e+00`、`independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s44_exchange_credit_v1_20261215/CLAIMS_FROM_RESULTS.md) 明确 `train32` 上 `Q` 边际效用（含 `WITNESS` 与五头 `OFF`）证伪边界与 `dev8`/`val25`/`test35`/SOTA/在线禁宣称边界；
  - [研究端复核](../research/s44_review_and_s45_decision_20261216.md)已完成，维持 `STOP_CAL`，不调整 S44 阈值，不启动其 D 阶段。

[S44 报告总览](../../reports/feasibility/s44_exchange_credit_v1_20261215/README.md) · [实验审计](../../reports/feasibility/s44_exchange_credit_v1_20261215/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s44_exchange_credit_v1_20261215/CLAIMS_FROM_RESULTS.md) · [任务书](S44_EXCHANGE_CREDIT_TASK.md) · [协议 v1](../../manifests/protocols/s44_exchange_credit_v1_20261215.yaml)

## 历史记录 · 2026-12-15 · S43 研究端复核完成，维持 STOP_SUPPORT

**S43 结案。** [研究端已验收补档 89bc012](../research/s43_round1_review_20261215.md#s43-evidence-review)。原机会门仍只过 1/3，S43 的 B/C/D 和第二轮均不启动。以下保留服务器回传记录。

[权威回传 5ff5a15](../../reports/feasibility/s43_shared_view_cycles_v1_20261215/README.md) · [研究裁决及补档清单](../research/s43_round1_review_20261215.md)。A 的 GT 辅助 WITNESS 在 train32 相对 MK3 提升 1.211 HOTA、2.300 AssA，12 胜、14 平、6 负，IDSW 增加 36。机会门只过 1/3。SHARED 未评测，B/C/D 均未运行。

**S43 A 阶段只读补档已完成并停机（维持 `STOP_SUPPORT` · 纯 CPU `0.000 GPUh`）。** 按[复核报告第 4 节](../research/s43_round1_review_20261215.md)从来源尝试 `attempt_003_stage_a_pass_eng_stop_support` 只读核对并归档至 [`reports/feasibility/s43_stage_a_evidence_addendum_v1/`](../../reports/feasibility/s43_stage_a_evidence_addendum_v1/README.md)（事后补算哈希时间戳明确标注 `generated_post_hoc: true`，原报告与原 `stage_a/` 预测/计分未改动，未重跑预测/评分/GT、未探卡、未开 GPU、未启动 B/C/D 或第二轮，未自动 `commit/push`）：
- **计分 JSON 读回与失败修复记录（`PASS`）**：从 `train32_{base,witness}_scores.json` 读回 `2 + 64` 行（`594` 项指标）与落盘 `aggregate_metrics.csv`/`per_sequence_metrics.csv` 逐值比对 **`max_abs_float_diff = 0.0`**（`0` 浮点/整数偏差，`14/14` `dev8` 占位全空），`attempt_001/002` 原日志全文、SHA-256 与修复原因已留存 `repair_records.json`；
- **盲态图与逐切点选环分解（`PASS`）**：从锁定 `candidate_graphs.pt` 导出全部 `40` 段（`32 train32 + 8 dev8`）构图与跳过分量计数（与 `train32/dev8_graph_stats.json` 汇总完全一致）；逐行对齐 `32` 组 `train32_predictions/{BASE,WITNESS}` 确认仅 ID 列变更、逐块映射唯一双射、Block 0 恒等、左出右入持久 ID 闭合分解且 100% 匹配候选环与正向回放，精确核对为 **`44` 个切口共 `46` 环（`2: 43, 3: 3, 4: 0`）、`95` 个移动顶点次**（`14` 个平局段均为 `0` 选环 / `0` 改行）；缺件 `missing_or_unavailable = []`、`artifacts.json` `8/8` 精确通过。补档已于 `89bc012` 回传，研究端结论见页首。

<!-- S43_STAGE_A_STOP_SUPPORT -->
### 2026-12-15 · S43 Round 1 Stage A 服务器停机记录（`STOP_SUPPORT` · 纯 CPU `0.000 GPUh`）

- **状态声明**：服务器端按 [`S43_SHARED_VIEW_CYCLES_TASK.md`](S43_SHARED_VIEW_CYCLES_TASK.md) 与 [`s43_shared_view_cycles_v1_20261215.yaml`](../../manifests/protocols/s43_shared_view_cycles_v1_20261215.yaml)（`62290e6`）新建隔离脚本 `scripts/s43_{common,mk3,graph,solver,features,stage_a,export}.py` 执行 **Stage A**：全部工程、锁定、单测与 `dev8 MK3` 逐字节复现通过（含允许 `2/2` 非科学修复，`attempt_001/002` 已留证），但 **`train32` GT `WITNESS` 机会门（`1/3 PASS -> STOP_SUPPORT`）未达启动 GPU 阈值**，已依协议干净终止并跳过 Stages B/C/D、完成双独立只读审阅后停机（纯 CPU `CUDA_VISIBLE_DEVICES=""`, `0.0 GPUh`, `gpu_probed = false`, `111.205s <= 3.0h`, `0.1235 GiB <= 2.0 GiB`, `1,141.3 MiB <= 32 GiB`, GPU `0/5` 与 `dev8` GT 零触碰，未自动 `commit/push`）。
- **Stage A 工程与盲态构图结果（`PASS`）**：
  - **资产锁与 `MK3` 复现**：全部协议/切分/夹具/S42/S40（`clamped_alpha = 0.9076528040395438`）及本地 `dinov2_vitb14_reg`（`346,393,545` B、`73182a08...`、CPU `86,583,552` 参数加载）验证通过；`dev8` MK3 与 `S42-004` 锁 `8/8` 文件**逐字节完全一致（`78,531` 行）**；
  - **数学单测与截断**：`7/7` 夹具 + `300/300` 随机整数 $3^{2k}$ 暴力对拍、`224x112` `RAW/BOX/MASK/SHIFT` 渲染测试、双射交换恢复、`>8` 分量跳过、`dancetrack0012` `81` 块 `MOTION` 前缀截断全部通过；
  - **盲态图规模（GT 之前锁定）**：`train32`（`32` 段 / `34,231` 帧）共 `2,271` 切点、`3,444` 合法 `<=8` 分量（跳过 `250` 个 `>8` 分量 / `3,252` 顶点）、`24,025` 环（`2/3/4: 11,151 / 6,464 / 6,410`）、`13,392` 节点（`40,176` 裁图）；`dev8`（`8` 段 / `7,565` 帧）共 `501` 切点、`629` 合法 `<=8` 分量（跳过 `188` 个 `>8` 分量 / `2,206` 顶点）、`9,971` 环（`2/3/4: 2,961 / 2,872 / 4,138`）。
- **Stage A `train32` GT `WITNESS` 机会门（`FAIL -> STOP_SUPPORT`）**：
  - `BASE (MK3)`：`81.272388 HOTA (90.401530 DetA / 73.091614 AssA / 83.240683 IDF1 / 95.816392 MOTA / 1,027 IDSW)`；
  - `WITNESS`（`46` 选中环 / `95` 移动顶点）：`82.483053 HOTA (90.271378 DetA / 75.391787 AssA / 84.925673 IDF1 / 95.808178 MOTA / 1,063 IDSW)`；
  - **门槛判定**：`ΔHOTA = +1.210666 (< +2.00 FAIL)`、`ΔAssA = +2.300173 (< +3.00 FAIL)`、`12/32` 序列严格胜（`>= 8 PASS`）→ **依协议 `STOP_SUPPORT`，Stages B/C/D（含 GPU DINOv2、`48` 标定臂、`14` `dev8` 臂及 `dev8` GT 读取）全部 `NOT_RUN`**（限缩于 15 帧邻块 `<=8` 顶点持续 ID 重排，不作为所有后处理路径的不可能证明）。
- **双独立审阅与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s43_shared_view_cycles_v1_20261215/EXPERIMENT_AUDIT.md) = **`PASS_WITH_CAVEATS`**（`18/18` `artifacts.json` SHA-256 精确通过、`max_abs_diff = 0.000e+00`、`independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s43_shared_view_cycles_v1_20261215/CLAIMS_FROM_RESULTS.md) 明确仅 Stage A 资产与机会门结果成立，B/C/D 均未执行；
  - 服务器回传已由研究端在 `5ff5a15` 接收，后续决定见页首。

[S43 Stage A 报告](../../reports/feasibility/s43_shared_view_cycles_v1_20261215/README.md) · [实验审计](../../reports/feasibility/s43_shared_view_cycles_v1_20261215/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s43_shared_view_cycles_v1_20261215/CLAIMS_FROM_RESULTS.md) · [协议 v1](../../manifests/protocols/s43_shared_view_cycles_v1_20261215.yaml)

### 以下为历史决策 · S42 研究端复核完成，路线关闭

[权威 004 报告](../../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/README.md) · [研究端复核](../research/s42_resume_004_review_20261215.md)。VALUE 62.087，MK3 63.527，KEEP 63.123，八项仅 DetA 通过。GT 辅助结果不可部署。仅重复使用的 dev8 和 seed 73。维持 FAIL_CLOSE_S42_NO_RETUNE，禁止续跑、调参或自动扩集。下一步将负消融归入学位论文。ICML 方向先评估独立身份信息的来源与可用性，无新服务器任务。

<!-- S42_004_RUNTIME_HANDOFF -->
## 2026-12-15 · 已完成的服务器回传：S42 Stage B 续跑 `attempt_004_stage_b_resume`（`COMPLETED` · 门控 `FAIL_CLOSE_S42_NO_RETUNE` · 纯 CPU `0.000 GPUh`）

- **状态声明**：服务器端按 [`S42_STAGE_B_RESUME_004_TASK.md`](S42_STAGE_B_RESUME_004_TASK.md) 与 [v1.1 协议](../../manifests/protocols/s42_stage_b_resume_004_v1_1_20261215.yaml) 新建隔离恢复脚本 `scripts/s42_resume_004.py` 完成 **`attempt_004_stage_b_resume`（`R0 -> R1 -> R2 -> R3`）** 及双独立只读审阅后已停机。`OLD_RUN`/`OLD_REPORT` 100% 不可变，**`0` 新增优化器步数与训练暴露**，严格纯 CPU 执行（`CUDA_VISIBLE_DEVICES=""`, `0.0 GPUh`, 续跑墙钟 `369.2981s`, 累计主动墙钟 `931.121s <= 21600s`, Stage B 累计 `471.856s <= 10800s`, 累计运行盘 `86,802,235` B `<= 5 GiB`, 峰值 RAM `1,114.266 MiB <= 16 GiB`, 零触碰 GPU / `val25` / `test35` / `SportsMOT` / `MOT17`, 未自动 `commit/push`）。
- **R0–R2 工程、复用与前缀一致性（`100% PASS`）**：
  - **`R0` 锁定与 `R1` 精度回归**：全部继承哈希精确匹配；真实 `float32` `256+2^-15..800` 双轴复现旧检查误差 `3.051758e-5`、新检查误差 `0.0` 且拒绝 `+1e-4` 扰动，归档 `dancetrack0012` 第 `855` 帧及全部 `78,549` `dev8 MIX` 行通过；
  - **`R2` 推演与预封存**：`NEW..VALUE` 全部输出 `78,549` 行/唯一 ID，完成训练后权重 `dancetrack0012` `7×81` 块因果前缀截断检验，计分前锁死全量 `128` 份预测文件。
- **官方 `motion_dev8`（`7,565` 帧）核心结果与八门判定（`1/8 PASS -> FAIL_CLOSE_S42_NO_RETUNE`）**：
  - **九系统对照**（`C = MK3`）：**`MK3 = 63.527089 (82.151139 DetA / 49.275419 AssA / 62.956838 IDF1 / 904 IDSW)`**、`MK5 = 63.329375`、`DET = 63.172019`、`MK4 = 63.147366`、`MIX = 63.122654`、`K5 = 62.370634`、`K3 = 62.349308`、`K4 = 62.328631`、`M3 = 61.926651`；
  - **七组同结构分块解码器**：**`L = KEEP = 63.122654`**（与 `MIX` 全指标一致）、`SIGN = 62.316579 (47.263792 AssA / 998 IDSW)`、`LENGTH = 62.232322 (47.111365 AssA / 1,007 IDSW)`、**`VALUE = 62.086964 (82.259083 DetA / 47.023714 AssA / 59.722640 IDF1 / 89.575704 MOTA / 1,030 IDSW)`**、`EDGE = 61.794734`、`CONST = 46.160647`、`NEW = 12.170406`；
  - **八门联立结果（`C = MK3, L = KEEP, R = MK3`）**：仅 `VALUE - R DetA = +0.107944 >= -0.30` 过门；`VALUE - C = -1.440126 HOTA / -2.251706 AssA / -3.234198 IDF1`，`VALUE - L = -1.035690 HOTA / -1.484329 AssA`，`VALUE vs R` 严格胜出 **`2/8`** 序列（`0037 +2.527`, `0044 +0.492`）、`IDSW +126` → **按协议关闭 S42，不调参、不扩训**。
  - **独立离线 `ORACLE` 与同状态反事实（`509` 块）**：GT `ORACLE = 80.247450 HOTA (77.863050 AssA / 87.327120 IDF1 / 1,052 IDSW)`（不可部署）；`pure` 层全为 `0` 变更块；`VALUE_vs_KEEP` 在 `345` 块相同、`164` 变更块净亏 `total_delta_U = -72.733121`（`mixed 141: -42.336`, `incomplete 23: -30.397`），而 `VALUE_vs_EDGE/LENGTH/SIGN` 同状态局部 `delta_U = +446.310 / +344.866 / +83.936`。
- **双独立审阅与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/EXPERIMENT_AUDIT.md) = **`PASS_WITH_CAVEATS`**（`19/19` `artifacts.json` SHA-256 精确通过、`max_abs_diff = 0.000e+00 < 1e-9`、`independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/CLAIMS_FROM_RESULTS.md) 明确 `VALUE` 在最强系统 (`MK3`) 与简单等结构对照 (`KEEP`) 面前均已证伪，保留相对 `EDGE`/`LENGTH`/`SIGN` 有限局部 `IDF1`/$\Delta U$ 诊断观察与严格停机边界；
  - **精确下一步**：本轮服务器结果已同步至 1c08f88。严格保持 `FAIL_CLOSE_S42_NO_RETUNE`，不扩至 3 种子、`val25`、`test35`、`SportsMOT` 或 `MOT17`。

[S42 续跑完整报告](../../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/README.md) · [实验审计](../../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/CLAIMS_FROM_RESULTS.md)

### 以下为 004 前的历史回传


<!-- S42_RUNTIME_HANDOFF -->
## 2026-12-15 · S42 Round 1 原回传（`STOPPED_STAGE_B_REPAIR_BUDGET_EXHAUSTED` · Stage A `PASS` · Stage B 于计分前安全停机 · 纯 CPU `0.000 GPUh`）

- **状态声明**：服务器端按 `S42_ASSOCIATION_VALUE_TASK.md` 与 `s42_association_value_v1_20261215.yaml`（v1，24 维特征，纯 CPU `CUDA_VISIBLE_DEVICES=""`）执行 Round 1：**Stage A 全部门控通过（`PASS`）**，Stage B 于生成 `DET/MK3/MK4/MK5` 及完成 `train32` `E/S/V` 训练后、**在 `dev8` 预测锁与官方 TrackEval 计分前**因 `scripts/s42_run.py:402` 行检验断言精确度写法差异触发停机；因协议 `compatibility_retry_total=1` 已在 Stage A 耗尽，严守不擅自二次修复纪律并保留失败尝试、导出 `STOPPED` 报告包及完成双独立只读审阅后停机等待指示（`0.0 GPUh`, `0.0352 GiB` 运行磁盘, `1.071 GiB` 峰值 RAM, 零触碰 GPU / `val25` / `test35` / `SportsMOT` / `MOT17`, 未自动 `commit/push`）。
- **Stage A 已验证通过项目（`PASS`, `383.265s`）**：
  - 锁定全部 `40` S36 缓存与 DanceTrack `train` GT、`seqinfo.ini`、S40（`clamped_alpha = 0.9076528040395438`）及 S36/S36-rev2 权重 SHA-256；
  - `S40 MIX` `motion_dev8` 全量 `78,549` 行键/框/分对齐；`M3 / MIX / K3 / K4 / K5` 五锚点 TrackEval 复现 **`max_abs_diff = 0.0`**（整数计数 `0` 差）；
  - 消耗 1/1 允许修复（`attempt_001_failed_stage_a` 合成零指针单测行数构造错误 -> `attempt_002_stage_a_repair` `PASS`）后，纯同/异人 $U=\pm h$（`8.88e-16`）、穷举 $\sum U=\Delta\Phi$（`6.66e-16`）、24 维纯净度特征边界及 `dancetrack0012` 81 块 × 7 解码器前缀截断一致性全部通过。
- **Stage B 停前产出、精确停因与零泄露核验**：
  - 停前已完成 `DET / MK3 / MK4 / MK5` 发射及 `train32`（`197,375` 候选边）`E / S / V`（各 `3,713` 参数，`12` 轮 / `4,632` 步）拟合（`E MSE 0.1273 -> 0.0503`, `S: 0.1345 -> 0.0573`, `V: 0.0414 -> 0.0245`）；
  - 于 `NEW` 解码器首段逐行检查 `scripts/s42_run.py:402` 因 `_rows_from_arrays` 计算 `float(y2)-float(y1)`（float64）而断言检查 `float(bx[3]-bx[1])`（float32）产生最大 `3.051758e-5 > 1e-6` 精度差触发 `AssertionError`；`dev8` 预测锁、TrackEval 计分、`dev8` GT 导出、`ORACLE` 与反事实回放均为 `NOT_RUN`（`0` 条新 `dev8` 成绩，无任何门控结论）。
- **双独立审阅与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s42_association_value_v1_20261215/EXPERIMENT_AUDIT.md) = **`PASS_WITH_CAVEATS`**（`13/13` `artifacts.json` SHA-256 精确通过、`independent_reproduction: NOT_RUN`），[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s42_association_value_v1_20261215/CLAIMS_FROM_RESULTS.md) 明确界定仅 Stage A 工程/数学检验与 `train32` 收敛有据可依，任何 `dev8` 闭环性能与 `VALUE vs C/L/R` 结论均未产生；
  - **精确下一步**：请研究端/用户授权将 `scripts/s42_run.py:401-402` 修复为 `float(bx[2]) - float(bx[0])`、`float(bx[3]) - float(bx[1])` 并批准在保留 `attempt_001`–`attempt_003` 的前提下以新尝试 ID 续跑 Stage B（所有科学参数、分割与训练目标不变）。

[S42 报告](../../reports/feasibility/s42_association_value_v1_20261215/README.md) · [S42 任务书](S42_ASSOCIATION_VALUE_TASK.md) · [S42 冻结协议](../../manifests/protocols/s42_association_value_v1_20261215.yaml)

---

## 前序已完成 · S41-B 研究端复核完成，停止，无待执行任务

[研究端核验与更正](../research/s41_icml_evaluation_novelty_20261215.md#s41b-review) · [回传报告](../../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/README.md)。主比较 0/36,154，0/8 段，前段诊断 AssA −0.004668 点。三项均未通过。仅写入学位论文的边界分析，不重跑、不扩大实验。辅助阈值 0.65 的 0020 及汇总有 1 TP 不一致，逐段证书和案例序列名需按复核说明读取。

<!-- S41B_RUNTIME_HANDOFF -->
## 2026-12-15 · 当前主决策与最新完成任务：S41-B（`COMPLETED` · 门控 `STOP_PREFIX_CLAIM_NO_RETUNING` · 纯 CPU `0.000 GPUh`）

- **状态声明**：服务器端已拉取 `origin/main`（`HEAD = 3f4cce5`），新建隔离 CPU 入口 `scripts/s41b_{common,matcher,stages,run}.py` 并严格按 [`S41_HOTA_PREFIX_AUDIT_TASK.md`](S41_HOTA_PREFIX_AUDIT_TASK.md) B 部分与 [`s41_hota_prefix_audit_v1_20261215.yaml`](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)（`version: 1`, `Round 1`, `B0 -> B1 -> B2 -> B3 -> B4`）执行完成全部 4 组 × 8 序列（`7,565` 帧）离线前段配对稳定性审计与双独立只读审阅后停机。**纯 CPU 执行（`CUDA_VISIBLE_DEVICES=""`, `gpu_probed = false`, `0.0 GPUh`, 阶段累计耗时 `210.249s` / 端到端跨度 `359.161s = 5.99m <= 240m`, 最高进程峰值 RAM `1.0529 GiB <= 16.0 GiB`, 新增磁盘 `0.0155 GiB <= 3.0 GiB`）**，含 1 次允许的非科学代码修复重试（`s41b_b2_r1` 因 `s41b_matcher.py` 将 `float32` 相似度矩阵提前转 `float64` 致 `dt0020 α=0.65` 差 `1 TP` 而按门停机并保留失败日志与 `r1` 导出；保持 `similarity` 原生 `float32` 后 `B1_r2 -> B2_r2 -> B3_r1 -> B4_r2` 全部通过）。`S21–S40` 及 `S41-A`（`3c837d04...`）100% 未改动，零触碰 GPU、`val25`、`test35`、`SportsMOT` 或 `MOT17`，未自动 `commit/push`。
- **工程锁、正负对照与公式一致性（`100% PASS`）**：
  - **`B0` 锁定与前置一致**：锁定 S41-A 回执与 S40 24 份源预测，生成并锁死 `32` 份 `{R0, X0, R3, X3}`（每组 `78,549` 行，前段 `1..floor(T/2)` 逐字节不变、后段仅替换第 3–6 列）；确认 TrackEval（`MOTIP/TrackEval ffc0e905` 与 S40 一致）ID 映射、GT 及前段逐元素 `similarity_scores` 100% 相等；
  - **`B1` 与 `B3` 对照**：空帧、平分（`gap=0.0`）、矩形 `2×3 / 3×2`、重复 ID 报错、`1×1` 不可行（`+inf`）及 2 帧无平分严格正对照（`witness_2f`: 第 1 帧严格由 `ID 1` 换为 `ID 2`）全过；4 项负对照（`identity_copy`, `prefix_only`, `frozen_global_alignment`, `clear_prefix`）全部 **`0` 变化**（`0 / 40,734`）；
  - **`B2` 双重对齐**：官方 TrackEval `R0 == S40 A0` 与 `R3 == S40 M3`（`2 + 16` 组）**偏差 `0.0`**；独立匹配器与官方 TrackEval 在 `4 × 9 × 19 = 684` 个阈值单元上 **`TP/FN/FP` 差 `0`、`DetA/AssA/HOTA` 差 `0.0`**。
- **核心实际结果（`motion_dev8`, `α = 0.50`, 前段 `40,734` GT 目标帧）**：
  - **官方全片参照**：`R0 = 56.827003`, `X0 = 59.767801 (+2.940798)`, `R3 = 61.926651`, `X3 = 62.482983 (+0.556332)`；
  - **主比较 `R0 vs X0`（`α = 0.50`）**：严格换配 **`0 / 36,154`（`0.000000 / 1000`）**、非严格平分 `0`、存在严格换配序列数 **`0 / 8`**、仅退出 `1` 次与进入 `4` 次，前段诊断 `AssA` 由 `67.195605 -> 67.190937`（`Δ = -0.004668` 百分点，`|Δ| < 0.10`）；且全 `19` 阈值 `0.05..0.95` 上 `R0 vs X0` 均保持 **`0` 异 ID 换配**（`diff_id = 0`）；
  - **次比较 `R3 vs X3`（`α = 0.50`）**：严格换配 **`0 / 37,897`（`0.000000 / 1000`）**、`0 / 8` 序列、退出 `2` 次与进入 `4` 次，前段诊断 `AssA` `68.606872 -> 68.600778`（`Δ = -0.006094`）；仅在低阈值 `0.05..0.40` 的 `dt0044` 出现 `1–2` 次（`<= 0.0516 / 1000`），`>= 0.45` 全为 `0`；
  - **前段稳定性证书（`α = 0.50`, 后段仅用共现计数 `K`）**：`R0_vs_X0` 已认证 **`20,825 / 36,155`（`57.60%`）**（`cand>=2` 为 `970 / 2,915 = 33.28%`）、`R3_vs_X3` 已认证 **`21,468 / 37,899`（`56.65%`）**（`cand>=2` 为 `1,228 / 3,768 = 32.59%`），两侧均为 **`0` 证书违反**。
- **冻结 3 项联立门控判定（`0 / 3` 通过 → `STOP_PREFIX_CLAIM_NO_RETUNING`）**，全 `8` 轮留一序列复核均为 `0 / 3`。
- **双独立审阅与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/EXPERIMENT_AUDIT.md) = **`PASS_WITH_CAVEATS`**（`20/20` `artifacts.json` SHA-256 零误差、`0.000e+00` 偏差、`independent_reproduction: NOT_RUN`；披露 `certificates.csv` 逐段行与 `cases.jsonl` 的 `sequence` 字符串列因传参写为 `pair_id`，不影响数值或定位，并与 `motion_dev8` 复用/同轨迹 ID 边界一并公开）；[`CLAIMS_FROM_RESULTS.md`](../../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/CLAIMS_FROM_RESULTS.md) 明确终止固定 `S0` 下前段换配实证路线，同时保留 2 帧数学见证存在性与不外推至独立多跟踪器的边界；
  - **精确下一步**　回传已同步到 `baf446e`，保持停止。按[审查报告](../thesis_paper_pack/06_thesis_and_icml_review_20261215.md)完成学位论文第 4 章边界分析。

[S41-B 权威诊断报告](../../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/README.md) · [实验审计](../../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/CLAIMS_FROM_RESULTS.md) · [S41 任务书](S41_HOTA_PREFIX_AUDIT_TASK.md) · [S41 冻结协议](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)

## 历史执行记录

<!-- S41A_RUNTIME_HANDOFF -->
## 2026-12-15 · 当前状态：S41-A 已有证据只读补交已完成并停机（`A_PASS_STOP_FOR_REVIEW` · 纯 CPU `0.000 GPUh` · **S41-B 尚未获批执行**）

- **状态声明**：服务器端已拉取 `origin/main`（`HEAD = 6b50ece`），严格按 [`S41_HOTA_PREFIX_AUDIT_TASK.md`](S41_HOTA_PREFIX_AUDIT_TASK.md) 与 [`s41_hota_prefix_audit_v1_20261215.yaml`](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)（`version: 1`, `A_ONLY`）完成 **S41-A（`A0 -> A1 -> A2`）** 只读核验与导出后停机：**`CUDA_VISIBLE_DEVICES=""`、`gpu_probed = false`、`0.0 GPUh`、`1.398s`（`<= 30m`）、峰值 RAM `1.0497 GiB <= 2.0`、未读 GT、未重跑 TrackEval/推理/训练、未修改 S40 原件，亦未启动 S41-B 或自动 `commit/push`**。原 S40 `M3` 机制路线仍保持 **`STOP_MECHANISM_ROUTE_NO_RETUNING`**。
- **A0 & A1 核验结果（`PASS`）**：
  - **四份 S40 服务器源 JSON 与清单/切分哈希锁定**：`artifacts.json`（`4,711 B`, `25a800871aabd986ea256005d4ccf11c2c85924bc9b301f93fb6cdf9e848ac89`）、`score_summary.json`（`58,747 B`, `4a3284a280dfab1064c190e493b5eee8bb323fd8e5cb2454e814a73182432b66`）、`fit_summary.json`（`10,928 B`, `71a3abb16f711c4c1409f35ee25ee148a0aa1b056ba541cfac7eefcb8950fe0a`）、`lock_summary.json`（`6,615 B`, `03c622ef8f0e59810df1bbb03e892d80862a2c1d4ac963229e13eb538a0ede52`）、`reconciliation_id_maps.json`（`16,441 B`, `5f784d711f6d4ca696be21ace37b0f5e406c1d1641afcdad2b10c63ed280ad4a`）及切分 `dd0b7fef...` 100% 匹配协议与 `artifacts.json`；
  - **56 份预测文件与 CSV 复核**：`s41_extract_s40.py` 与 `s41a_verify_and_export.py` 实测 `aggregate_metrics.csv`（`7/7` 行, `diff=0.0`）、`per_sequence_metrics.csv`（`56/56` 行, `diff=0.0`）全过；`56/56` 预测 `.txt` SHA-256 与 `locked_prediction_sha256` 逐一吻合（`all_predictions_verified = true`），每臂 **`78,549` 行**、帧号严格在 `[1, seqLength]`、`0` 重复 `(frame, id)` 键，且全 `8/8` 序列在全部 `7` 臂间保持完全一致的 `(frame, id, score)` 顺序；
  - **既有 `clear_overlap` 分组汇总**：`A0`（`idsw=630, after_gap=504, consecutive=126, high_overlap_iou030=430`）、`A1`（`681 / 505 / 176 / 464`）、`SCALE`（`637 / 510 / 127 / 442`）、`MIX`（`925 / 484 / 441 / 667`）、`LIN22`（`943 / 552 / 391 / 715`）、`NO_CONTEXT`（`816 / 502 / 314 / 587`）、`M3`（`814 / 505 / 309 / 585`），精准确认 `A0/M3/MIX idsw = 630/814/925`、`A0/M3 after_gap = 504/505`（S38 参考口径）与 `consecutive = idsw - after_gap`。磁盘上**无**逐事件 CLEAR 表或 `after_gap × high_overlap_iou030` 交叉表（仅分组整型计数）。
- **后续状态**　A 已于提交 `092e81a` 回传并通过研究端复核。B 仅在用户明确下发后执行。

[S41-A 工程补交报告](../../reports/engineering/s41a_s40_existing_evidence_20261215/README.md) · [提取 JSON](../../reports/engineering/s41a_s40_existing_evidence_20261215/evidence/s40_existing.json) · [预测与键序校验](../../reports/engineering/s41a_s40_existing_evidence_20261215/evidence/prediction_checks.json) · [S41 任务书](S41_HOTA_PREFIX_AUDIT_TASK.md) · [S41 冻结协议](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)

## 历史执行记录

<!-- S41_DESIGN_ONLY_ARCHIVE -->
- **S41 2026-12-15 立项记录**：[S41 任务书](S41_HOTA_PREFIX_AUDIT_TASK.md)、[`s41_hota_prefix_audit_v1_20261215.yaml`](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml) 与 [查新研究笔记](../research/s41_icml_evaluation_novelty_20261215.md)（A 已完成并停于 `A_PASS_STOP_FOR_REVIEW`；B 仍待独立授权）。

<!-- S40_RUNTIME_HANDOFF -->
## 2026-12-15 · 已结束 S40（`COMPLETED` · 门控 `STOP_MECHANISM_ROUTE_NO_RETUNING` · 纯 CPU `0.000 GPUh`）

- **状态声明**：服务器端已拉取 `origin/main`（`HEAD = a905de4`），新建隔离 CPU 入口 `scripts/s40_{common,controls,score,run}.py` 并按冻结协议 [`s40_m3_output_controls_v1_20261215.yaml`](../../manifests/protocols/s40_m3_output_controls_v1_20261215.yaml)（`version: 1`, `Round 1`, `LOCK -> FIT -> SCORE -> EXPORT`）完成全部 7 臂 × 8 序列（`7,565` 帧）评测与双独立只读审阅后停机。**纯 CPU 执行（`CUDA_VISIBLE_DEVICES=""`, `0.0 GPUh`, `0.3549 CPUh`, `319.402s` 累计阶段耗时 / `6.65m` 跨度 `<= 240m`, `0.0262 GiB <= 5.0 GiB` 新增磁盘）**，含 1 次允许的非科学导出重试（`s40_export_r1` 因 `uv` `sam2` 环境无 `pip` 模块报错，原失败记录与已有 `LOCK/FIT/SCORE` 产物均完整保留，由 `s40_export_r2 --export-only` 修复导出）；**`S21–S39`、`s36_amodal.py`、`m3_train32.pt` 100% 不可变**，物理 GPU `0/5` 零触碰，零触碰 `val25` / `test35` / `SportsMOT` / `MOT17`，未自动 `commit/push`，**严守协议不扩展至 Round 2 / 3 种子 / `val25` / `test35` / GPU**。
- **Stage LOCK & 合成单测（`PASS`）**：锁定 `train32`（32 段 / `34,231` 帧 / `259,811` 对 / `16,385` 非干净代理样本）与 `dev8`（8 段 / `7,565` 帧 / `81,099` GT 框-帧），通过后备解、裁剪上下界、零残差与 `M3` 锚点精确复核（`HOTA = 61.926651`, `IDSW = 814`, 全指标偏差 `0.0`）；7 臂 `dev8` 预测文件（每臂 `78,549` 行）完全锁死相同的 `(frame, tid, score)` 键序。
- **Stage FIT & SCORE（`motion_dev8`, `COMBINED_SEQ`, `seed=73`）**：
  - `A0`：`56.827003 HOTA` (`71.098536 DetA / 45.848048 AssA / 59.430748 IDF1 / 78.783955 MOTA / 630 IDSW / 7013 FP / 9563 FN / 2085 Frag`)；
  - `SCALE`（2 标量：`w=1.027957, h=1.002385`）：`57.234681 HOTA` (`46.067926 AssA / 637 IDSW`)；
  - `A1`：`57.514518 HOTA` (`46.008769 AssA / 681 IDSW`)；
  - `LIN22`（`92` 参数，`8,128` 步）：`60.792071 HOTA` (`77.796882 DetA / 47.801259 AssA / 60.893967 IDF1 / 943 IDSW`)；
  - `M3`（`12,292` 冻结参数）：`61.926651 HOTA` (`79.838884 DetA / 48.253384 AssA / 61.140760 IDF1 / 87.952996 MOTA / 814 IDSW / 3203 FP / 5753 FN / 1538 Frag`)；
  - `NO_CONTEXT`（置零 `roll_wh=(0,0)` 与 `nbr_box=None`，`11,812` 实际梯度参数）：`61.987484 HOTA` (`79.963434 DetA / 48.264560 AssA / 61.140760 IDF1 / 816 IDSW / 3191 FP / 5741 FN`)；
  - **最强简单对照 `C = MIX`**（1 标量 `alpha=0.907653`，有检测时 `modal + alpha*(det-modal)`）：**`63.122654 HOTA` (`82.406479 DetA / 48.508042 AssA / 61.422630 IDF1 / 89.705175 MOTA / 925 IDSW / 2437 FP / 4987 FN / 1300 Frag`)**，`8/8` 序列全胜 `M3`。
- **冻结 5 项联立门控判定（`0/5` 通过 -> `STOP_MECHANISM_ROUTE_NO_RETUNING`）**：
  - `M3 - MIX`：`HOTA = -1.196003 (< +0.50 FAIL)`、`AssA = -0.254658 (< 0.0 FAIL)`、`IDF1 = -0.281870 (< 0.0 FAIL)`、`strict_seq_wins = 0/8 (< 6/8 FAIL)`；
  - `M3 - NO_CONTEXT`：`HOTA = -0.060833 (< +0.20 FAIL)`；
  - **逐 GT 逐帧 CLEAR 对账（`81,099` 个 GT 目标帧）**：`M3 vs MIX` 净 `new_idsw - removed_idsw = 120 - 231 = -111` 精确等于官方 `ΔIDSW = -111`（`M3 vs A0` 为 `390 - 206 = +184`），`MIX` 多出 `1,042` 帧仅基线匹配（`M3` 仅 `276` 帧）。这两个统计量不足以解释全部净增切换。GT 11 的例子显示同一换号可相差一帧，净差为零，详见[研究端复核](../thesis_paper_pack/06_thesis_and_icml_review_20261215.md#review-s40)。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/EXPERIMENT_AUDIT.md) = **`PASS_WITH_CAVEATS`**（`17/17` `artifacts.json` SHA-256 零误差、`0.000e+00` CSV 偏差、仅标明 `dev8`/`train40` 重叠、单种子 `73`、`--export-only` 下 `ru_maxrss` 范围限制与 `independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/CLAIMS_FROM_RESULTS.md) 明确撤回固定 `S0` 下 `M3` 相对 `MIX` 与显式上下文净增益的必要性主张，同时保留“仅否证固定 `S0` 特定后处理头”的范围边界；
  - **精确下一步**：研究端已复核回传 `a5f44bc`。仅提取服务器已生成的 `score_summary.json` 中 `clear_overlap` 字段，检查 A0、M3、MIX 的间隔后切换与高重叠计数。若无则记缺失。按 `STOP_MECHANISM_ROUTE_NO_RETUNING` 停止，不追加评测或训练。硕士论文按[表 13](../thesis_paper_pack/02_master_metrics_and_tables.md#s40)写入强对照和身份代价。

[S40 权威诊断报告](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/README.md) · [实验审计](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/CLAIMS_FROM_RESULTS.md) · [S40 任务书](S40_M3_OUTPUT_CONTROLS_TASK.md) · [S40 冻结协议](../../manifests/protocols/s40_m3_output_controls_v1_20261215.yaml)

## 历史任务归档

<!-- S40_DESIGN_ONLY_ARCHIVE -->
- **S40 前置立项记录**：[S40 任务书](S40_M3_OUTPUT_CONTROLS_TASK.md) 与 [`s40_m3_output_controls_v1_20261215.yaml`](../../manifests/protocols/s40_m3_output_controls_v1_20261215.yaml) 原于 2026-12-15 立项为 `DESIGN_ONLY_NOT_RUN` 候选任务，现已按 `Round 1` 完整执行并以 `STOP_MECHANISM_ROUTE_NO_RETUNING` 归档。

<!-- S39_REV2_RUNTIME_HANDOFF -->
## 已结束 · S39-rev2（`Round 2 / 2`，`STOPPED_AT_STAGE_A1_DIAGNOSTIC`，`dev8` 精度门 `31.993 < 57.827`，`Stage B/C/D SKIPPED`）

- **状态声明**：服务器端已拉取 `origin/main`（`HEAD = f8b9a50`）并按冻结协议 [`s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml`](../../manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml)（`version: 2`, `Round 2 of 2`）执行 **Stage A0 → Stage A1 → Stage E（止损诊断导出与双独立只读审阅）** 后停机。**总耗 `2.776h`（`9,995.31s <= 9.5h`）/ `5.490 GPUh`（`<= 45.0`）/ `0.215 GiB` 新增磁盘（`<= 25.0`）**；`35/35` 守卫严格使用物理 GPU `{1,2,3,4,6,7}`（GPU `0/5` 零触碰），四环境（`mot-det 310 / sam2 38 / dfine 59 / sam31 70`）、`third_party/sam3 (e5c4f025)` 与 `S21–S39 v1` 100% 不可变，**`0` Token 泄露**、零触碰 `val25` 与盲测 `test35`，未自动 `commit/push` 或生成/上传任何 ZIP。
- **Stage A0 & 工程运行修复（`PASS`）**：
  - AST 锁定上游 `Sam3MultiplexTracking.propagate_in_video` 有效阈值为 `score_threshold_detection` 与 `new_det_thresh = max(0.65, th)`；
  - 合入三项严格隔离运行端工程修复（零改动 `third_party/sam3` 源码或模型权重；首轮 OOM/崩溃日志均保留于 `guards/`）：（1）`t - 10` 无损滑动窗口 + 每百帧清扫老帧 CPU offload 与 `expandable_segments:True`（`dancetrack0004` `200f` 与原版 `789/789` 行 `exact_equal=True`）；（2）Step 4 移除前 `obj_ptr` 捕获；（3）`_safe_remove_objects` 空桶误重置保护。
- **Stage A1 密集人群压测与 `motion_dev8` 阈值校准（零 `val25` 窥探）**：
  - **硬件门全过**：40 人并发 `dancetrack0020`（GPU 1, `bs=2`）峰值显存 **`12.285 GiB <= 22.0`**（`20,345/20,345` 真实 `obj_ptr`）；全 `dev8` 最高峰值 `14.101 GiB`（1203 帧 `dt0044`）；6 卡 `train40+val25` 投影 **`1.357h <= 4.0h`**；全 24 次 `dev8` 推理 **`293,173/293,173` 真实 256d `obj_ptr`（`0` 零填充）**、`0` 非有限值。
  - **`motion_dev8`（`8` 段 / `7,565` 帧）官方 TrackEval + CLEAR 实测**：
    - `th=0.50`：`M31_A0 = 31.871`（`51,838 FP / 31,613 FN / 2,217 IDSW`）→ `M31_A2_ZS = 35.396`（**`+3.525` HOTA**）；
    - `th=0.60`：`M31_A0 = 30.715`（`53,990 FP / 32,850 FN / 2,352 IDSW`）→ `M31_A2_ZS = 33.989`（**`+3.274` HOTA**）；
    - **胜出 `th=0.70`**：`M31_A0 = 31.993`（`36.518 DetA / 28.484 AssA / 31.850 IDF1 / 1.496 MOTA / 2,043 IDSW / 43,177 FP / 34,666 FN`）→ **`M31_A2_ZS = 35.061`**（**`+3.069` HOTA / `+5.395` DetA / `-6,866` FP & FN**）。
  - **门控与止损结论（`GATE_FAIL`: `31.993 < 57.827`）**：开放词 `"person"` 在干净 6 人段 `dt0024` 取得 `86.769 -> 91.420 HOTA`，但在密集重遮挡舞者段（`dt0044/53/20`）因持续重条件新生框造成 `43,177–53,990` 虚警与高漏检，整体较 `S36_A0_dev8 = 56.827` 低 `-24.834`；按 `on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT` 严格跳过 `Stage B/C/D`。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/EXPERIMENT_AUDIT.md) = **`PASS_WITH_DISCLOSURES`**（`25/25` `artifacts.json` SHA-256 零误差、`0.000e+00` CSV 偏差、`35/35` 守卫排除 GPU `0/5`、`independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/CLAIMS_FROM_RESULTS.md) 明确界定 `SAM 3.1` 显存/FP 边界与 `12K M3` 零样本跨代增益；
  - **精确下一步**：请用户审阅本轮代码与报告并确认是否 `git commit/push`；依 `Round 2 of 2` 终局原则终止开放词 `"person"` `SAM 3.1` 路线，保留 Phase 1（`61.80`）+ Phase 2A（Apache 2.0 `SAM 2.1 + 12K M3 + ST-IDC`, DanceTrack `test35 = 73.5`, SportsMOT `val45 = 78.63`）作论文主干贡献（后续仅可选验证检测框条件化 `SAM 3.1` 扩展）。

[权威报告](../../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/README.md) · [实验审计](../../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/CLAIMS_FROM_RESULTS.md) · [S39-rev2 任务书](S39_REV2_SAM31_MULTIPLEX_VAL25_AND_TEST35_TASK.md) · [S39-rev2 冻结协议](../../manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml)

---

<!-- S39_REV2_DESIGN_READY -->
## 前序立项 · S39-rev2 校准版 `SAM 3.1 Object Multiplex` + 即插即用 `12K M3` & `478K ST-IDC`（`DanceTrack val25` 7 臂 × 3 种子 + 条件盲测 `test35`）已冻结立项（`DESIGN_READY_NOT_RUN` · `Round 2 / 2` 终局轮）

- **状态声明**：研究端结合 S39 v1（`HEAD = 9f14b32`, `AUDIT = PASS`）的精确止损归因，经用户批准于 2026-12-14 冻结 **S39-rev2（`s39_rev2_sam31_multiplex_val25_and_test35_20261214`, `version: 2`, `Round 2 of 2`）**。**尚未在服务器执行、尚未产生新指标、未执行自动 `git commit/push`。**
- **相比 S39 v1 的两项精准修订（零重训 `SAM 3.1`、四环境不可变、零 `val25` 调参）**：
  1. **密集人群显存压测 + 安全批大小**：将 `batched_grounding_batch_size` 与 `postprocess_batch_size` 从 `4` 降至 `2`（若 `> 21.0 GiB` 或 OOM 自动回退 `1`），先在物理 GPU 1 上用 `train40` 最拥挤序列（`dancetrack0020` 及最大并发 GT 序列）验证 `<= 22.0 GiB` 与 `0 OOM`；
  2. **零泄露 `motion_dev8` 阈值校准替代单序列 `62.0` 门**：在 `motion_dev8`（`8` 段 / `7,565` 帧）上 6 卡并行扫描 `default_output_prob_thresh in {0.50, 0.60, 0.70}` 抑制开放词 `"person"` 背景 FP，按 `M31_A0` HOTA 锁定最优阈值，过门条件对齐历史 `S36_A0_dev8`（`>= 56.827 + 1.00 = 57.827`），胜出阈值的 `8` 份 `dev8` 缓存直接复用至 Stage B；
  3. **完整全库与盲测闭环（Stages B → C → D → E）**：复用已验 `envs/sam31 (70)`、`sam3.1_multiplex.pt (sha256: 0567debe...)`、`third_party/sam3 (e5c4f025...)` 与冻结 `SAM 2.1` `12K M3`（`m3_train40.pt`），新建隔离脚本 `scripts/s39r2_*.py`（不修改 `s39_*.py`）；在 `train40` 训 3 种子 `{13, 37, 73}` `12K M3` + `478K ST-IDC`（真实 256 维 `obj_ptr`），在未见 `DanceTrack val25` 评测 **7 臂 × 3 种子**（透明披露 `SAM 3.1` 原生 `hotstart_delay=15` 与 Meta 协议隔离），过晋级门（`M31_A2_INDOMAIN >= M31_A0 + 1.00` 且 `max >= 72.00`）条件打包 **4 份盲测 `test35` ZIP** 至 `/media/imc/data/mot-data/submissions/s39_rev2/`（**绝不自动上传**），完成后执行双独立只读审计停机。
- **硬件与预算硬顶**：物理 GPU `0/5` 永久禁碰，仅用 `{1,2,3,4,6,7}` UUID；四环境（`mot-det 310 / sam2 38 / dfine 59 / sam31 70`）与 `S21–S39 v1` 100% 不可变；硬顶 **`<= 9.5h` / `<= 45.0 GPUh` / `<= 25.0 GiB` / `<= 22.0 GiB` VRAM**（预估 `~2.0–2.5h`）。
- **精确下一步**：待用户确认 `git commit/push` 后，交由服务器端拉取 `origin/main` 并按 S39-rev2 任务书自动执行至 Stage E 停机。

[S39-rev2 任务书](S39_REV2_SAM31_MULTIPLEX_VAL25_AND_TEST35_TASK.md) · [S39-rev2 冻结协议](../../manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml)

---

<!-- S39_RUNTIME_HANDOFF -->
## 前序阶段 · S39 v1 已完成 Stage A0/A1 止损导出并停机待审（`STOPPED_AT_STAGE_A1_DIAGNOSTIC` · 审计 `PASS` · Stage A1 `59.504 < 62.0` 触发停机 · `Stage B/C/D SKIPPED` · `Round 1 / 2`）

- **状态声明**：服务器端已同步 `origin/main`（`HEAD = f09771c`）并按冻结协议 [`s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml`](../../manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml)（`version: 1`, `Round 1 of 2`）完成 **Stage A0 → Stage A1 → Stage E（止损诊断导出与双独立只读审阅）** 后停机。**总耗 `0.118h` 墙钟 / `0.121 GPUh` 卡时 / `7.408 GiB` 新增磁盘（含 `envs/sam31 = 7.276 GiB`、`third_party/sam3 = 0.128 GiB`、`RUN = 0.004 GiB`，峰值显存 `21.622 GiB <= 22.0 GiB`）**；`5/5` 守卫（`3 FAILED` 早期兼容/OOM 试跑 `a0_unit_g1_r1/r2`、`a1_smoke_dt0004_g1_r1` 均已保留）仅使用物理 GPU `1`（GPU `0/5` 零触碰），`mot-det (310)` / `sam2 (38)` / `dfine (59)` 与历史 `S21–S38` 100% 不可变，**0 Token 泄露**、未触碰 `val25` 其余 24 段及盲测 `test35`，未自动 `commit/push` 或上传 CodaBench，未启动 S40 / Round 2。
- **Stage A0 验收（`PASS`）**：
  - 锁定用户上传权重 `/media/imc/data/mot-data/weights/sam31/sam3.1_multiplex.pt -> /media/imc/data/mot-data/facebook__sam3.1_main/sam3.1_multiplex.pt`（`3,502,755,717` 字节，`sha256: 0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`，`Meta_SAM_License_User_Approved_Gated_Weights`）与官方代码 `/media/imc/data/mot-data/third_party/sam3`（commit `e5c4f025d249bee7882e25251e6c331f3830d101`），在隔离环境 `/media/imc/data/mot-data/envs/sam31`（`70` 包、`torch 2.10.0+cu128`）中完成集成；
  - 经 24 GiB 适配（`use_fa3=False` 回退 SDPA、`max_num_objects=128`、`batched_grounding_batch_size=4 / postprocess_batch_size=4`、以及兼容 `init_state` 签名与 `max_frame_num_to_track` 边界）后，GPU 1 `30` 帧单测（`109` 行）验证 **真实 `256` 维 `obj_ptr` 提取成功**（`109/109`, `0` 零填充）、`22` 维特征全有限、`ST-IDC` 同批 2-环防护单测通过。
- **Stage A1 冒烟与门控结果（`GATE_FAIL`: `59.504 < 62.0` -> 严格停机）**：
  - GPU 1 实测完整 `dancetrack0004`（`1,203` 帧）：`peak_vram_gib = 21.622 <= 22.0`（**PASS**）、`4.303 FPS` 推算 6 卡 `train40+val25` `0.724h <= 4.0h`（**PASS**）、**`4,854/4,854` 真实 256d `obj_ptr` 提取**、`non_finite_events = 0`；
  - **`M31_A0_NATIVE_SAM31` HOTA = `59.504` (`75.667 DetA / 46.960 AssA / 63.072 IDF1 / 82.338 MOTA / 22 IDSW / 528 FP / 260 FN / 117 Frag`)**，未达到预注册 `>= 62.0` 门槛；严格执行 `on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT`，完整跳过 `Stage B / C / D`。
  - **关键机制定位（含 CPU 缓存只读诊断）**：
    1. 核查历史 `S36-rev2` 同序列 `dancetrack0004` 实测锚点：`A0_S0_PERSISTENT_SAM2 = 57.997 HOTA (78.687 DetA / 42.912 AssA / 212 FP / 343 FN)`——`M31_A0` 实际已超 `S36 A0` **`+1.507 HOTA` 与 `+4.048 AssA` / `-83 FN`**，协议中预设 `62.0` 门相对 `dt0004` 自身难度偏高；但 SAM 3.1 开放词 `"person"` 引入额外背景检出（`4,854` 预测框 vs `4,586` GT 框，`+268` 多余框）使 `FP = 528` 拉低 `DetA`。
    2. 零额外耗卡、基于缓存 `stage_a1/cache/dancetrack0004.npz` 的只读 CPU 诊断显示：**零样本跨代迁移 `M31_A2_M3_ZERO_SHOT_SAM2 = 61.279 HOTA (79.404 DetA / 47.369 AssA / 64.513 IDF1 / 87.048 MOTA / 22 IDSW / 420 FP / 152 FN / 65 Frag)`**，较 `M31_A0` **`+1.775 HOTA / +3.737 DetA`（同时消减 `108` FP 与 `108` FN）** 并明显胜过 `M31_A1_RULE_CTRL = 59.754`；但仅属 `N=1` 诊断信号，不替代 Stage A1 止损门，且未测试密集人群（`max_obj > 15`）显存上限（`dt0004` 仅 `max_obj=7` 已占 `21.622 GiB`）。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/EXPERIMENT_AUDIT.md) = **`PASS`**（初审发现并已修复 `s39_report.py` 磁盘路径统计偏差 `0.004 -> 7.408 GiB`；`19/19` `artifacts.json` SHA-256 零误差、`5/5` 守卫排除 GPU `0/5`、`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/CLAIMS_FROM_RESULTS.md) 严格界定了 `SUPPORTED`（24 GiB 运行包络 & FP 诊断）、`PARTIALLY_SUPPORTED_SINGLE_SEQ_DIAGNOSTIC`（1 段零样本 M3 `+1.775` 信号）与 `NOT_RUN / NOT_CLAIMED`（`val25 / test35 / ST-IDC`）；
  - **精确下一步**：由研究端审阅 S39 止损与诊断结果并确认 `git commit/push`；若发起 **`S39-rev2`（`Round 2 / 2`）**，应先在新版协议中修订两点再重跑：1）用 `motion_dev8`（对标 `S36 A0` 基线）+ 拥挤序列显存压力测试（验证 `max_obj >= 20` 是否突破 `22.0 GiB`）替代单一 `dt0004 >= 62.0` 门；2）针对开放词 `"person"` `FP=528` 做 `det_thresh / confirmation` 或检测先验抑制消融（零碰 `val25`）。

[权威报告](../../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/README.md) · [实验审计](../../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/CLAIMS_FROM_RESULTS.md) · [S39 任务书](S39_SAM31_MULTIPLEX_AMODAL_M3_DANCETRACK_TASK.md) · [S39 冻结协议](../../manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml)

---

<!-- S39_DESIGN_READY -->
## 历史立项 · S39 `SAM 3.1 Object Multiplex` + 即插即用 `12K M3` & `ST-IDC` 跨代基础模型扩展已冻结立项（`DESIGN_READY_NOT_RUN`）

- **状态声明**：用户已正式获批并取得 Meta **`SAM 3.1`（`facebook/sam3.1`, `sam3.1_multiplex.pt`）** 权重；在保持 Phase 1（`B2_PAFPN_RT` `61.80 test35`）与 Phase 2A（100% Apache 2.0 `SAM 2.1`，`DanceTrack test35 = 73.5` / `SportsMOT val45 = 78.63`）100% 封板不可变的前提下，研究端于 2026-12-14 冻结基础模型代际扩展实验 **S39（`s39_sam31_multiplex_amodal_m3_dancetrack_20261214`, `version: 1`, `Round 1 of 2`）**。**尚未在服务器执行、尚未产生新指标、未执行自动 `git commit/push`。**
- **核心设计（零重训 `SAM 3.1`、零改动历史三环境、零泄密、零 `val25` 调参）**：
  1. **Stage A0 → A1（环境隔离 + 权重锁定 + GPU 1 冒烟）**：新建隔离环境 `/media/imc/data/mot-data/envs/sam31` 与 `third_party/sam3`（`mot-det 310 / sam2 38 / dfine 59` 零改动）；优先使用 `/media/imc/data/mot-data/weights/sam31/sam3.1_multiplex.pt` 或服务器已有 HF 认证下载（严禁向 Git/日志写 Token）；在 GPU 1 `dancetrack0004` 验证显存 `<= 22.0 GiB`、6 卡投影 `<= 4.0h`、`M31_A0 >= 62.0 HOTA`；
  2. **Stage B → C（DanceTrack `val25` 7 臂 × 3 种子 `{13, 37, 73}`）**：6 卡并行缓存 `train40 / val25` `SAM 3.1` 遥测，受控评测 `M31_A0_NATIVE_SAM31`、`M31_A1_RULE_CTRL`、**零样本跨代迁移 `M31_A2_M3_ZERO_SHOT_SAM2`**（直接套用 `SAM 2.1` 训出的 `12K M3`）、域内 `M31_A2_M3_INDOMAIN (3-seed)`、`M31_A3_KIN`、`M31_A4_ST_IDC`、`M31_A5_SPLIT`；
  3. **Stage D → E（条件打包盲测 `test35` 4 包冲 `80–84+`）**：若 `M31_A2_INDOMAIN >= M31_A0 + 1.00` 且最佳 `val25 >= 72.00`，自动打包 4 份盲测 `test35` ZIP（`M31_A0 / M31_A2_ZS / M31_A2_INDOMAIN / 最优连轨臂`, `seed=73`）至 `/media/imc/data/mot-data/submissions/s39/`（**绝不自动上传**），完成双独立只读审计后停机。
- **硬件与预算硬顶**：物理 GPU `0/5` 永久禁碰，仅用 `{1,2,3,4,6,7}` UUID；硬顶 **`<= 9.5h` / `<= 45.0 GPUh` / `<= 25.0 GiB`**。
- **精确下一步**：待用户确认提交推送并在服务器放置 `sam3.1_multiplex.pt`（或登录 `hf auth login`）后，交由服务器端开跑 S39。

[S39 任务书](S39_SAM31_MULTIPLEX_AMODAL_M3_DANCETRACK_TASK.md) · [S39 冻结协议](../../manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml)

---

<!-- S38_RUNTIME_HANDOFF -->
## 前序阶段 · S38 已完成收口并停机待审（`COMPLETED_PARTIAL_OR_NEGATIVE_GATES_WITH_CLOSURE` · 审计 `PASS` · Stage B 负门控跳过 `C1/D/C2` · Phase 2 四图与冷备 `PASS`）

- **状态声明**：服务器端已按冻结协议 [`s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml`](../../manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml)（`version: 1`, `HEAD = 1930173`, `Round 2 / 2`）完成 **Stage A0 → B → C1(跳过) → D(跳过) → C2(跳过) → P → E** 及双独立只读审阅后停机。**总耗 `0.716h` 墙钟 / `2.100 GPUh` 卡时 / `1.180 GiB` 新增磁盘（峰值显存 `8.476 GiB <= 22.0 GiB`）**；`38/38` 守卫（`37 COMPLETED`, `1 FAILED` 首轮单测路径错误 `a0_unit_g1_r1` 已保留）仅使用物理 GPU `{1,2,3,4,6,7}`（GPU `0/5` 零触碰），三环境（`mot-det 310`、`sam2 38`、`dfine 59`）与 `S21–S37` 零改动；未自动 `commit/push`、未自动上传 CodaBench、未启动 S39。
- **Stage A0 验收（`PASS`）**：GPU 1 `dancetrack0004` `297` 步（`1,176` 行）`V2_C0_REF` 与 S36 `S0` 达成 **`0.0` ID/坐标/置信度误差**；`ST-IDC` 2-环防护单测通过；本地只读探测 `SPORTSMOT_TEST_NOT_LOCAL`。
- **Stage B（`DanceTrack motion_dev8` 6 档 `TMS+CoI` 加性消融 · 机制性负结论）**：套用与 `dev8` 严格互斥的冻结 `S36 m3_train32.pt`：
  - `V2_C0_REF_M3`: **`61.926651 HOTA / 48.253 AssA / 61.141 IDF1`**（精确 `0.0` 差对齐 S36-rev2 锚点；`RAW 56.827`）；
  - `V2_C1_PERSIST60_M3`: `60.943651 HOTA`（`-0.983`, `AssA 46.606`, `IDSW 814 -> 880`）；
  - `V2_C2_COI_MEM_M3`: `56.864035 HOTA`（`-5.063`, `AssA 40.939`, `IDSW 1,170`：`tau_mem=2.0 + tau_nu_mem=0.50` 造成 FIFO 记忆饥饿）；
  - **`V2_C3_SELF_COI_M3`**（消融最佳）: **`61.019909 HOTA`**（`+4.156 HOTA / +6.542 AssA` 挽救 `C2`，`1,218` 帧自跟踪并取得全组最高 **`61.358 IDF1`**，但因叠加 `C1+C2` 回归仍 `-0.907 HOTA / -0.772 AssA` 低于 `C0`）；
  - `V2_C4_FULL_QR_M3` / `V2_C5_STRICT_COI_M3`: `54.248 / 54.561 HOTA`（`mb_iou < 0.35` 对人体边界框自然面积过触发 `30,143 / 29,469` 次重提示，虽将 `DetA` 推至 `80.937`、`MOTA` 推至 `89.100`，却大幅破坏时序身份连续性致 `AssA 36.518`）。
  - **门控与边界**：严格依 `on_fail` 跳过 `Stage C1 / D / C2`（零 `val25/test35/val45` 泄露与无效耗卡）；仅否定预注册 `V2_C1..V2_C5` 组合（未否定单独隔离 `self_track` 等温和变体），S36-rev2（`test35 73.5 / 72.8`）与 S37（`SportsMOT val45 78.630`）保持 Phase 2 权威结果。
- **Stage P（Phase 2 论文总装 4 图与冷备校验 · `PASS`）**：
  - 生成 4 张 300-DPI 论文图 [`fig7..fig10.png`](../thesis_paper_pack/figures/)，总计 **`0.6923 MB <= 8.0 MB`**；
  - 构建校验 `/media/imc/data/mot-data/backups/phase2_closure_20261214/mot_thesis_s35_s38_phase2_core_20261214.tar.gz`（**`570` 文件 / `925.69 MiB`**，`tar -tzf = 570`、`LC_ALL=C sha256sum -c OK`，零原图/缓存/环境/密钥）。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/EXPERIMENT_AUDIT.md) = **`PASS`**（`36/36` `artifacts.json` SHA-256 零误差、`12/12` CSV `0.0` 偏差、`38/38` 守卫排除 GPU `0/5`、`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/CLAIMS_FROM_RESULTS.md) 明确界定了 Stage B 负门控归因与 Phase 2 论文收官交付物；
  - **精确下一步**：待用户审阅 S38 机制分析、论文图集 `fig7..fig10` 及冷备清单后，确认是否执行 `git commit/push` 并进入论文终稿收官（保持停机，不自动运行 GPU 任务或上传）。

[权威报告](../../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/README.md) · [实验审计](../../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/CLAIMS_FROM_RESULTS.md) · [S38 任务书](S38_SAM2_TMS_COI_SOTA_AND_PHASE2_CLOSURE_TASK.md) · [S38 冻结协议](../../manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml)

---

<!-- S38_DESIGN_READY -->
## 当前任务 · S38 SAM 2.1 原生 `TMS+CoI` 冲顶（同 `YOLOX-X` 冲 `76–78+ test35` & `SportsMOT 80+`）+ Phase 2 论文总装图集与冷备收官已冻结立项（`DESIGN_READY_NOT_RUN`）

- **状态声明**：研究端结合 S36-rev2 盲测 `test35` 五项指标（`DetA 83.8 / MOTA 91.7` 已全面高于 `SAM2MOT DetA 79.7–80.3 / MOTA 88.5–89.2`，全部 2 分差距仅在 `AssA 64.7 vs 71.3`）与 `scripts/s36_engine.py (L770–857)` 四处源码根因，经用户批准“整夜两边都做”于 2026-12-14 冻结 **S38（`s38_sam2_tms_coi_sota_and_phase2_closure_20261214`, `version: 1`, `Round 2 of 2` 终局轮）**。**尚未在服务器执行、尚未产生新指标、未执行自动 `git commit/push`。**
- **核心设计（零检测重训、零 `DINOv2`、零 Meta 受限权重、100% Apache 2.0/MIT）**：
  1. **Part 1（Stages A0 → B → C1 → D · `DanceTrack` 原生 `S0_V2_TMS_COI` 破局）**：用 SAM 2.1 原生信号落地四大升级——`t_lost=60` 长遮挡持久传播、`CoI` 前景独占+高 Logit 记忆写入防污染、Logit 驱动自跟踪（打破 `unmatched_det_frames > 2` 过早静音）与无遮挡质量重构。先在未见 `motion_dev8` 上做 6 档加性消融（`V2_C0_REF .. V2_C5_STRICT_COI`，零碰 `val25`），过门（`M3 HOTA >= V2_C0 + 0.50` 且 `AssA` 净增）后在 `DanceTrack val25` 跑 6 臂 3 种子 `{13, 37, 73}`，过晋级门（`max >= 69.50` 或 `V2_A2_ONLINE >= 68.00`）条件打包 **4 份盲测 `test35` ZIP**（`V2_A0 / V2_A2_ONLINE / V2_A3_KIN / 最佳 V2_ST_IDC`, `seed=73`）至 `/media/imc/data/mot-data/submissions/s38/`（**绝不自动上传**）；
  2. **Part 2（Stage C2 · `SportsMOT val45` `S0_V2` 冲 `80+`）**：只读复用 S37 已验 `SportsMOT D-FINE-X` 缓存（`tau_det=0.55`），评估 `SP_V2_A0..A5` 7 臂 3 种子（含零样本 DanceTrack `V2 M3`），若本地存在 `SportsMOT test` 同步条件打包（零下载、绝不自动上传）；
  3. **Part 3（Stage P · 无论 B/C1 过门与否必执行）**：严格从已审阅 CSV/JSON 生成 4 张 300-DPI Phase 2 论文高清图（`docs/thesis_paper_pack/figures/fig7..fig10.png`, 总 `<= 8.0 MB`），并打包校验 `/media/imc/data/mot-data/backups/phase2_closure_20261214/mot_thesis_s35_s38_phase2_core_20261214.tar.gz` + `SHA256SUMS.txt`；随后完成 Stage E 双独立只读审计停机。
- **硬件与预算硬顶**：物理 GPU `0/5` 禁碰，仅用 `{1,2,3,4,6,7}` UUID；`mot-det (310)` / `sam2 (38)` / `dfine (59)` 三环境零改动；`S21–S37` 零覆写；硬顶 **`<= 9.0h` 墙钟 / `<= 42.0 GPUh` / `<= 25.0 GiB`**（预估 `~3.5–4.5h`）。
- **精确下一步**：待用户确认提交推送后交由服务器端新建 `scripts/s38_*.py` 整夜自动执行至 Stage E 停机。

[S38 任务书](S38_SAM2_TMS_COI_SOTA_AND_PHASE2_CLOSURE_TASK.md) · [S38 冻结协议](../../manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml)

---

<!-- S37_RUNTIME_HANDOFF -->
## 前序阶段 · S37 已完成收口并停机待审（`COMPLETED_PARTIAL_OR_MIXED_GATES` · 审计 `PASS` · 支柱 1 `PASS` · 支柱 2 `A1 FAIL -> 跳过 C1/D` · 支柱 3 `SportsMOT val45 PASS`）

- **状态声明**：服务器端已按冻结协议 [`s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml`](../../manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml)（`version: 1`, `HEAD = e9df8b1`）新建隔离脚本 `scripts/s37_*.py` 与隔离环境 `/media/imc/data/mot-data/envs/dfine`（`59` 包，`mot-det` `310` 包与 `sam2` `38` 包及 S21–S36-rev2 产物 100% 不可变，`147/147` S36 v1 复用文件 SHA-256 零篡改），顺序执行 **Stage A0 → B0 → A1 → C1(跳过) → D(跳过) → C2 → E** 及双独立只读审阅后停机。**总耗 `7.797h` 墙钟 / `21.727 GPUh` 卡时 / `7.634 GiB` 新增磁盘（峰值显存 `6.068 GiB <= 22.0 GiB`）**；`147/147` 守卫记录仅使用物理 GPU `{1,2,3,4,6,7}`（GPU `0/5` 零触碰）；未自动上传 CodaBench、未自动 `commit/push`、未启动 S38。
- **支柱 1（Stage B0 · `DanceTrack val25` `YOLOX-X` 3 种子 `{13, 37, 73}` 确认）**：`seed 73` 与 S36-rev2 六臂 `0.0` 差对齐；3 种子均值 `A0 = 64.057 ± 0.000`, `A1 = 64.310 ± 0.000`, **`A2_S0_M3_ONLINE = 66.970 ± 0.007`**（`79.447 DetA / 56.613 AssA / 87.501 MOTA`，`3/3` 种子及每种子 `25/25` 序列全胜 `A0/A1`），`A3_KIN_LINK_CTRL = 68.525 ± 0.083 (59.464 AssA / 71.990 IDF1)`，`A4_ST_IDC_LINK = 68.371 ± 0.092 (72.294 IDF1 最高 / 1,354.0 IDSW 最低)`，`A5_ST_IDC_SPLIT_LINK = 68.435 ± 0.171`。
- **支柱 2（Stage A1 · `motion_dev8` 静态 `DetA` 门控失败 → 干净跳过 `C1` 与 `D`）**：`D0_YOLOX_TRAIN40 = 87.049033 (th=0.35)` vs `D1_DFINE_X_ZEROSHOT = 63.685874 (th=0.50)` vs `D2_DFINE_X_M32_FT_640 = 75.387232 (th=0.60)` vs 1 次回退 `D2_DFINE_X_M32_FT_960 = 78.726636 (th=0.60)`（`-8.322398 < +0.50`）。严格依 `on_fail` 跳过 Stage C1 与 Stage D（`test35` ZIP 未打包、`auto_upload_executed = false`），边界限定为 6 轮 `stride=2` `motion_train32` 受控预算结果。
- **支柱 3（Stage C2 · `SportsMOT val45` `45` 段 / `26,970` 帧 7 臂 × 3 种子，`Objects365+COCO -> train45` 纯净 `D-FINE-X` 微调，零外部 MOT 数据）**：
  - `holdout5` `DetA = 86.7990 >= 72.0` 锁定 `tau_det = 0.55`；
  - `SP_A0_PERSISTENT_SAM2`: `72.203 ± 0.000`（篮球 `75.106` / 足球 `67.944` / 排球 `74.552`）；
  - `SP_A1_RULE_CTRL`: `72.782 ± 0.000`（`+0.579 vs A0`）；
  - **`SP_A2_M3_ZERO_SHOT_DANCE`**（零样本迁移 DanceTrack `M3`）: **`77.081 ± 0.000`**（**`+4.878 vs A0`, `45/45` 全正**，篮球 `79.289` / 足球 `73.386` / 排球 `79.872`）；
  - **`SP_A2_M3_INDOMAIN`**: **`77.316 ± 0.009`**（**`+5.113 vs A0`, `3/3` 种子全正**, 排球 **`80.177 [+5.624 vs A0]`** 彻底解决 Phase 1 负增益）；
  - `SP_A3_KIN_LINK_CTRL`: `78.069 ± 0.014`（`71.661 AssA / 81.863 IDF1`）；
  - **`SP_A4_ST_IDC_LINK`**: **`78.630 ± 0.038`**（**`72.693 AssA / 82.979 IDF1 / 604.7 IDSW`**, `3/3` 种子在总体与全三类全超 `A3` **`+0.560 HOTA / +1.032 AssA / +1.116 IDF1`**，篮球 `80.521` / 足球 **`75.167`** / 排球 **`81.604`**）；
  - `SP_A5_ST_IDC_SPLIT_LINK`: `78.571 ± 0.033`（篮球 **`80.677`** 最高）；
  - GPU 1 `v_00HRwkvvjtQ_c011`：`7.17–7.57 FPS / 3.745 GiB`，`200f` 与 `260f->200f` 截断 `0` 误差（`max_lookahead = 60`）。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/EXPERIMENT_AUDIT.md) = **`PASS`**（`31/31` SHA-256、`10/10` CSV `0.000e+00` 偏差、`147/147` 守卫排除 GPU `0/5`、全部工程修复及 `15` 次失败保留披露，`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/CLAIMS_FROM_RESULTS.md) 明确界定了 `DanceTrack YOLOX-X` 3 种子稳健性、`D-FINE-X` 6 轮负门控边界与 `SportsMOT val45` 双重突破；
  - **精确下一步**：待用户审阅 S37 结果并确认是否 `git commit/push`，然后由研究端拍板 **S38 / 论文收官**（保持停机，不自动运行任何 GPU 任务或上传）。

[权威报告](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/README.md) · [实验审计](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/CLAIMS_FROM_RESULTS.md) · [S37 任务书](S37_DFINE_UNIVERSAL_AMODAL_SAM_AND_SPORTSMOT_TASK.md) · [S37 冻结协议](../../manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml)

---

<!-- S37_DESIGN_READY -->
## 当前任务 · S37 `Amodal-ST-SAM` 跨检测器普适冲顶（Apache 2.0 `D-FINE-X`）+ 3 种子 + `SportsMOT val45` 已冻结立项（`DESIGN_READY_NOT_RUN`）

- **状态声明**：研究端已完整归档 S36-rev2 官方盲测 `DanceTrack test35` 五项里程碑（`A5 = 73.5 / DetA 83.6 / AssA 64.7 / MOTA 91.7 / IDF1 76.7`，`A2 = 72.8`，`A0 = 69.6`，见 [dancetrack_test35_s36_rev2_codabench_20261213.md](../milestones/dancetrack_test35_s36_rev2_codabench_20261213.md)），并经用户批准方案 A 于 2026-12-13 冻结 **S37（`s37_dfine_universal_amodal_sam_and_sportsmot_20261213`, `version: 1`, `Round 1 of 2`）**。**尚未在服务器执行、尚未产生新指标、未执行自动 `git commit/push`。**
- **三支柱闭环设计（100% Apache 2.0/MIT 开放资产，零 Meta 受限权重、零启发式 `DINOv2`、零 `val25/val45` 调参）**：
  1. **支柱 1（Stage B0 · `~15m`）**：只读复用 S36 v1 `147` 项 `YOLOX-X + SAM 2.1` 缓存（零重复 `SAM 2.1` 前向），完成 `DanceTrack val25` **3 种子（`13, 37, 73`）** `A0..A5` 确认与 `mean ± std`；
  2. **支柱 2（Stages A1 → C1 → D · 跨检测器普适性与冲破 `SAM2MOT 75.5–75.8`）**：新建隔离环境 `/media/imc/data/mot-data/envs/dfine`（保持 `mot-det` 310 包与 `sam2` 38 包 100% 不可变），拉取 100% Apache 2.0 ICLR 2025 Spotlight **`ustc-community/dfine-xlarge-obj2coco`（`59.3 COCO AP`）**；先在未见 `motion_dev8` 上受控对决 `D1_ZEROSHOT` vs `D2_M32_FT`（保留完整 80 类预训练 `person` 头；若 `640×640` 未胜 `YOLOX-X +0.50` 授权最多 1 次 `960×960` 回退），过门后用胜出 `D-FINE-X` 跑 `DanceTrack val25` 6 臂 3 种子（`A2 - A0 >= +1.50` 且最佳 `>= 70.50` 晋级），条件打包盲测 `test35` 4 份 ZIP（`A0 / A2 / A3 / 最佳 ST-IDC`，`seed=73`）至 `/media/imc/data/mot-data/submissions/s37/`（**绝不自动上传**）；
  3. **支柱 3（Stage C2 · `SportsMOT val45` 跨基准）**：从纯 `Objects365+COCO` `D-FINE-X` 仅在 `SportsMOT train45` 精调（100% 符合 SportsMOT 规则、零外部 MOT 数据），在 `val45`（`45` 段，分 Overall / Basketball / Football / Volleyball 四口径）评估 7 臂（含**零样本迁移 DanceTrack `12K M3`** 与 **3 种子域内 `M3 + ST-IDC`**），重点检验能否彻底解决 Phase 1 排球俯拍负增益问题。
- **硬件与预算硬顶**：物理 GPU `0/5` 永久禁碰，仅用允许 UUID `{1,2,3,4,6,7}`；零改 `mot-det (310)` 与 `sam2 (38)`；零覆写 `S21–S36-rev2`；硬顶 **`<= 9.5h` 墙钟 / `<= 45.0 GPUh` / `<= 30.0 GiB`**（预估 `~3.5–4.5h`）。
- **精确下一步**：待用户审阅确认并推送 S37 协议、任务书与 S36-rev2 盲测里程碑后，交由服务器端新建 `scripts/s37_*.py` 顺序自动执行至 Stage E 双审阅停机。

[S37 任务书](S37_DFINE_UNIVERSAL_AMODAL_SAM_AND_SPORTSMOT_TASK.md) · [S37 冻结协议](../../manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml) · [S36-rev2 盲测里程碑](../milestones/dancetrack_test35_s36_rev2_codabench_20261213.md)

---

<!-- S36_REV2_RUNTIME_HANDOFF -->
## 前序阶段 · S36-rev2 已完成 6 臂 `val25` 总评、过突破门并获盲测 `test35` 官方五项回执（`A5 = 73.5 / A2 = 72.8 / A0 = 69.6` · 审计 `PASS`）

- **状态声明**：服务器端已按冻结协议 `s36_rev2_st_idc_unlock_and_test35_20261213`（`version: 2`, `HEAD = c41f2d1`）新建隔离脚本 `scripts/s36r2_*.py`，只读复用 S36 v1 `147` 项缓存/模型/轨迹（SHA-256 零篡改，零重复 `train40/val25` `SAM 2.1` 前向），顺序完成 **Stage A0 → B → C → D → E** 及双独立只读审阅。**总耗 `1.441h` 墙钟 / `2.058 GPUh` 卡时 / `0.283 GiB` 新增磁盘**（硬顶 `4.5h / 20.0 GPUh / 15.0 GiB`）；`28/28` 次受保护执行仅使用物理 GPU `{1,2,3,4,6,7}`（`0/5` 零触碰），`mot-det` 310 包与 `S21–S36 v1` 零改动；未自动上传 CodaBench、未自动 `commit/push`、未启动 S37。
- **Stage B（零 `val25` 泄漏标定与训练）**：`motion_train32` 训 `478,338` 参数 `STIDCNet`（`1,106` 窗，`loss 0.3703 -> 0.0951`）并在 `motion_dev8`（`7,565` 帧）锁定 `A3=0.35 (62.349)`, `A4=0.40 (62.329)`, `A5=0.45 (62.371 vs A2 61.927)`；全 `train40` 终训 `STIDCNet`（`1,400` 窗，`loss 0.3755 -> 0.1169`）。
- **Stage C 权威未见 `DanceTrack val25` 六臂总评（25 段 / `25,508` 帧，`seed=73`）**：
  - `A0_S0_PERSISTENT_SAM2`（在线 `0f`）：`64.057 HOTA / 75.321 DetA / 54.694 AssA / 67.921 IDF1 / 83.645 MOTA / 1,025 IDSW` @ `12.14 FPS / 2.170 GiB`（`200f` 截断 `0` 误差）；
  - `A1_S0_RULE_CTRL`（在线 `0f`）：`64.310 HOTA / 75.763 DetA / 54.797 AssA / 68.105 IDF1 / 84.417 MOTA / 1,102 IDSW` @ `12.12 FPS / 2.170 GiB`（`200f` 截断 `0` 误差）；
  - `A2_S0_M3_ONLINE`（在线 `0f` 主力）：**`66.972 HOTA / 79.447 DetA / 56.616 AssA / 68.863 IDF1 / 87.504 MOTA / 1,413 IDSW`** @ `11.93 FPS / 2.170 GiB`（`200f` 截断 `0` 误差）；
  - `A3_KIN_LINK_CTRL`（近在线 `<=60f` 零参数运动学对照）：`68.533 HOTA / 79.188 DetA / 59.471 AssA / 71.790 IDF1 / 87.524 MOTA / 1,368 IDSW` @ `11.93 FPS / 2.170 GiB`（`260f->200f` 截断 `0` 误差）；
  - `A4_ST_IDC_LINK`（近在线 `<=60f`）：`68.439 HOTA / 79.007 DetA / 59.436 AssA / `**`72.423 IDF1`**` / 87.523 MOTA / `**`1,358 IDSW (776 AfterGap)`** @ `11.88 FPS / 2.170 GiB`（`260f->200f` 截断 `0` 误差）；
  - **`A5_ST_IDC_SPLIT_LINK`**（近在线 `<=60f` 突破门胜出）：**`68.548 HOTA / 79.182 DetA / 59.501 AssA / 72.153 IDF1 / 87.519 MOTA / 1,380 IDSW`** @ `11.84 FPS / 2.170 GiB`（`260f->200f` 截断 `0` 误差，`max_lookahead = 60`）。
  - **突破门与论文主张边界**：`A5` 通过全部协议突破门（`68.548 >= 68.0`, `+1.576 >= +0.80 HOTA`, `+2.885 >= +1.50 AssA`, `> A3 = 68.533`），但需诚实界定：`A2 -> A3/A4/A5` 约 `+1.56` HOTA 跃升中 **`~99%` 来自有界滑窗连轨 (`W <= 60f`)**；`A5` 相对零参数 `A3` 在 HOTA 上仅微增 `+0.015`（`7/6/12` 胜/平/负），而 `ST-IDC` 的真实增量集中在长时身份一致性 **`IDF1`（`A4 +0.633`, `A5 +0.364`）** 与 `A4` 降切换（`-10 IDSW`）。
- **Stage D 盲测 `DanceTrack test35`（`35` 段 / `38,551` 帧，`gt_read=False`，绝不自动上传；已由用户于 `2026-12-13 17:23–17:24` 手动上传 CodaBench 获得完整五项官方盲测分）**：
  - `/media/imc/data/mot-data/submissions/s36_rev2/A0_S0_PERSISTENT_SAM2_test35.zip`（`277,287` 行，`sha256: 258f2583...`，CodaBench `1108782`）：**`HOTA 69.6 | DetA 79.4 | AssA 61.2 | MOTA 88.6 | IDF1 73.5`**
  - `/media/imc/data/mot-data/submissions/s36_rev2/A2_S0_M3_ONLINE_test35.zip`（`277,287` 行，`sha256: 9fc8cb21...`，CodaBench `1108785`）：**`HOTA 72.8 (+3.2) | DetA 83.8 (+4.4) | AssA 63.4 (+2.2) | MOTA 91.7 (+3.1) | IDF1 74.3 (+0.8)`**
  - `/media/imc/data/mot-data/submissions/s36_rev2/A5_ST_IDC_SPLIT_LINK_test35.zip`（`277,246` 行，`sha256: 30a323d6...`，CodaBench `1108786`）：**`HOTA 73.5 (+3.9 vs A0 / +0.7 vs A2) | DetA 83.6 | AssA 64.7 (+3.5 / +1.3) | MOTA 91.7 | IDF1 76.7 (+3.2 / +2.4)`**
  - 完整盲测归档见 [dancetrack_test35_s36_rev2_codabench_20261213.md](../milestones/dancetrack_test35_s36_rev2_codabench_20261213.md)（历史 S36-rev2 报告包保持不可变）。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/EXPERIMENT_AUDIT.md) = **`PASS`**（`27/27` 最终报告账本 SHA-256 零误差、`0.0` CSV/JSON 偏差、全唯一主码、`28/28` 守卫排除 GPU `0/5`、`147/147` S36 v1 只读零篡改、`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/CLAIMS_FROM_RESULTS.md) = **`SUPPORTED_WITH_EXPLICIT_BOUNDARIES_AND_KINEMATIC_PARITY_NUANCE`**。
  - **精确下一步**：已完整归档 S36-rev2 官方盲测 `test35` 里程碑（`A5 = 73.5 / A2 = 72.8 / A0 = 69.6`）；待用户拍板 **S37** 战略方向（① 换装 100% Apache 2.0 强开放检测器如 `Co-DINO-L` / `RF-DETR-L` / `D-FINE-X` 攻破 `DetA 83.8 -> 88+` 冲刺 `77–80+ test35`，② 补齐 3 种子 `13, 37, 73` 与 **SportsMOT `val45`** 跨基准验证，或两者组合）。

[权威报告](../../reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/README.md) · [实验审计](../../reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/CLAIMS_FROM_RESULTS.md) · [S36-rev2 任务书](S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md) · [S36-rev2 冻结协议](../../manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml)

---

<!-- S36_REV2_DESIGN_READY -->
## 前序立项 · S36-rev2 已冻结立项（`DESIGN_READY_NOT_RUN` · 见上方实测执行交接）

- **状态声明**：研究端已完成 S36 v1 验收（未见 `val25` 严格在线 **`A2_S0_M3_ONLINE = 66.972 HOTA`**，`25/25` 胜 `A0/A1`，超 CVPR 2026 `FDTA 64.919` `+2.053` @ `11.93 FPS / 2.170 GiB`，`821/1413 (58.1%)` 为 `after-gap` IDSW），经用户批准于 2026-12-13 冻结 **S36-rev2（`s36_rev2_st_idc_unlock_and_test35_20261213`, `version: 2`）**。**尚未在服务器执行、尚未产生新指标、未执行自动 `git commit/push`。**
- **核心动作（只读复用 S36 v1 `cache/{train40,val25}` 与 `m3_train32/40.pt`，零覆写 S36 v1，零额外 `train40/val25` `SAM 2.1` 前向）**：
  1. **Stage B**：基于只读缓存 `cache/train40`（零碰 `val25`），在 `motion_train32` 训 `478K` 参数 `STIDCNet` 并在 `motion_dev8` 标定 `A3/A4/A5` 阈值，再用全 `train40` 训最终 `ST-IDC` (`seed=73`)；
  2. **Stage C**：在未见 `val25`（25 段 / `25,508` 帧）补齐 `A3_KIN_LINK_CTRL`、`A4_ST_IDC_LINK`、`A5_ST_IDC_SPLIT_LINK` 与原 `A0/A1/A2` 统一 6 臂 TrackEval + CLEAR + 案例 + GPU 1 FPS/VRAM + `260f→200f` 真实视频有界因果截断校验（突破门 `>= 68.0` 冲 `70+`，超 `A2 >= +0.80 HOTA / +1.50 AssA` 且胜 `A3`）；
  3. **Stage D**：6 卡跑盲测 `test35`（35 段 / `38,551` 帧，零 GT），必打包 `A0` 与 `A2` ZIP，且若 `A4` 或 `A5` 在 `val25` 上严格同时击败 `A2` 与 `A3` 则同步打包胜出 `ST-IDC` ZIP 至 `/media/imc/data/mot-data/submissions/s36_rev2/`（**严禁自动上传 CodaBench**）；
  4. **Stage E**：导出报告与双独立只读审阅后停机。
- **硬件与预算硬顶**：物理 GPU `0/5` 禁碰，仅用 `{1,2,3,4,6,7}` UUID；零改 `mot-det`；零用 Meta 受限权重或启发式 `DINOv2`；硬顶 **`<= 4.5h` 墙钟 / `<= 20.0 GPUh` / `<= 15.0 GiB`**。
- **精确下一步**：待用户授权提交推送后交由服务器执行 S36-rev2，约 `1.5–2.5h` 即可拿齐 `val25` 6 臂总表与 `test35` 盲测 ZIP。

[S36-rev2 任务书](S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md) · [S36-rev2 冻结协议](../../manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml)

---

<!-- S36_RUNTIME_HANDOFF -->
## 前序阶段 · S36 v1 已跑出未见 `val25` 严格在线新高（`66.972 HOTA`）并依 Stage A1 硬门有序停机（`STOPPED_AT_STAGE_A1_GATE` · 审计 `PASS` · 主张 `PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`）

- **状态声明**：服务器端已按冻结协议 `s36_amodal_sam2_st_idc_mot_20261213`（`version: 1`, `HEAD = 0c8294a`）落地独立脚本 `scripts/s36_*.py`（零启发式 `DINOv2`、零 Meta 受限权重），完成 **Stage A0 + Stage A1（`train40` 全量缓存 + M3 拟合 + 25 段未见 `DanceTrack val25` `A0/A1/A2` 实测）** 并导出 Stage E 报告包及两路独立只读审阅。**总耗 `0.686h` 墙钟 / `2.429 GPUh` 卡时 / `0.281 GiB` 新增磁盘**（硬顶 `8.0h / 36.0 GPUh / 25.0 GiB`）；`27/27` 次受保护执行严格使用物理 GPU `{1,2,3,4,6,7}`（`0/5` 零触碰），`mot-det` 310 包与 `S21–S35` 零修改；**Stage B (`ST-IDC` 训练与 `dev8` 标定)、Stage C (`val25` `A3/A4/A5`) 与盲测 `test35`（Stage D）未运行**，未自动 `commit/push` 或启动 S37。
- **Stage A0 验收（`PASS`）**：GPU 1 上 `S0 t_pos` 297 步 `pred_masks`/`obj_ptr` 最大误差 **`0.0`**（logit `<= 9.09e-7`）；`STIDCNet` 共 **`478,338`** 参数（在 `[250K, 700K]` 内），合成 `260f -> 200f` 因果截断误差 **`0`**、`max_lookahead = 60 <= 60`。
- **Stage A1 权威未见 `DanceTrack val25` 实测（25 段 / `25,508` 帧，严格在线 0 延迟，`seed=73`，零 `val25` 调参）**：
  - `A0_S0_PERSISTENT_SAM2`：**`64.057 HOTA / 75.321 DetA / 54.694 AssA / 67.921 IDF1 / 83.645 MOTA / 1,025 IDSW`** @ `12.14 FPS / 2.170 GiB`（`dt0004`），`200f` 截断 `0` 误差；
  - `A1_S0_RULE_CTRL`：`64.310 HOTA / 75.763 DetA / 54.797 AssA / 68.105 IDF1 / 84.417 MOTA / 1,102 IDSW` @ `12.12 FPS / 2.170 GiB`，`200f` 截断 `0` 误差；
  - **`A2_S0_M3_ONLINE`**（`train40` 拟合 `12,292` 参数 M3，`occ_giou_loss 0.2369 -> 0.1488`）：**`66.972 HOTA / 79.447 DetA / 56.616 AssA / 68.863 IDF1 / 87.504 MOTA / 1,413 IDSW (937 HighOvl / 821 AfterGap)`** @ `11.93 FPS / 2.170 GiB`（`dt0004`），`val25` 全 split 峰值显存 `<= 5.862 GiB`，`200f` 截断 **`0`** 误差！
  - **关键增量与跨基准对比**：`A2` 在 **`25/25`** 序列全胜 `A0`（`+2.914 HOTA / +4.125 DetA / +1.922 AssA / +3.859 MOTA`，最高 `dt0030 +6.441`）和 **`25/25`** 胜解析对照 `A1`（`+2.661`），大幅领先 CVPR 2026 **`S33_FDTA_HUNGARIAN (64.919)` `+2.053 HOTA`** 及 Phase 1 **`B2_PAFPN_RT (59.607)` `+7.365 HOTA`**；同时 CLEAR 显示 `A2` 有 `821 / 1,413 (58.1%)` 的 `after-gap` IDSW，与 `ST-IDC` 设计目标高度匹配。
- **审阅结论与下一步二选一裁决**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/EXPERIMENT_AUDIT.md) = **`PASS`**（`16/16` SHA-256 零误差、`max_abs_diff = 0.0`、全唯一主码、`27/27` 守卫排除 GPU `0/5`、`71/71` `gt_read=False`、`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`**。
  - **已完整冻存后续资产待您裁决（严守 `on_fail: STOP_AND_REPORT_VAL25_ANCHOR`）**：`train40`（40 段）与 `val25`（25 段）完整 `S0` 遥测 + `256`-dim `obj_ptr` 缓存及 `m3_train32.pt / m3_train40.pt` 已保存于服务器运行目录。研究端可选择：**① 签发 `S36-rev2` 解锁 Stage B → C**（无需任何额外 `SAM 2.1` 前向，约 `15–20` 分钟内直接训完 `ST-IDC` 并实测 `val25 A3/A4/A5` 冲刺 `70+` 并条件打包 `test35`）；或 **② 叠加强开放检测器（`RF-DETR / Co-DINO`）** 提升检测上线后冲顶 `test35`。

[权威报告](../../reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/README.md) · [实验审计](../../reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/CLAIMS_FROM_RESULTS.md) · [S36 任务书](S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md) · [S36 冻结协议](../../manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml)

---

<!-- S36_DESIGN_READY -->
## 前序立项 · S36 Phase 2 新主线 `Amodal-ST-SAM` 已冻结立项（`DESIGN_READY_NOT_RUN` · 见上方实测执行交接）

- **状态声明**：研究端已于 2026-12-13 完成 S35-rev2b 终局复核，依 `ROUND_2_OF_2` 纪律**正式永久关闭启发式 `DINOv2` `M1/M2` 支线**，并冻结全新学习型时空范式 **S36（`s36_amodal_sam2_st_idc_mot_20261213`, `version: 1`, `Round 1 of 2`）**。**尚未在服务器执行、尚未产生新指标、未执行自动 `git commit/push`。**
- **核心设计（100% Apache 2.0/MIT 开放资产，零 Meta 受限权重、零检测重训、零 `val25` 调参）**：
  1. **Stage A1（快速未见 `val25` 在线验底）**：彻底剔除失效启发式 `DINOv2`，复用 S35-rev2b 校验通过的干净持久 `SAM 2.1`（`S0`, `tau_det=0.50, tau_new=0.30, t_lost=25`）+ 免费自带 `256`-dim 干净帧 `obj_ptr`，在全 `train40` 拟合 `12K` 参数 `M3 AmodalRefinerMLP` 后，直接在 25 段未见 `DanceTrack val25` 上实测 **`A0_S0_PERSISTENT_SAM2` vs `A1_S0_RULE_CTRL` vs 严格在线主力 `A2_S0_M3_ONLINE`**（门限：`A2 >= 68.0` 且超 `A0 >= +2.0` & 胜 `A1`）；
  2. **Stage B → C（核心创新 · 学习型群体时空身份纠错 `ST-IDC`）**：基于已缓存 `train40` 轨迹段（零额外 `SAM 2.1` 前向、零碰 `val25`），在 `motion_train32 → motion_dev8` 完成内部标定并在全 `train40` 训最终 `~400K` 参数时空上下文 Transformer（编码双向轨迹端点时序、运动学桥接、干净 `obj_ptr` 与同窗竞争上下文，结合 `MOTIP2` 式 `Spatial ID Switches` + 合成遮挡截断与 BCE+InfoNCE 监督），在未见 `val25` 有界滑窗（`W <= 60f`）上受控对比 **`A3_KIN_LINK_CTRL`（零参数运动学对照）vs `A4_ST_IDC_LINK`（纯断轨连轨）vs `A5_ST_IDC_SPLIT_LINK`（重遮挡碰撞拆轨+重连）**（突破门：`>= 70.0` 冲 `73+`，超 `A2 >= +0.80 HOTA / +1.50 AssA` 且胜 `A3`）；
  3. **Stage D → E**：任一主门通过即条件打包盲测 `test35` ZIP（`/media/imc/data/mot-data/submissions/s36/`，绝不自动上传），导出完整报告包与双独立只读审阅后停机。
- **硬件与预算红线**：物理 GPU `0/5` 永久禁用，仅用允许 UUID `{1,2,3,4,6,7}`；零改 `mot-det` 310 包；零覆写 S21–S35；硬顶 **`<= 8.0h` 墙钟 / `<= 36.0 GPUh` / `<= 25.0 GiB`**。
- **精确下一步**：待用户审阅确认并推送 S36 协议与任务书后，交由服务器端领取 `s36_amodal_sam2_st_idc_mot_20261213` 执行。

[S36 任务书](S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md) · [S36 冻结协议](../../manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml)

---

<!-- S35_REV2B_RUNTIME_HANDOFF -->
## 前序阶段 · S35-rev2b 已按 Stage B 硬门洁净收口并完成双审阅（`STOPPED_AT_STAGE_B_GATE` · 审计 `PASS` · 主张 `NEGATIVE_STAGE_B_GATE_CLOSE_SAM21_YOLOX_ROUTE`）

- **状态声明**：服务器端已按冻结协议 `s35_rev2b_ca_bisam_full_overnight_20261212`（`version: 3`, `HEAD = e0fe181`）新建隔离脚本 `scripts/s35r2b_*.py`，顺序完成 **Stage A0 → Stage A1 → Stage B (`cal6` + `motion_train32` M3 + `motion_dev8` 6 臂)** 并导出 Stage E 报告包及两路独立只读审阅。**总耗 `2.599h` 墙钟 / `9.188 GPUh` 卡时 / `0.121 GiB` 新增磁盘**（硬顶 `9.0h / 45.0 GPUh / 25.0 GiB`）；`155/155` 次受保护执行仅用物理 GPU `{1,2,3,4,6,7}`（`0/5` 零触碰），`mot-det` 310 包、`S21–S34`、`S35 v1` 及 `S35-rev2` 全部零修改；**盲测 `DanceTrack val25` 与 `test35` 100% 未执行**，未自动 `commit/push` 或启动 S36。
- **Stage A0 + Stage A1 验收（全部 `PASS`）**：
  - Stage A0：`t_pos` 297 步 `pred_masks`/`obj_ptr` 误差 **`0.0`**（logit `<= 9.09e-7`），`M2` 闭合双射 3 组单测全过。
  - Stage A1（`dancetrack0020`, GPU 1）：`S0 = 52.025`、`S1 = 53.459 (>= 52.0)`、**`S1_M3_ONLINE = 61.195 (>= 58.0, 71.662 DetA / 52.636 AssA)`**、`S2 = 53.793`（`2 swap + 2 stitch = 4`，**`m2_deleted_surviving_tracks = 0`**），峰值显存 `8.275 <= 18.0 GiB`、投影 6 卡 `val25` `0.731 <= 1.5h`。
- **Stage B 6 臂终局结果与归因（`cal6` 锁定 `S0_td050_tn030 / S1_nu055_r055 / S2_ds005_st045`，`motion_dev8` 8 段 / `7,565` 帧）**：
  - `S0_SAM2_NATIVE_BASE`：**`56.443 HOTA / 71.289 DetA / 45.098 AssA / 59.029 IDF1 / 78.949 MOTA / 618 IDSW`** @ `7.54 FPS / 4.061 GiB`（持久传播完成 `378` 次恢复，相对 S35 v1 `S0 = 49.841` 大涨 **`+6.602 HOTA / +9.232 AssA`**）；
  - `S1_CA_MEM_ONLINE`：`54.743 HOTA / 69.936 DetA / 43.138 AssA / 58.088 IDF1 / 75.727 MOTA / 1,822 IDSW` @ `7.40 FPS / 4.438 GiB`（`cal6` 选中宽松 `theta_nu=0.55, tau_reid=0.55` 触发 `596` 次 DINOv2 Re-ID 与 `1,358` 次 CoI 抑制，导致同类服饰段分裂，`dt0033` `69.439 -> 52.863`，低于 `S0` `-1.700`）；
  - **`S1_M3_ONLINE`**：**`60.206 HOTA / 78.982 DetA / 46.048 AssA / 60.515 IDF1 / 85.775 MOTA / 2,515 IDSW`** @ `7.20 FPS / 4.437 GiB`（相对 `S1` `+5.463 HOTA / +9.046 DetA / +10.048 MOTA`，超过 `S0` `+3.763` 及 Phase 1 `T2_TH040 = 57.572` `+2.634`，但 `AssA = 46.048` 封顶导致 **`60.206 < 66.0` 硬门槛**）；
  - `S2_CA_BI_ISLAND`：`53.794 HOTA / 69.726 DetA / 41.795 AssA / 1,828 IDSW` @ `5.55 FPS / 8.284 GiB`（`860` 评估岛提交 `11 swap + 30 stitch = 41`，**`m2_deleted_surviving_tracks = 0`**，改善极拥挤 `dt0044` `31.120 -> 32.271`，但在 `dt0033` 发生 `-5.358` 反伤，低于 `S1` `-0.948`）；
  - `S3_RULE_CTRL`：`54.746 HOTA / 71.702 DetA / 42.039 AssA / 2,089 IDSW` @ `5.53 FPS / 8.284 GiB`；
  - `S3_CA_BI_AMODAL`：`59.094 HOTA / 78.625 DetA / 44.568 AssA / 2,502 IDSW` @ `5.45 FPS / 8.293 GiB`（低于同形态在线臂 `S1_M3_ONLINE` `-1.112`）。
- **审阅结论与 `Round 2/2` 正式收口行动**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/EXPERIMENT_AUDIT.md) = **`PASS`**（全部 19 项 SHA-256 零误差、`aggregate/per_sequence/learning_curves` 零误差与零重复主码、`155/155` 守卫排除 GPU `0/5`、`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/CLAIMS_FROM_RESULTS.md) = **`NEGATIVE_STAGE_B_GATE_CLOSE_SAM21_YOLOX_ROUTE`**（机理子项 `PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET`）。
  - **精确下一步**：依协议 `ROUND_2_OF_2` 纪律正式**关闭 `SAM 2.1 + YOLOX-X` 支线**（不再开启第 3 轮微调）；待用户批示提交推送本次报告后，由研究端设计全新 **S36**（脱离基于外观记忆/岛修补的脆弱后处理范式，转向高上限检测底座 + 统一运动时序关联路线）。

[权威报告](../../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/README.md) · [实验审计](../../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/CLAIMS_FROM_RESULTS.md) · [S35-rev2b 任务书](S35_REV2B_CA_BISAM_FULL_OVERNIGHT_TASK.md) · [S35-rev2b 冻结协议](../../manifests/protocols/s35_rev2b_ca_bisam_full_overnight_20261212.yaml)

---

<!-- S35_REV2B_DESIGN_READY -->
## 前序立项 · S35-rev2b 夜间完整闭环已冻结立项（`DESIGN_READY_NOT_RUN` · 见上方实测执行交接）

- **状态声明**：经用户批准选项 A，研究端于 2026-12-12 冻结 **S35-rev2b (`s35_rev2b_ca_bisam_full_overnight_20261212`, `version: 3`)** 最小修订协议与任务书，100% 保留 `S35 v1` 与 `S35-rev2` 历史不可变。**尚未在服务器执行、尚未产生新指标、未执行自动 `git commit/push`。**
- **仅做 2 处外科修订（新建 `scripts/s35r2b_*.py`，Stage B `>= 66.0` 与 Stage C `>= 68/70` 科学门槛一字未降）**：
  1. **`M2` 闭合双射换号防删轨约束**：修复 `s35r2_engine.py` `L1654/L1702` 单边换号删轨 Bug（`pre:37→post:31` 致 `+120 FN`），强制 `swap` 仅在 `pre_surviving` 内形成闭合置换环（`set(swap_keys)==set(swap_vals)`），`stitch` 仅限 `pre_lost → post_newborns`，并加运行期帧内零删轨硬断言；
  2. **Stage A1 冒烟门对齐非模态口径**：在 `dancetrack0020`（GPU 1）同步评测 `S0, S1, S1_M3_ONLINE`（复用 S35 v1 互斥 `motion_train32` 冻存 M3 权重）与 `S2`，门槛为模态 `max(S0, S1) >= 52.0` + 非模态 **`S1_M3_ONLINE >= 58.0`** + `M2` 非零干预且零删轨，解锁夜间真正的 **Stage B (`cal6` + `dev8` 6 臂 `>= 66.0`) → Stage C (盲测 `val25` 25 段 6 臂 + 因果校验) → Stage D (过门打包 `test35` ZIP，绝不自动上传) → Stage E (双审计停机)**。
- **硬件与预算硬顶**：物理 GPU `0/5` 永久禁碰，仅用 `{1,2,3,4,6,7}` UUID；100% Apache 2.0/MIT（严禁 `SAM 3 / DINOv3`）；零改 `mot-det`；总限 **`<= 9.0h` 墙钟 / `<= 45.0 GPUh` / `<= 25.0 GiB`**。
- **精确下一步**：待用户授权提交推送后交由服务器今夜全自动跑透，明早复核终局结果。

[S35-rev2b 任务书](S35_REV2B_CA_BISAM_FULL_OVERNIGHT_TASK.md) · [S35-rev2b 冻结协议](../../manifests/protocols/s35_rev2b_ca_bisam_full_overnight_20261212.yaml)

---

<!-- S35_REV2_RUNTIME_HANDOFF -->
## 前序阶段 · S35-rev2 已按 Stage A1 硬门止损并完成归因报告与双审阅（`STOPPED_AT_STAGE_A1_GATE` · 审计 `PASS` · 主张 `PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`）

- **状态声明**：服务器端已按冻结协议 `s35_rev2_ca_bisam_persistent_sam21_20261212`（`HEAD = 3b072af`）建立独立新脚本 `scripts/s35r2_*.py` 并执行 Stage A0 → A1（含 `2` 次允许工程修复）与 Stage E 归因报告和双独立只读审阅。**总耗 `0.855h` 墙钟 / `0.789 GPUh` / `0.005 GiB` 非符号链接磁盘**（硬顶 `10.0h / 48.0 GPUh / 25.0 GiB`）；`11/11` 次受保护执行严格使用物理 GPU `1`（允许 UUID，物理 GPU `0/5` 排除），原 `mot-det` `310` 包、`S21–S34` 及 **`S35 v1`** 全部零覆写；**Stage B (`cal6/dev8`)、Stage C (`val25`) 与 Stage D (`test35`) 100% 未执行**，未自动 `commit/push` 或启动 S36。
- **Stage A0 预检与 `t_pos` 数值等价单测（`PASS`）**：在 GPU 1 上对比 `_batched_propagate_tracks` vs 官方 `sam.track_step`（`t=2..100` 共 `297` 对象步，含 `t=40..50` 遮挡缺口）：`S0_fifo` 与 `M1_chronological` 的 `pred_masks` 和 `obj_ptr` 最大绝对误差均为 **`0.0`**，`object_score_logits` 最大绝对误差分别仅 `9.09e-7` 与 `7.15e-7`。
- **Stage A1 结果与止损归因（`dancetrack0020` 583 帧，36+ 拥挤舞者，无 M3 仅模态框）**：
  - `S0_SAM2_NATIVE_BASE`：**`52.025 HOTA / 61.645 DetA / 44.403 AssA / 58.648 IDF1 / 66.962 MOTA / 194 IDSW`** @ `2.76 FPS / 4.107 GiB`（相对 S35 v1 A1 `+3.436 HOTA / +4.925 AssA / +5.759 IDF1`，`76` 次持久 SAM2 原号重锁）；
  - `S1_CA_MEM_ONLINE`：**`53.459 HOTA / 61.062 DetA / 47.318 AssA / 62.012 IDF1 / 65.049 MOTA / 357 IDSW`** @ `2.58 FPS / 4.401 GiB`（相对 S35 v1 A1 `+1.742 HOTA / +2.621 AssA`，IDSW 从 `910` 降至 `357`；隔离 `3,089 / 19,255` 写入、`113` 次 CoI 抑制、`131` 次持久重锁 + `134` 次锚点 Re-ID）；
  - `S2_CA_BI_ISLAND`：**`53.334 HOTA / 60.837 DetA / 47.280 AssA / 61.731 IDF1 / 64.999 MOTA / 317 IDSW`** @ `1.73 FPS / 8.267 GiB`（评估 `89` 岛提交 **`1 swap + 2 stitch = 3`** 次非零干预，降 `S1` IDSW `-40`，净 `HOTA -0.125`）。
  - **通过的工程子门**：显存 `8.267 <= 18.0 GiB`、投影 6 卡 `val25` `0.683 <= 1.5h/arm`、`M2` 非零干预 `3 > 0`、零 NaN；
  - **未过的 HOTA 子门与根因**：`max(S0, S1) = 53.459 < 56.0`，源自协议把 `>= 56.0` 设在**无 M3 非模态框头**的 `S0/S1` 上，而在重度互遮的 `dt0020` 上纯模态框 `DetA` 物理封顶在 `60.8–61.6`（S35 v1 `S3_CA_BI_AMODAL` 靠 M3 才将 `dt0020 DetA` 推至 `70.96 / 60.54 HOTA`）。严守 `on_fail: STOP_AND_REPORT_DIAGNOSTIC` 停机保存现场。
- **审阅结论与 `ROUND_2_OF_2` 唯一二选一裁决**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/EXPERIMENT_AUDIT.md) = **`PASS`**（13 Git 文件 + 5 服务器产物 SHA-256 零误差、`0.0` 表格偏差、`11/11` 守卫排除 GPU `0/5`、`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`**。
  - **待研究端二选一拍板**：**① 收口关闭 `SAM 2.1 + YOLOX-X` 支线**（按 `ROUND_2_OF_2` 反兔子洞原则不再开启第 3 轮微调，转向高检测底座/统一关联新路线）；或 **② 显式签发协议修订版**，将 `S1_M3_ONLINE`（复用已训好的 `motion_train32` M3）纳入 Stage A1 评估（跨越无 M3 模态框上限）再验 Stage B `dev8 >= 66.0`。

[权威报告](../../reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/README.md) · [实验审计](../../reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/CLAIMS_FROM_RESULTS.md) · [S35-rev2 任务书](S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md) · [S35-rev2 冻结协议](../../manifests/protocols/s35_rev2_ca_bisam_persistent_sam21_20261212.yaml)

---

<!-- S35_RUNTIME_HANDOFF -->
## 前序阶段 · S35 v1 已按止损门槛停止并完成报告与审计（`STOPPED_AT_STAGE_B_GATE` · 审计 `PASS` · 主张 `PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET`）

- **状态声明**：服务器端已完成 S35 (`s35_ca_bisam_native_sam21_mot_20261212`) Stage A0 → A1 → B 执行、Stage E 失败归因报告包与两路独立只读审阅。**总耗 `2.002h` 墙钟 / `5.967 GPUh` / `0.410 GiB` 新增数据盘**（上限 `8.0h / 36.0 GPUh / 25.0 GiB`）；`90` 次受保护记录严格限定物理 GPU `{1,2,3,4,6,7}` UUID，物理 GPU `0/5` 与 `mot-det` 310 包主环境零改动；盲测 **`DanceTrack val25` 与 `test35` 100% 未运行、零泄漏**；未执行自动 `git commit/push`、未启动 S36。
- **Stage A0/A1 验收（通过）**：冻结资产/缓存锁定通过；`dancetrack0020`（GPU 1，36+ 拥挤舞者）实测 `S0 = 48.589 HOTA @ 3.19 FPS (4.097 GiB)`、`S1 = 51.717 HOTA (>= 50.0 门槛) @ 2.73 FPS (4.421 GiB <= 18.0 GiB)`、投影 6 卡 `val25` 单臂 `0.433h <= 1.5h`、零 NaN，彻底消除 S30 `30.35 HOTA` 崩盘。
- **Stage B 消融与门槛停机（`train40[::8]` 标定 · `motion_train32` 拟合 M3 · `motion_dev8` 8 段 / `7,565` 帧评估）**：
  - `S0_SAM2_NATIVE_BASE` (在线 0f)：`49.841 HOTA / 69.802 DetA / 35.866 AssA / 49.673 IDF1 / 77.658 MOTA / 627 IDSW` @ `8.23 FPS / 4.09 GiB`；
  - `S1_CA_MEM_ONLINE` *(M1, 在线 0f)*：**`52.222 HOTA (+2.381)`** / `70.418 DetA` / **`39.027 AssA (+3.161)`** / `52.626 IDF1 (+2.953)` / `909 IDSW (672 after-gap)`，隔离 `6,875 / 75,934 (9.05%)` 竞争写入并完成 `340` 次 `LOST` 召回；
  - `S2_CA_BI_ISLAND` *(M1+M2, `<= 45` 帧)*：**`52.222 HOTA`**（评估 `761` 个接触岛后 **`0` 次置换**，因 $F_{ii}=1.0$ 硬编码对角偏置 + 排除岛内 `LOST`-新生号断裂导致未纠偏任何 IDSW，同时 `FPS 7.94 -> 6.04`、VRAM `4.41 -> 8.27 GiB`）；
  - `S3_RULE_CTRL` *(解析框替换对照)*：`52.908 HOTA / 72.040 DetA / 80.853 MOTA / 1,008 IDSW`；
  - **`S3_CA_BI_AMODAL`** *(12,292 参数 M3 MLP, 仅 `motion_train32` 拟合)*：**`57.066 HOTA (+7.225 vs S0 / +4.844 vs S1 / +4.158 vs Rule)`** / **`79.084 DetA (+8.666 vs S2)`** / **`41.334 AssA`** / **`86.293 MOTA`** / `1,236 IDSW` / `FP 2,751 / FN 7,129`。
  - **门限判定**：`57.066 < 66.0` 硬门槛，依协议 `on_fail: STOP_BEFORE_VAL25_AND_EXPORT_REPORT` **停机跳过 Stage C (`val25`) 与 Stage D (`test35`)**。
- **审阅结论与下一步唯一裁决**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/EXPERIMENT_AUDIT.md) = **`PASS`**（全部 14 个 Git 文件 + 7 个服务器产物 SHA-256 零误差、`40/40` 逐视频行完备、`0.0` 导出误差、`90/90` 守卫记录排除 GPU `0/5`、`independent_reproduction: NOT_RUN`）；
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET`**。
  - **精确下一步**：由研究端审阅 S35 失败归因（已证实 M3 突破 `79.084 DetA`，唯一剩余天花板为 `AssA = 39–41` 与 `73.9%` `after-gap` IDSW / `M2 0/761` 置换），决定是否签发 **S35-rev2 定向修复任务**（去 $F_{ii}$ 对角偏置 + 纳入 `LOST`-新生号重连进接触岛 + 调松同类服饰 `tau_reid` 并以 `S1+M3` 作对照），或切换路线。

[权威报告](../../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/README.md) · [实验审计](../../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/CLAIMS_FROM_RESULTS.md) · [S35 任务书](S35_CA_BISAM_NATIVE_SAM21_MOT_TASK.md) · [S35 冻结协议](../../manifests/protocols/s35_ca_bisam_native_sam21_mot_20261212.yaml)

---

<!-- S34_RUNTIME_HANDOFF -->
## 前序阶段 · S34 已完成并审计通过（`COMPLETED` · 审计 `PASS` · 主张 `SUPPORTED_WITH_EXPLICIT_SCOPE_BOUNDARIES`）

- **状态声明**：服务器端已按冻结协议 `s34_thesis_paper_supplement_and_backup_20261212` 完成 `Stage A → B → C → D → E` 全流程与两路独立只读审阅，**总耗 `1.542h` 墙钟 / `4.827 GPUh` / `3.560 GiB` 新增磁盘**（硬顶 `3.0h / 12.0 GPUh / 10.0 GiB`）；`13/13` 次 GPU 启动（含 `4` 次保留的 Stage C 修复失败尝试）严格绑定物理 GPU `{1,2,3,4,6,7}` UUID，物理 GPU `0/5`、`mot-det` `310` 包主环境、S25 备份及 S26–S33 历史目录零修改；未执行自动 `git commit/push` 或 CodaBench 上传。
- **Part 1 · 论文写作收官证据补齐**：
  - **1A（`PAFPN_RT train40, val25, seed 73` `2×2` & $K \in \{1,3,5\}$ 消融）**：`B1_PAFPN_RT = 57.090533 HOTA / 40.754080 AssA` → `PAFPN_QMEM_ONLY_K0 = 57.483345 (+0.393)` → `PAFPN_MASK_ONLY_K3 = 59.127724 (+2.037)` → `B2_PAFPN_RT (K=3) = 60.246217 (+3.156, DoD 协同 +0.726 HOTA / +0.737 AssA)`，且邻居数呈单峰 `K=1 (58.182) < K=3 (60.246) > K=5 (58.899)`（`gt_read=false`, `200` 帧前缀一致）。
  - **1B（零重训 `seed 13` `STRICT_HIGH_EMIT` 统一）**：复现 `B1 = 56.937432`、`B2 = 59.472531`（选定阈值完全一致），统一口径 3 种子均值稳固为 `59.607 ± 0.583` vs `57.064 ± 0.115`（`+2.544 HOTA / +3.587 AssA`），彻底消除历史口径差异脚注。
  - **1C（精确 `FLOPs/MACs` 与 `MOT17 / SportsMOT` GPU 1 实测）**：`YOLOX-X = 790.27 GFLOPs`；`B2_PAFPN_RT` 关联头仅 `145.07 MFLOPs`（`+9.00 MFLOPs` vs `B1`，端到端 `0.0184%`，较 `ViT 225.63 GFLOPs` 低 `1,555×`）；`FDTA = 907.99 GFLOPs`（`FlopCounterMode 897.69G + 解析 MSDeformAttn 5.95G + T=29 4.34G`）。GPU 1 `batch=1`：`MOT17-11-FRCNN = 17.657 FPS`（含解码 `15.360 FPS`, `0.756 GiB`）；`SportsMOT v_00HRwkvvjtQ_c011 = 4.533 FPS`（含解码 `4.379 FPS`, `1.656 GiB`，因迁移检测器在 `conf=0.10` 输出 `94.6 框/帧`）。
  - **1D（6 张 300-DPI 论文高清图）**：已导出至 [`docs/thesis_paper_pack/figures/`](../thesis_paper_pack/figures/)（总计 **`6.40 MB`** `<= 8.0 MB`），通过图集完整性与视觉检视。
- **Part 2 · S26–S34 二次冷备压缩与校验（`/media/imc/data/mot-data/backups/thesis_convergence_20261212/`）**：
  - 核心包 `mot_thesis_s26_s33_core_must_keep_20261212.tar.gz`（`1.121 GiB`，1,508 文件，`sha256: 7a01441238fb...`）+ 辅助大权重包 `mot_thesis_s26_s33_aux_sota_weights_20261212.tar.gz`（`2.291 GiB`，5 文件，`sha256: fbe4fd4ee0eb...`）+ `SHA256SUMS.txt` + `backup_manifest.json`；`tar -tzf` 与 `sha256sum -c` 全通过，零原图/缓存/环境/密钥。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/EXPERIMENT_AUDIT.md) = **`PASS`**（`independent_reproduction: NOT_RUN`，提示 Stage D 冷备截断于 Stage E 报告导出前，最终报告随 Git 保存）。
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/CLAIMS_FROM_RESULTS.md) = **`SUPPORTED_WITH_EXPLICIT_SCOPE_BOUNDARIES`**。
  - **精确下一步**：待用户审阅 S34 报告与 6 张论文高清图后，按需执行本地 `rsync` 冷备下载（见 [05_server_backup_specification.md](../thesis_paper_pack/05_server_backup_specification.md)）、手工 `git commit/push` 及可选的 CodaBench `test35` 分项补录，随后立项下一阶段高天花板路线。

[权威报告](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/README.md) · [实验审计](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/CLAIMS_FROM_RESULTS.md) · [备份核验](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/backup_verification.json) · [S34 任务书](S34_THESIS_PAPER_SUPPLEMENT_AND_BACKUP_TASK.md) · [S34 冻结协议](../../manifests/protocols/s34_thesis_paper_supplement_and_backup_20261212.yaml)

---

<!-- S33_RUNTIME_HANDOFF -->
## 前序阶段 · S33 已完成并归档（`COMPLETED_NEGATIVE_PRIMARY_GATES_NOT_MET / NO_PROMOTION` · 审计 `WARN` · 决定 `CLOSE_S33_POST_HOC_VG_FSCA_ROUTE`）

- **状态声明**：服务器端已按冻结协议 `s33_vg_fsca_fast_slow_and_fdta_sota_20261211` 在 `tmux` 会话 `s33` 全流程执行完毕（`Stage A0 → A1 → B → C → D(NOT_TRIGGERED) → E`），完成确定性原始 CSV 核验与两路独立只读审阅。**总耗 `6.815h` 墙钟 / `8.481 GPUh`（`61/61` 次受保护启动严格使用物理 GPU `{1,2,3,4,6,7}` UUID，物理 GPU `0/5` 零触碰）/ `7.257 GiB` 额外磁盘**；原 `mot-det`（`310` 包）与历史 S26–S32 工件零修改；未执行自动 `git commit/push` 或 CodaBench 上传。
- **Part A · 独立快慢 Pareto（DanceTrack `val25` `25,508` 帧 · 冻结 S27 `B2_PAFPN_RT seed73`）**：
  - `Stage A1` 冒烟门 (`dancetrack0004`) 通过（`A2 = 61.669719` vs `A0 = 61.379665`，`+0.290054`，`4.463 GiB`，`0.055h`）。
  - 全量 `val25`：`A0_B2_PAFPN_RT_FAST = 60.246217 HOTA / 45.359015 AssA / 60.893389 IDF1 / 2109 IDSW @ 19.124 FPS / 0.755 GiB`；`A1_SMP_MARGIN_ONLY_CTRL = 60.120159 @ 12.734 FPS`（`val25 SAM2 24.224%`）；`A2_B2_VG_FSCA_SAM2L = 60.145807 @ 13.060 FPS / 4.463 GiB`（`val25 SAM2 22.754%`, `61` 次纠偏）。`A2` 相对黑盒 `A1` 略占优（`+0.025648` 且更低触发），但相对快基线 `A0` 净差 **`-0.100410 HOTA`** 且训练标定阈值迁移到 `val25` 超出 `<= 15%` 门限（`pass_gate = false`，条件 `5%/10%` Pareto 未触发）。
- **Part B1 · CVPR 2026 `FDTA`（官方 `DanceTrack.pth` · 纯 RGB 无深度图推理）**：
  - **强制零泄漏审计**：`B0_FDTA_ORIG = 64.638019 HOTA / 55.763865 AssA / 75.275916 DetA / 69.837780 IDF1 / 2694 IDSW @ 10.433 FPS`（处于 `[63.0, 74.5]` 区间，判定 `CASE_1_CLEAN_DANCETRACK_VAL25 / CLEAN_TRAIN_ONLY`），并定量记录 `object_max_runnerup_competing_drops=3688` 与 `post_gap_miss_tolerance_deletions=1377`。
  - **受控消融（`val25`）**：上游简单切换 `B1_FDTA_HUNGARIAN_CTRL` 达 **`64.918709 HOTA / 56.315762 AssA / 2531 IDSW @ 10.510 FPS`**（`+0.280690 HOTA / -163 IDSW` vs `B0`）；事后硬特征掩蔽+余弦重连 `B2_FDTA_VG_HYGIENE = 63.094282 HOTA / 3244 IDSW @ 10.406 FPS`（`-1.543737` vs `B0`）；`B3_FDTA_VG_FSCA_SAM2L = 63.012350 HOTA @ 6.818 FPS / 4.430 GiB`（`val25 SAM2 48.518%`, `288` 次纠偏）。两支线均未过晋级门（`NO_PROMOTION`），`B3_CTRL` 与 `test35` ZIP 均 `NOT_TRIGGERED`。
- **审阅结论与精确下一步**：
  - [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/EXPERIMENT_AUDIT.md) = **`WARN`**（全量 `1,872` 单元格 CSV 对齐、GPU `0/5` 排除、环境不变量、零 `val` 调参均核验无误；保留早期 `s33_a1_part_a_cal*` 失败/超预算试次及 `val25` 触发率漂移披露；`independent_reproduction: NOT_RUN`）。
  - [`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`**。
  - **精确下一步**：按反兔子洞政策正式关闭 S33 事后外挂路线（**`CLOSE_S33_POST_HOC_VG_FSCA_ROUTE`**，禁止 `val25` 事后调参）；已完整交付审阅报告与干净工作区，等待用户确认后可另行通知提交/推送（`NO auto commit/push`）。

[权威报告](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/README.md) · [实验审计](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/CLAIMS_FROM_RESULTS.md) · [S33 任务书](S33_VG_FSCA_FAST_SLOW_AND_FDTA_SOTA_TASK.md) · [S33 冻结协议](../../manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml)

---

<!-- S33_DESIGN_HISTORY -->
## 立项历史 · S33（`DESIGN_READY_NOT_RUN` 原立项设计摘要）

- **状态声明**：研究端已于 2026-12-11 完成 S32 复核与路线 B 上游真实代码/权重实查（核验 `Spongebobbbbbbbb/FDTA` 具备完整 `.py` 源码与 HF `DanceTrack.pth` / `SportsMOT.pth`，且 `submit_and_evaluate.py` 推理零深度图依赖），并经用户确认采用 **A + B1 组合推进**，冻结 S33 协议与任务书（**尚未执行、尚未产生任何新指标**）。
- **核心设计（零重训、零主环境修改、复用已落盘 `sam2.1_hiera_large.pt`）**：
  - **Part A（100% 本地资产自洽 · 轻量 TBD 快慢 Pareto）**：以第 3 章 `B2_PAFPN_RT (S27 s73, 19.40 FPS)` 为快系统，在 `<= 15%` 冲突帧唤醒共享局部短窗口 `SAM 2.1 Large` 仲裁器，受控对比 `A0_B2_PAFPN_RT_FAST` / 黑盒 `A1_SMP_MARGIN_ONLY_CTRL` / 双门控 `A2_B2_VG_FSCA_SAM2L`（过门自动补齐 `5%/10%/15%` Pareto 曲线）。
  - **Part B1（CVPR 2026 `71.7–74.4` SOTA 锚点 `FDTA` + 跨范式插件）**：先对 HF `DanceTrack.pth` 执行**强制零泄漏切分审计**（若检出 `val25 HOTA > 78.0` 即自动切换干净 `SportsMOT val45` 作为未见验证集，绝不泄漏主张）；再针对 `FDTA/models/runtime_tracker.py` 三大短板受控验证 `B0_FDTA_ORIG` / `B1_FDTA_HUNGARIAN_CTRL` / `B2_FDTA_VG_HYGIENE`（零 SAM2）/ `B3_FDTA_VG_FSCA_SAM2L`（共享局部 `SAM 2.1 Large`）。
  - **硬件与预算**：永久排除物理 GPU `0/5`，仅用固定 UUID `{1,2,3,4,6,7}`；硬顶 `<= 10.0h / 45.0 GPUh / 30.0 GiB`；过门条件打包盲测 `test35` ZIP（绝不自动上传或 `commit/push`）。
- **精确下一步**：待用户确认提交并推送 S33 任务书与协议后，交由服务器端按 `Stage A0 → E` 执行。

[S33 任务书](S33_VG_FSCA_FAST_SLOW_AND_FDTA_SOTA_TASK.md) · [S33 冻结协议](../../manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml)

---

<!-- S32_RUNTIME_HANDOFF -->
## 前序阶段 · S32（`PARTIAL_PART1_COMPLETED_PART2_BLOCKED` · 审计 `WARN`：Part 1 `PASS` 三基准收口 · Part 2 `BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）

- **执行与资源**：总耗 **`0.266h / 1.028 GPUh / 1.731 GiB`**（`14` 次受保护 GPU 启动严格限于物理 GPU `1,2,3,4,6,7` UUID，物理 GPU `0/5` 与 `310`-包原 MOT 主环境零变更，S26–S31 零覆写，无自动 `commit/push` 或 CodaBench 上传）。
- **Part 1（`MOT17-val-half` 7 段 FRCNN / `2,659` 帧 · 纯 `PolicyTracker STRICT_HIGH_EMIT` 全部 `14/14` 组完成官方 TrackEval）**：
  - `B0_OCSORT_USEBYTE = 61.798 HOTA`（`AssA 64.815`, `IDSW 268`） | `B0_KALMAN_MATCHED = 61.688 HOTA`（`AssA 64.047`, `IDSW 301`）
  - **域内 3 种子（干净 `bytetrack_ablation`）**：`B1_PAFPN_RT_INDOMAIN = 62.322 ± 0.065`（`AssA 65.194`, `IDF1 72.246`, `IDSW 243.7`）→ **`B2_PAFPN_RT_INDOMAIN = 62.713 ± 0.143 HOTA / 65.929 AssA / 72.740 IDF1 / 245.0 IDSW`**（**`3/3` 种子全胜 B1 `+0.391 HOTA` `[+0.438, +0.273, +0.464]`、`+0.735 AssA`、`+0.494 IDF1`**，`6/7` 序列胜出，动态拥挤段 `MOT17-11 +1.759 / MOT17-10 +1.482 / MOT17-05 +1.093`；`IDSW +1.3` 基本持平）。
  - **校准迁移 3 种子（`402` 帧 `MOT17-train-half` 尾段标定）**：`B1_TRANSFER = 62.497 ± 0.331` → `B2_TRANSFER = 62.683 ± 0.559`（均值 **`+0.185 HOTA / +0.284 AssA`**，`2/3` 正 `[+0.671, -0.455, +0.340]`，含 S26 上游 MOT17 预训练披露）。
  - **第 3 章三基准满贯收口**：`B2_PAFPN_RT_Y2` 在 **DanceTrack `val25`（`+2.544 HOTA / +3.587 AssA`）**、**SportsMOT `val45`（`+1.404 / +2.510`）**、**`MOT17-val-half`（`+0.391 / +0.735`）** 全面超越 `B1` 与 `B0`，且增益随遮挡/非线性运动复杂度呈清晰物理梯度。
- **Part 2（`TripleJoy/SAM2MOT` 上游尚未发布源码 · `BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）**：已克隆 `/media/imc/data/mot-data/third_party/SAM2MOT`（commit `7bdae12`）并下载官方 `898,083,611 B` `sam2.1_hiera_large.pt`（SHA-256 `2647878d...`），核查确认仓库仅含 `README/LICENSE/assets`（**`0` 个 Python 文件**，`README.md` 标注 `Incoming: We will release our code soon`）。遵循协议干净阻断，Stage A2 / C / D1 / D2 / D3 全部记为 `BLOCKED_NOT_RUN`，`test35` `NOT_TRIGGERED`。
- **审阅与下一步**：[`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/EXPERIMENT_AUDIT.md) = **`WARN`**（Part 1 `PASS`/ACCEPTED、`1,008` 单元格零误差、`390` 工件哈希匹配；Part 2 `BLOCKED_NOT_RUN`、`independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/CLAIMS_FROM_RESULTS.md) 确证第 3 章 `B2_PAFPN_RT_Y2` 可正式结题，Part 2 需研究端切换可行路径后立项 **S33**：① **选项 A（独立快慢协同 D2，免第三方跟踪器）**：直接基于已落盘 `sam2.1_hiera_large.pt + sam2` 环境对 `B2_PAFPN_RT` 做局部冲突窗 `FAST_SLOW_VIS_GATED_SAM2` vs `SMP_MARGIN_ONLY_CTRL`；② **选项 B**：采用真正已开源的 `70+` 跟踪器（如 `MOTIP` / `FDTA`）；或 ③ **选项 C**：在新协议下显式以 `CUSTOM_SAM2MOT_2504_04519` 自行复现并过 `dancetrack0004 >= 62.0` 门。

[权威报告](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/README.md) · [实验审计](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/CLAIMS_FROM_RESULTS.md) · [三基准汇总](../../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/three_benchmark_summary.csv) · [任务书](S32_MOT17_CLOSURE_AND_SAM2MOT_FAST_SLOW_SOTA_TASK.md) · [冻结协议](../../manifests/protocols/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211.yaml)
---

## 前序阶段 · S31（`STOPPED_PARTIAL / NO_PROMOTION` · **用户决定不补跑 MOT17 · 正式归档收口**）

Track 1/2已完成，主门均失败：Dance Hybrid `60.270590 ± 0.722408 HOTA`（vs Y2 `+0.663263`，未过 `60.40 / +0.80`），Sports Hybrid vs Y2 `−0.820730`。OCC vs剪影的 HOTA/AssA 为Dance `−0.538514 / −0.741290`、Sports `+0.168876 / +2.110472`，两域共同改善门失败（且 Dance/Sports 均弱于 Y2，`−1.025297 / −0.462729`）。无晋级或test35打包/上传。

MOT17数据与官方ablation权重已成功获取；14个半分特征范围完成，6组plain迁移轨迹仅为未评分工程产物。Hybrid标定出现 `Nonfinite Hybrid-OC Kalman prediction`，6个迁移attempt失败/取消；域内训练和对照未启动，官方评分 `0/26`。停机收据为 `2026-12-11 02:38 +08`、`3.853813 h / 14.168567 GPUh / 14.537 GiB`。原8h墙钟预算现已过期，日历经过时间不能伪报为新增训练compute。

确定性核验与两路独立只读审阅均已完成：核验覆盖14,175个官方源指标单元、540个种子摘要值、204,390步全拟合日志、55份禁用GPU0/5的UUID/PCI启动归档、310包环境快照（Sports匿名RAM已释放，90份哈希回执相等不等于独立重算原ROI）；独立审阅裁定 [`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/EXPERIMENT_AUDIT.md) = **`WARN`**（Tracks 1/2 完整核验、`MOT17` `0/26` 未评分、`independent_reproduction: NOT_RUN`，初始两次配额错误 trace 保留），[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`**。停止后的CPU工程取证已完成：19.946447秒/853步，定位train帧298负面积、299帧NaN；零GPU/训练/评分，脱离运行时的修复草案（`local/s31_mot17_runtime_repair_v3/proposal.yaml`）未安装、未运行 GPU 门。

[权威报告](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md) · [实验审计](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/CLAIMS_FROM_RESULTS.md) · [完整覆盖](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/coverage.json) · [确定性核验](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/post_execution_checks.json) · [任务书](S31_HYBRID_MOTION_OCC_MECHANISM_AND_MOT17_TASK.md) · [冻结协议v2](../../manifests/protocols/s31_hybrid_motion_occ_mechanism_and_mot17_20261210.yaml)

下一步：**用户决定本轮就此归档，不补跑 MOT17**；S31 正式以 `STOPPED_PARTIAL / NO_PROMOTION` 收口（保留 Tracks 1/2 负结果、MOT17 `0/26` 失败证据与 CPU 故障定位候选，不启动 GPU、无晋级或新 `test35` 包，原 8h 墙钟预算已过期不续期）。后续仅开展研究端复核与新机理路线立项，不复活 S27/S30/S31 增量变体。

---

<!-- S30_V2_RUNTIME_HANDOFF -->
## 前序阶段 · S30 v2（`COMPLETED_STAGE_E` · 审计 `PASS` 暂定 · 决定 **`NO_PROMOTION / STOP_ROUTE`**）

S30 v2 已完成 Stage A0 → E 全流程并停止（`7.191h <= 10.0h` 墙钟、`33.776 <= 45.0 GPUh`、新增磁盘 `688.6 MB / ~0.641 GiB <= 35.0 GiB`，物理 GPU `0/5` 全程未触碰，S30 v1 与 `310`-包原 MOT 主环境零修改，`report_verification.json = PASS` 覆盖 `7,659` 指标单元 / `56` 总体行 / `795` 逐视频行，无自动 `commit/push` 或 CodaBench 上传）：

- **机理对齐 `PASS` vs 闭环跟踪解离**：在 11 段留出 `val` 离线审计（`6,147,099` 网格细胞）中，`B2_PAFPN_RT_SAM2_DISTILL` 高度贴近 SAM 2.1 伪掩码分布（总体 `L1 0.4626 -> 0.1142`，`AUROC 0.6676 -> 0.9605`，`Pearson r 0.2584 -> 0.8899`；排球 `L1 0.4931 -> 0.1083`、`AUROC 0.9620`），预测均值由 `Y2` 的 `0.804` 收紧至符合人体剪影占空比的 `0.396`（参照均值 `0.408`）。
- **SportsMOT `val45`（`CROSS_TRACKING_DETECTOR_TRANSFER`）主张 1 `FAIL`**：`B2_SAM2_DISTILL` 总体 `58.944 ± 0.293 HOTA / 48.801 AssA / 2,080.3 IDSW` 低于 `B2_Y2`（`59.575 ± 0.500 HOTA / 51.708 AssA / 1,725.7 IDSW`）；排球 `15` 段仅 `66.735 ± 0.608` 低于 `B2_Y2`（`67.389`，`Δ = [-0.155, -0.709, -1.098]`）与 `B1`（`68.225`）。校准选择更高 `HIGH=0.58`（`B1/Y2=0.51`）删减 `13,480.3` 跨视野 FP 抬升了 `DetA/MOTA`，但三项运动关联 `AssA` 全部下降（`-3.200 / -1.736 / -4.278`）。
- **DanceTrack `val25` 主张 2 `NOT_MET`（`test35_trigger = False`）**：同阈值 `HIGH=0.35 / LOW=0.30` 下，`B2_SAM2_DISTILL` 取得 **`59.121 ± 0.141 HOTA / 43.737 AssA / 2,211.0 IDSW @ 19.261 FPS / 0.755 GiB`**（`3/3` 胜 `B1 57.064`，`0/3` 胜 `B2_Y2 59.607 ± 0.583 / 44.345 AssA`，未达 `60.10` 或 `+2.50` vs `B1` 门限）。
- **零 GT 在线教师基线 `TEACHER_YOLOX_SAM2_REF`（全 `25/25` 段）**：实测 `30.346 HOTA / 79.575 DetA / 11.665 AssA / 83,115 IDSW @ 1.642 FPS / 5.114 GiB`（含解码与双环境 IPC），轻量蒸馏学生快 `11.7×`、显存低 `6.8×`、HOTA 高 `+28.78`。
- **审阅与下一步**：两路新鲜独立只读审阅已收束——[`EXPERIMENT_AUDIT.md`](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/EXPERIMENT_AUDIT.md) 为 **`PASS`**（暂定，`independent_reproduction: NOT_RUN`，已披露 Dance `seed 13` 历史非严格标定与 `Teacher/Student` 测速边界差异），[`CLAIMS_FROM_RESULTS.md`](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/CLAIMS_FROM_RESULTS.md) 裁定关闭 S30 蒸馏增效支线（**`NO_PROMOTION / STOP_ROUTE`**，禁止在 S30 上追加救火微调），仅研究端复核并转向机理真正不同的下一主线。

[权威报告](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/README.md) · [实验审计](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/CLAIMS_FROM_RESULTS.md) · [任务书](S30_V2_SAM2_PIXEL_VISIBILITY_DISTILLATION_TASK.md) · [协议](../../manifests/protocols/s30_sam2_pixel_visibility_distillation_v2_20261210.yaml)

---

## 前序阶段 · S30 v1（`STOPPED_PARTIAL` · 审计 `PASS` · 主张 `no` · 不可变保留）

SAM2 隔离环境与 GPU 1 十帧冒烟通过（原 MOT `torch 2.6.0+cu124` 环境无变更）；A1 完成 5 段诊断训练视频掩码提取与审计，4/5 质量指标全部通过（无遮挡覆盖 `0.4722`、高遮挡 `0.3102`、遮挡对比 `-0.1620 <= -0.05`、与 `y2` L1 分歧 `0.5164`、峰值显存 `<= 1.1558 GiB`），仅因 6 卡按实测帧率加 `1.15×` 余量推算 Stage B 掩码耗时 `3.0189h > 3.000h` 门限触发 `RuntimeError('A1_TEACHER_MASK_GATE_NOT_MET')` 按门停机（`0.8489h / 0.7367 GPUh`，GPU `0/5` 零触碰）。下游 Stage B–D 全部明确标 `NOT_RUN`。已完成独立只读完整性审计（`PASS` 暂定）与结果到主张审阅（`claim_supported: no` 暂定），`independent_reproduction: NOT_RUN`，现由 **S30 v2** 接续执行。

[部分报告](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/README.md) · [实验审计](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/CLAIMS_FROM_RESULTS.md) · [任务书](S30_SAM2_PIXEL_VISIBILITY_DISTILLATION_TASK.md) · [协议](../../manifests/protocols/s30_sam2_pixel_visibility_distillation_20261210.yaml)

---

## 前序阶段 · S29（`COMPLETED_STAGE_E` · `NO_PROMOTION / STOP_CURRENT_VARIANT`）

Stage E已完成并停止，数值晋级门=False；主协议VDA相对BASE ΔHOTA=+0.297773、ΔAssA=+0.303870。完整性审阅`WARN`、主张判断`no`，同家族暂定。副协议ΔHOTA=-0.808674；主协议IDSW+65、高交叠+105，决定`NO_PROMOTION / STOP_CURRENT_VARIANT`。研究端复核定位到 `VDA-Adapter` 残差比值 `||delta||/||original||` 膨胀至 `0.716`（`out_proj_norm=2.58`）且对无遮挡帧无条件叠加、两臂 `native_id_loss` 几乎重合，按防陷入规则正式关闭当前端到端 `R50-DETR MOTIP` 微调支线，切换至 S30。

用户授权协议v2，三组统一det/newborn=0.50/0.50；主hungarian@0.30、副object-max@0.20。历史S16的64.520使用0.30/0.60，仅作背景；相对官方+0.8门使用本轮同阈值ZERO_FT实测值。GPU0/5全程排除；不自动开启S30、多seed、test35、SportsMOT或commit/push。

[权威报告](../../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md) · [完整性审阅](../../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/CLAIMS_FROM_RESULTS.md) · [冻结协议](../../manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml)

<!-- S28_RUNTIME_HANDOFF -->
## 前序阶段 · S28 冻结 `PAFPN + MOTIP v2` 复核（2026-12-09 · `COMPLETED` · 决定 `CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`）

S28 完成冻结 `PAFPN` + 轨迹列对齐 `MOTIP v2`（`use_aux_loss=True`, `G=4`, `24` 轮，`seed 13`）全流程：Stage A 1-epoch 门全通过（`CE 0.2147 / 0.1847`, `top-1 93.68% / 95.42%`, 留出尾帧代理 `81.98 / 79.78`），24 轮后 **`YOLOX_MOTIP_BASE_V2` 取得 `58.969 HOTA / 43.318 AssA / 3,264 IDSW @ 16.95 FPS (0.824 GiB)`**，**`YOLOX_VDA_MOTIP_OUR_V2` 取得 `56.106 HOTA / 39.546 AssA / 4,104 IDSW @ 16.53 FPS (0.825 GiB)`**（`-2.862 HOTA / -3.772 AssA`，`7/0/18`）。研究端独立对账零误差并定位两臂 10 轮后即达 `99.5%–100%` 训练记忆过拟合，且 `OUR_V2` 质量缩放叠加于含 2D 坐标的特征并选出更松 `nb_th=0.55`，按协议正式关闭冻结 `PAFPN + MOTIP` 支线（`CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`）。同时，S26–S28 在同冻结 `train40 YOLOX-X` 底座上确立了 `B2_PAFPN_RT`（`356K` 参数、`59.607 ± 0.583` `val25` / **`61.80` 官方 `test35`** / `19.40 FPS` / `0.755 GiB`）全面领先纯运动 `B0`、无掩码 `B1`、86M 外挂 `ViT-B/16` 与 18.6M 冻结 `MOTIP` 的四范式优势。GPU `0/5` 零触碰，资源 `4.019h / 15.229 GPUh / 0.325 GiB`。当前等待研究端选定下一阶段 `70+` 高天花板路线（S29 未启动）。

[S28 权威报告](../../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md) · [实验审计](../../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/EXPERIMENT_AUDIT.md) · [结论范围](../../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/CLAIMS_FROM_RESULTS.md) · [官方 test35 阶段成果](../milestones/dancetrack_test35_codabench_20261209.md)

<!-- S27_RUNTIME_HANDOFF -->
## 前序阶段 · S27 `PAFPN_RT` 3 种子确认与官方 `test35` CodaBench 盲测（`COMPLETED` · Part 1 `PASS` · 审计 `WARN` 暂定）

**2026-12-09 官方 `test35` 阶段成果（用户回报 CodaBench 线上 `seed 73` 盲测 HOTA）：** 同冻结 `train40 YOLOX-X` 底座下，**`B0_OCSORT_USEBYTE = 56.60` → `B1_PAFPN_RT_s73 = 60.00`（`+3.40`）→ `B2_PAFPN_RT_s73 = 61.80 HOTA`（`+5.20` vs `B0`、`+1.80` vs 等参 `B1`）**，详见 [官方 test35 阶段成果汇总](../milestones/dancetrack_test35_codabench_20261209.md)（分项 `DetA/AssA/MOTA/IDF1` 与 `s13/s37` 待补录）。

Part 1 完成 8 组 `val25` 与 7 份官方 `test35` ZIP（`35` 段 / `38,551` 帧，`READY_NOT_SUBMITTED`，无线上分数）：**`B2_PAFPN_RT` 三种子均值 `59.607 ± 0.583 HOTA / 44.345 ± 0.901 AssA`**，相对配对 `B1_PAFPN_RT`（`57.064 ± 0.115`）净胜 **`+2.544 HOTA / +3.587 AssA`**（`3/3` 正增量；剔除复用 `seed 13` 非严格代理标定差异后，`seed 37/73` 净胜 `+1.941 / +3.156 HOTA`），且超越零外观控制 `B0_KALMAN_MATCHED`（`54.270`）与 `B0_OCSORT_USEBYTE`（`54.547`），Part 1 确认门通过。逐视频三种子均值胜/平/负 `17/0/8`（最差 `dancetrack0014 -4.097`），高交叠 `IDSW` 较 `B1` 全降而总 `IDSW` 略高于原生 `B0`。Part 2（`MOTIP v2`）停于 100 步 CE 短测门（末 20 步 `3.975 / 3.973 >= 1.20`），未启动长训或评测（不构成对长训上限的否定）。工作区确定性审计为 **`WARN`**（`30/30` GPU 作业仅用 `1,2,3,4,6,7`，GPU `0/5` 零触碰，`1.487h / 5.296 GPUh`；`independent_reproduction: NOT_RUN`）。下一步由研究端复核报告并决定后续路线或上传 `test35` 包，未自动提交/推送。

[权威报告](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md) · [实验审计](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/EXPERIMENT_AUDIT.md) · [结论范围](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/CLAIMS_FROM_RESULTS.md)

<!-- S26:s26_yolox_train40_realtime_and_motip_20261209 -->
## 前序阶段 · S26 满血 `train40 YOLOX-X` + 实时共享 `B2` + `YOLOX-VDA-MOTIP`（`COMPLETED_PROMOTION_GATE_NOT_MET`）

北京时间 2026-12-09 05:44:40 完成 S26（`5.580h / 26.346 GPUh`，额外占盘 `14.80 GiB`，物理 GPU `0/5` 零触碰）。Stage B 满血 `train40 YOLOX-X 800×1440` 静态 **`DetA = 82.595`**（`@0.45`，GPU 1 `22.51 FPS`）大幅过门。**重大突破**：轻量单次前向共享特征 **`B2_PAFPN_RT`（`59.473 HOTA / 44.037 AssA / 59.268 IDF1 / 89.773 MOTA / 2,072 IDSW / 1,384 高交叠 IDSW / 19.40 FPS / 0.755 GiB / 356K 参数`）全方位 Pareto 反超外挂 `ViT-B/16` 版 `B2_VIT_T40`（`59.371 / 16.62 FPS / 1.064 GiB`）**，相对 `B1_PAFPN_RT` 净增 `+2.535 HOTA / +3.556 AssA / -186 高交叠 IDSW`，相对原生 `B0 (54.547)` 净增 `+4.926 HOTA / +6.371 AssA` 且高交叠 IDSW 仅 `+5`（仅因单 `seed 13` 距 `60.0` 硬线差 `0.527` 形式记作未过门）。Track 2（`MOTIP 13.977/15.253`）代码复盘实锤因缺归一化 2D 框坐标编码与 `TrajectoryModeling` 多帧接口导致盲猜（`CE ~ 2.02`），均由 **S27** 承接封板与单轮修复。
- [S26 权威报告](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md) · [结论范围](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/CLAIMS_FROM_RESULTS.md) · [实验审计](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/EXPERIMENT_AUDIT.md)

---

## 前序阶段 · S25 路线 A `DEIM 640` 探针与 S21–S24 二次备份（`DETECTOR_GATE_NOT_MET` · 备份 `PASS`）

北京时间 2026-12-08 22:34:34 关闭 S25 主尝试（`4.465h / 20.456 GPUh`）。**Stage A0 二次备份 100% 通过**：已核验产出 `mot_core_thesis_bundle_20261208.tar.gz`（`719 MB`）与 `mot_optional_aux_weights_and_dets_20261208.tar.gz`（`2.40 GB`）及 `SHA256SUMS.txt`。[备份核验](../../reports/feasibility/s25_deim_vda_motip_e2e_20261208/backup_verification.json)

Stage B `DEIM (D-FINE-L 640×640)` 12 轮在 `val25` 静态 `DetA` 最高仅 `78.582 < 79.5`（`DEIM_OCSORT_BYTE = 52.294 HOTA, FN 30,678`，弱于 `train32 YOLOX-X FN 16,259`），触发预设硬门精准止损，未浪费 Stage C 算力，转由 **S26** 接管。[权威报告](../../reports/feasibility/s25_deim_vda_motip_e2e_20261208/README.md) · [结论范围](../../reports/feasibility/s25_deim_vda_motip_e2e_20261208/CLAIMS_FROM_RESULTS.md)

---

## 前序阶段 · S24 标定收口、`test35` 打包与 `SportsMOT` 外推（`COMPLETED`）

北京时间 2026-12-08 16:43:50 完成并停在 Stage E，消耗 4.435 小时、17.544 GPUh。val25 按冻结门选定 `STRICT_HIGH_EMIT`。B2 均值 58.374 HOTA，高交叠切换比 S23 原策略少 9.7 次，仍比原生 OC-SORT 多 177.3 次。九份 test35 ZIP 已核验，线上分数待官方评测。[权威报告](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md)

SportsMOT B2 对配对 B1 的 HOTA/AssA 均值差分别为迁移 +0.877/+2.126、域内复训 +0.742/+1.108。两条路径的总体 HOTA 均为 3/3 正增量。域内复训排球 HOTA 为 3/3 下降，均值差 −1.145。首次磁盘版阻断已保留，内存版复用原检测完成。审计为 `WARN`、结论为 `partial`，均属同家族暂定审阅。[结论范围](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/CLAIMS_FROM_RESULTS.md)

---

## 前序阶段 · S23 确认与 `val25` 盲测（`COMPLETED` · 离线归档复核完成）

北京时间 2026-12-08 03:21:49 完成并停在 Stage E（`3.310h / 9.719 GPUh`）。dev8 的 B2 对 B1 三种子均值提升 **2.532 HOTA / 3.056 AssA**，确认门通过；B2_LONG 的 46.341 HOTA 低于 48.741 门槛；2×2 消融确认核心增益主要来自邻域空间掩码（单贡献 `+2.770 HOTA / +3.339 AssA`）。val25 对配对 B1 提升 **2.301 HOTA / 3.136 AssA / 18/25 胜出 / -98.7 高交叠 IDSW**（对 B0 `+4.268 HOTA / -430 缺口后切换`，唯一未过条款为相对原生 `B0` 高交叠 IDSW `+187`）。[S23 复核](../s23_research_review_20261208.md) 证实相对 `B0` 多出的连续切换主要源于覆盖率差（`FN: 16,259 -> 11,651`）与 `train32` 标定贴底选 `(0.35, 0.30)`。[权威报告](../../reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) · [结论范围](../../reports/feasibility/s23_b2_confirm_and_scale_20261208/CLAIMS_FROM_RESULTS.md)

---

## 前序阶段 · S22b 方案 X 第 2 轮（`COMPLETED` · 仅 B2 通过晋级门）

北京时间 2026-12-07 22:18:59 完成并停在 Stage E。**`PROMOTION_GATE_MET` 仅适用于 B2**。相对最强学习对照 B1，B2 的 HOTA / AssA 提升 3.168 / 3.885 点，7/8 段胜出，高交叠 IDSW 减少 76 次。B2 的 HOTA 高于冻结 B0 4.572 点，总 IDSW 多 189 次。完整组 X 未通过全部门槛。结论限于 seed 13、复用 dev8 和冻结 S21 检测。[权威报告](../../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md) · [结论范围](../../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/CLAIMS_FROM_RESULTS.md)

---

## 前序阶段 · S22 方案 X 第一轮（`PROMOTION_GATE_NOT_MET` / 审计 `WARN`）

北京时间 2026-12-07 20:19:50 完成并停在 Stage E，裁决为 **`PROMOTION_GATE_NOT_MET`**。完整组 X 对最强静态对照 B1a 的 HOTA 和 AssA 分别低 3.491 和 4.439 点。对等容量学习对照 B1 分别高 0.762 和 0.744 点，未达门。掩码组 B2 对 B1 分别高 3.080 和 3.328 点，总体 HOTA 仍低于 B1a。结论限于 S21 冻结 PAFPN 特征、seed 13 与复用 dev8。[权威报告](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/README.md)

研究端已定位 PAFPN 回退、`row_null` logits 未校准与无条件 `shift` 根因，并正式立项 **S22b** 作为方案 X 收官修订轮。S23 未启动。[结论范围](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/CLAIMS_FROM_RESULTS.md)

---

## 前序阶段 · S21 洁净 YOLOX-X 底座（`FOUNDATION_GATE_MET` / 审计 `PASS`）

北京时间 2026-12-07 18:40:12 完成 Stage E。**`FOUNDATION_GATE_MET`**。两组在 0.30 均通过。MOT17 初始化组总体/拥挤三段 DetA 为 76.493/69.974，胜过 S17 7/8 段，按冻结规则选定。已归档该组的完整 train32 检测缓存（32 段、34,231 帧）。[权威报告](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)

两组开启 Byte@0.60 均提高总体 HOTA，同时增加身份切换。COCO 延长组的 Byte@0.60 在六组中总体 HOTA 最高（43.556）。证据限于复用 dev8 与 seed 13。研究端已基于选定的 MOT17 检测流冻结 **S22 方案 X**。[投入与证据](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/EXPERIMENT_AUDIT.md) · [结论范围](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/CLAIMS_FROM_RESULTS.md)

---

## 前序阶段 · S20 YOLOX-X 检测底座（`FOUNDATION_GATE_NOT_MET` / 已完成停机）

北京时间 2026-12-07 11:08:58 完成并停在 Stage E。冻结裁决为 **`FOUNDATION_GATE_NOT_MET`**。洁净检测 DetA@0.60 总体 72.509（门槛 75.0）、拥挤三段 64.448（门槛 66.0）。在 0.30 下相对 S17 胜出 7/8 段。OC-SORT 的 HOTA 36.063 → 39.009，AssA 22.806 → 22.848，IDSW 997 → 1,070。结果限于 seed 13 和复用 dev8。[权威报告](../../reports/baselines/s20_clean_yolox_foundation_20261207/README.md)

Stage C 在 COCO 推理写完缓存后因 GPU1 空闲采样退出，复核通过后复用原缓存并补齐洁净组。总墙钟 10.178 小时，包含 6.551 小时中断，超过 10 小时目标但在 14 小时硬上限内。GPU 记账 18.666 GPUh。研究端已复核并立项 **S21** 收官强化洁净 `YOLOX-X` 底座。[证据与复核](../../reports/baselines/s20_clean_yolox_foundation_20261207/EXPERIMENT_AUDIT.md)

---

## 前序阶段 · S19 六轮温启动对照（`STOP_AT_FROZEN_NUMERIC_GATE` / 当前记忆包关闭）

北京时间 2026-12-07 00:17 完成并停在 Stage E。两臂各完成六轮训练和末轮 dev8 单次评测，总墙钟 35.114 小时、209.002 GPUh。冻结裁决为 **`STOP_AT_FROZEN_NUMERIC_GATE`**。HOTA 48.421 → 49.457（+1.036 < 1.5），AssA +1.310 < 2.0。IDF1 +1.124，逐视频 HOTA 胜出 6/8，拥挤三段 IDSW 2,969 → 2,077（−30.04%）。[权威报告](../../reports/feasibility/s19_converged_warm_motip_20261205/README.md)

源指标和执行证据已复核，语义审计为同家族暂定 `WARN`。结果限于 seed 13 和复用 dev8。相对 S18，HOTA 差距缩至 1.036 点，两次训练日程不同，六轮只有一个正式评测点。拥挤三段减少的 892 次 IDSW 中有 826 次来自 `0020`，该段 HOTA 和 AssA 均下降。[完整性审计](../../reports/feasibility/s19_converged_warm_motip_20261205/EXPERIMENT_AUDIT.md) · [结论边界](../../reports/feasibility/s19_converged_warm_motip_20261205/CLAIMS_FROM_RESULTS.md)

下一步由研究端按冻结规则关闭当前记忆变体，审议以新假设单独立项的 S20。S19 保持停止，Route A、多种子和新训练均未启动。[冻结协议](../../manifests/protocols/s19_converged_warm_motip_20261205.yaml)

---

## 前序阶段 · S18 温启动洁净追踪（`COMPLETED` / 3 Epoch 数值与审计通过）

2026-12-05 05:00（北京时间）完成 Stage E（`17.564h / 104.048 GPUh`，审计 `WARN` 无 `FAIL`）。五项数值门均达到：HOTA `40.192 → 47.347`（`+7.154`）、AssA `26.397 → 35.517`（`+9.121`）、IDF1 `40.417 → 48.474`（`+8.057`）、`IDSW 4,909 → 3,500`、FP `6,339 → 5,393`、逐视频 HOTA **`8/8` 全胜**、拥挤三段 IDSW 下降 `25.36%`。`Stage A1` 扫表证实 `0020` 在 `0.15` 仍有 `4,798` 个 GT 漏检、`0044` 在 `0.30` 有 `2,929` 个高分误检；`Route A` 差异预检达 `96.56% / 97.33% / 97.30%`。因 3 epoch 下原生基线仅 `40.192` 疑似未收敛且 `0020` AssA `-1.504`，暂缓直接 `Route A`/多种子，先由 **S19** 检验 6 epoch 充分收敛表现。[权威报告](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/README.md) · [诊断](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/diagnostics.json) · [审计](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/EXPERIMENT_AUDIT.md)

---

## 前序阶段 · S17 检测底座 (`FOUNDATION_GATE_NOT_MET` / 归档候选底座)

2026-12-04 02:27（北京时间），S17 完成 Stage A–E 并停止（`7.840h / 46.056 GPUh`，审计 `WARN` 无 `FAIL`，物理 GPU `1,2,3,4,6,7` 零报错）。`motion_train32` 20 epochs 单帧微调使 `dev8 DetA` 55.893 → 67.219（+11.326 点，8/8 胜出；非拥挤五段达 82.407、`0012` 达 74.860），距绝对门 72.000 差 4.781 点（全部由未见过的极端密集 `0020=53.405` 与 `0044=49.943` 拉低）。原判定维持 `FOUNDATION_GATE_NOT_MET`，其末轮权重 `epoch20.pth` 作为 **S18** 共享检测起点启用，不改写 S17 判定。[服务器交接](S17_CLEAN_DETR_FOUNDATION_SERVER_RETURN_20261204.md) · [权威报告](../../reports/baselines/s17_clean_detr_foundation_20261203/README.md) · [完整性审计](../../reports/baselines/s17_clean_detr_foundation_20261203/EXPERIMENT_AUDIT.md)

---

## 前序阶段 · S16 Stage C v3（`AUDIT_FAIL` / 晋级暂缓）

2026-12-03 17:51（北京时间）完成两臂各 3 epoch 全微调、各一次完整 `motion_dev8` 闭环评测和 Stage D/E 导出。训练使用物理 GPU 1、2、3、4、6、7，评测使用物理 GPU1，GPU0 和 GPU5 全程排除。Stage C 记账为 105.0935 GPUh。[冻结协议](../../manifests/protocols/s16_c_runtime_v3_20261202.yaml) · [服务器交接](S16_STAGE_C_V3_SERVER_RETURN_20261203.md)

**执行完成，晋级暂缓。** 相对 `M_BASE_CLEAN`，`M_OUR_TIER1` 的 HOTA / AssA / IDF1 增加 1.984 / 2.674 / 2.604 个百分点，HOTA 胜出 5/8 段，拥挤三段 IDSW 减少 38.91%。五项数值达到冻结阈值，但完整性复核因训练槽位沿用 GT 匹配且源码额外引入未写明冻结的 `softmax(-distance/0.02)` 查询记忆混入给出 **`FAIL`**，加之 `0012/0020` HOTA 反跌及 `DetA ~ 64` 欠收敛，保留为单 seed 观察记录，由 **S17** 先重建洁净 `train32` 检测底座。[权威报告](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md) · [完整性审计](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/EXPERIMENT_AUDIT.md)

S16 前置阶段的报告单独保留，B2 仍按 `DROP_FM_RETAIN_DETERMINISTIC` 停止 FM。后续 CUDA 作业继续执行 GPU0/GPU5 排除及预检政策。[Stage A / B1](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/README.md) · [Stage B2](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/b2/README.md) · [GPU5 事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)

---

## 历史交接

查阅各轮的权威报告、指标与审计，可从 [报告索引](../../reports/README.md) 进入。新任务使用 [任务模板](../templates/server_experiment_task.md)，服务器回传使用 [报告包模板](../templates/report_bundle/README.md)。

<details>
<summary>S15 及更早阶段的交接详情</summary>

### S15 MOTIP 双候选分支与共同历史证据 (`COMPLETED` / `STOP_CURRENT_METHOD`)

- **权威证据：** [README](../../reports/feasibility/s15_motip_branch_evidence_v1/README.md)、[总体指标](../../reports/feasibility/s15_motip_branch_evidence_v1/aggregate_metrics.csv)、[逐视频指标](../../reports/feasibility/s15_motip_branch_evidence_v1/per_sequence_metrics.csv)、[诊断](../../reports/feasibility/s15_motip_branch_evidence_v1/diagnostics.json)、[检查](../../reports/feasibility/s15_motip_branch_evidence_v1/checks.json)、[完整性审计](../../reports/feasibility/s15_motip_branch_evidence_v1/EXPERIMENT_AUDIT.md)、[Claim 判定](../../reports/feasibility/s15_motip_branch_evidence_v1/CLAIMS_FROM_RESULTS.md)。
- **校准与资源门（`motion_train32`, 34,231 frames）：** 冻结官方 DanceTrack MOTIP 权重（`0` 优化步、`0` 新增参数，`inference_seed = 13`）按完整精度 `AssA -> HOTA` 唯一选定 **`Hungarian@0.3`**（`AssA = 83.151895`, `HOTA = 87.327576`）。原生闭环双分支枚举触发 `47` 事件（`45` 可评分、`7` 规则分歧，`A/A/A=37, B/A/B=3, A/B/B=3, A/B/A=1, B/B/B=1`），`32/32` 与父配置逐字节相等，开放 `dev8`。
- **`motion_dev8` 闭环与机理/耗时（`COMBINED_SEQ`, 7,565 frames）：**
  - `NATIVE`: HOTA `71.618688` / AssA `60.535204` / IDF1 `75.231450` / IDSW `692`
  - `SELF`: HOTA `72.106850` / AssA `61.366814` / IDF1 `75.606676` / IDSW `691`（`25` 触发 / `5` commits `B`）
  - `PREFIX`: HOTA `72.152436` / AssA `61.393893` / IDF1 `75.554738` / IDSW `695`（`26` 触发 / `3` commits `B`）
  - `MIX`: HOTA `72.152436` / AssA `61.393893` / IDF1 `75.554738` / IDSW `695`（`26` 触发 / `3` commits `B`）— **与 `PREFIX` 8/8 轨迹文件逐字节完全一致**（相对增量 `0`、`0/8` 胜），IDF1 略负 `SELF` `-0.051938`，对 `NATIVE` 逐视频 `2/6/0`（`0037 +4.377955`, `0044 +0.299942`），C 门失败（`metric_and_sequence_gate_pass = false`）。
  - 同状态 GT 机制门（`s15_d_mechanism_v1`）：`MIX` `26` 事件中仅 `11` 例有稳定互异 pre2 GT 锚、`6` 例在决胜帧双方可标注且 A/B 最终映射完全一致，相对 `SELF`/`PREFIX` 净收益均为 `0/0/0`（`unchanged = 12/12`），D 门失败（`mechanism_gate_pass = false`）。
  - `200` 帧同步计时（`0027` f1–200, 0 触发）：中位 `MIX / NATIVE = 14.175s / 10.787s = 1.314x`（`<= 1.5x` 通过）。
- **资源与审计（`WARN` 同家族暂定）：** 全部 GPU 阶段显式使用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，`cuda:0 -> physical GPU 1`，峰值 `1,363 MiB`，GPU 0 仅桌面进程未使用）；逐阶段墙钟求和下界 **`1.853 GPUh`**（未含计时器外前置构建，非精确毛卡时），数据盘当前约 **`589.5 MiB`**，透明保留 `s15_cache_setup_import1.failed` 前置失败。审计确认原始指标/GT 隔离/分数公式真实无伪造，但指出存在 `train` 重叠、运行时未同步哈希未跟踪源码、`active_pair_limit_frames` 未递增、`forced-A fallback` 参数覆盖风险（唯一 `no_legal_b` 事件仍选 `A`）及隐式词槽顺序限制。
- **精确下一步：** **停止当前 S15 有限分支 / `MIX` 实现**（禁止在 `dev8` 微调 `MIX` 权重或继续重跑）；交由研究端审阅 [S15 报告包](../../reports/feasibility/s15_motip_branch_evidence_v1/README.md) 与 [CLAIMS_FROM_RESULTS.md](../../reports/feasibility/s15_motip_branch_evidence_v1/CLAIMS_FROM_RESULTS.md) 后再立项具备独立可检验增量的新假设。

---

### Earlier Completed: S14 交叉后在线身份恢复 (`COMPLETED_WITH_DEVIATION` / `INCONCLUSIVE`)

- **权威证据：** [README](../../reports/feasibility/s14_online_id_recovery_v1/README.md)、[总体指标](../../reports/feasibility/s14_online_id_recovery_v1/aggregate_metrics.csv)、[逐视频指标](../../reports/feasibility/s14_online_id_recovery_v1/per_sequence_metrics.csv)、[诊断](../../reports/feasibility/s14_online_id_recovery_v1/diagnostics.json)、[检查](../../reports/feasibility/s14_online_id_recovery_v1/checks.json)。
- **dev8 结果：** T2 / SINGLE@0.10 / ACCUM4@0.10 均为 `57.571535` HOTA、`40.845335` AssA、`60.117313` IDF1、`832` IDSW。两方法共享 `334` 候选和 `40` 个共同决策事件，但均 `0` swap；40/40 事件可离线 GT 锚定，1,480 个共同标注观测中两者各错 18，ACCUM4 改善 0、误伤 0。
- **校准与资源：** train32 独立固定网格为两方法均选 `0.10`；一次 T2@0.40 父轨迹重放使用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`），`0.478648 GPUh`、峰值 `847.13 MiB`，GPU 0 未使用。数据盘新增约 `0.313 GiB`。保留 `train32_calibration_v1` 离线日志初始化失败及一次零语义 `v2` 修复。
- **审计、裁决与限制：** 同家族暂定审计 `WARN`：数字、GT 与输出政策均通过独立核对，但 80 次 `participant_missing` 中 79 次轨迹重现，改变候选覆盖。8 项门对已执行实现全部失败；对任务原定机制则证据不足。单 seed13、dev8 已多次使用，未授权 multi-seed、完整 val 或 test。
- **研究端裁决与下一步：** [11 月 30 日复盘](../s14_research_review_20261130.md)决定结束 Route B 投入，原机制保留 INCONCLUSIVE。后续设计已落实为本页顶部的 S15。

### 上一轮 S13 已完成，局部修补路线关闭

- **当前状态：** **S13（`s13_camel_calibration_and_dual_memory_20261128`）已于 2026-11-28 在物理 GPU 1 上完成 Stages A–E 全阶段并停止在 Stage E，等待研究端审阅与架构路线切换决策。** 工作树保持未提交、未推送。
- **毕业论文核心晋级/止损裁决：** **`CASE_3_STOP_CAMEL_LOCAL_PATCH_AND_PIVOT`** — Stage C 最优组 `N3_DUAL_ANCHOR_CAMEL_TH040`（`57.519` HOTA / `40.787` AssA，`dev8` 相对 `T2_TH040` `4/0/4`，`post_switch_cross = 42,454`）未能超越无新增头基线 `T2_TH040`（`57.572`）且未达 `59.1` 晋级门；依 [AGENTS.md](../../AGENTS.md) 终止 CAMEL 局部边/槽记忆修补分支，不扩展 `37/73` 或官方 `val`/`test`，交由研究端决策转向 **Route B（轨迹级交叉后漂移检测与全局图重连）** 或 **Route C（更高天花板骨干如 MOTIP2 / End-to-End）**。

---

### 1. S13 CAMELTrack 标尺校准、缺检拒识与早锚双时间尺度抗污染记忆 (`K-AnchorCAMEL`) (`COMPLETED`)

- **任务书与协议：** [S13 任务书](S13_CAMEL_CALIBRATION_AND_DUAL_MEMORY_TASK.md)；[版本化协议](../../manifests/protocols/s13_camel_calibration_and_dual_memory_20261128.yaml)。
- **执行状态：** **COMPLETED（Stages A–E 在物理 GPU 1 上顺序完成并停止在 Stage E；未执行 `git commit` / `git push`）**
- **权威报告：** [reports/feasibility/s13_camel_calibration_and_dual_memory_20261128/README.md](../../reports/feasibility/s13_camel_calibration_and_dual_memory_20261128/README.md)
- **资源与检查：** `CUDA_VISIBLE_DEVICES=1`（`NVIDIA GeForce RTX 4090 D`），物理 GPU 0 禁用且未触碰；权威净耗时 **`7.264 GPUh`**（`<= 8.5h` 预算：B `0.909h`、C `6.028h`、D `0.328h`），含透明保留之失败/重跑维修 `v1/v2` 记录的毛耗时 **`10.011 GPUh`**；额外数据盘占用 **`5.063 GiB`**（`<= 15.0 GiB`）；`checks.json` **10/10 全通过**（`24,957` 轨迹 `monotone_violations = 0`、`nonfinite_grad_steps = 0`、`reload_diff = 0.0`、936 行曲线 `0` NaN、TrackEval 导出差 `0.0`、Stage B/D 解剖 MOT 逐字节/双射一致、`16` 例配对样本、[`test_s13_camel.py`](../../tests/test_s13_camel.py) `3 passed`）。

#### Key Authoritative Findings (`motion_dev8`, `COMBINED_SEQ`, 7,565 frames)

1. **Stage B（零重训 S12 `M1` 标尺扫阈与 `0024/0053` 定向审计，`H_cal` 证伪）：**
   - `M1` `@ {0.55, 0.60, 0.64, 0.68}` 最高仅在 **`B_M1_CAL_068`**（`@0.68`）取得 **`57.079` HOTA / `40.270` AssA / `59.972` IDF1 / `945` IDSW**（较 `M1@0.40 = 57.033` 仅 `+0.046`，仍低于 `T2_TH040 = 57.572` `-0.492` HOTA）。
   - 同步校准 `dustbin=sim_threshold` 组合 `B1` 在 `B_M1_B1_CAL_062` 首次激活拒识（`4` 次）并将 `0024/0053` 后切换尾段从 `3,893` 压降至 `3,507`（`clean 6,423 -> 6,809`），但总体闭环 HOTA 跌至 `56.167`（`B_M1_B1_CAL_058` `55.953`、`0` 拒识）。两例 `0024/0053` 定向解剖确认 **`8/10` (`80%`) onset 发生于真目标缺检瞬间（`true_det_absent`）** 且 `10/10` 存在 `IoU >= 0.30` 竞争。
2. **Stage C（同 S09 C1 TE 初始化、20ep `motion_train32` 受控三联组消融，`seed=13`、`last.ckpt` @ `0.40` & `th_cal`）：**
   - `N1_KIN_SCALE_ANCHORED`（`146,305` 新增参数）：`center_loss` 有效压低 `delta_s`（train `|delta_s| = 0.00986`、val `0.08641`），但 `epoch20_val_th = 0.6804`（`th_cal = 0.54`），闭环跌至 `@0.40` `54.461` HOTA / `36.593` AssA（`@0.54`: `54.246`）。
   - `N2_KIN_OCC_DROP_SUP`（`146,305` 新增参数，`train/occ_drop_count = 38.39`，`val_th = 0.6398`，`th_cal = 0.50`）：相对 `N1 @0.40` 净增 **`+2.733` HOTA / `+4.471` AssA**，取得 `@0.40` **`57.194` HOTA / `41.063` AssA / `60.528` IDF1**（逐视频 `6/0/2` 胜 `N1`；`@0.50`: `55.470`）。
   - **`N3_DUAL_ANCHOR_CAMEL`**（`147,073` 新增参数，永久 `K=4` 早锚 4D 一致性 + `p_hist_pollute=0.25`，`train/hist_pollute_count = 62.09`，`val_th = 0.6209`，`th_cal = 0.48`，**Stage C 获胜组**）：`@0.40` 取得 **`57.519` HOTA / `81.365` DetA / `40.787` AssA / `59.550` IDF1 / `1,187` IDSW / `4,485` FN / `75.84 ms/f`**（再增 `+0.325` vs `N2`、`+0.486` vs S12 `M1_TH040` [`5/0/3`]）；`@0.48` 取得 `57.453` HOTA / `40.831` AssA / `59.674` IDF1 / `4,367` FN（逐视频 `5/0/3` 胜 `T2_TH040`）。总体较 `T2_TH040` 仍微差 `-0.052` HOTA（`4/0/4`）。
3. **Stage D（`N3+B1` 协同与全 `dev8` 解剖回放）：**
   - `N3_PLUS_B1_THCAL`（`@0.48`、`dustbin=0.48`）：`57.467` HOTA / `40.680` AssA / `60.405` IDF1 / `1,114` IDSW（`dustbin_rejected = 7`）。
   - 全 `dev8` 解剖回放（`d_winner_anatomy_dev8_v1`，与在线 MOT `8/8` 逐字节一致）：`clean_match = 34,578`、`onset_cross = 104`（`76` 例真目标缺检、`28` 例真目标在场）、`post_switch_cross = 42,454`（高于 S11 `31,791` 与 S12 `40,570`）、`fp_pollution = 1,094`（低于 S11 `1,350` 与 S12 `1,649`）。

#### Decision, Limitations & Exact Next Action

- **Decision & Limitations**: **`CASE_3_STOP_CAMEL_LOCAL_PATCH_AND_PIVOT`** — 内部消融清晰证实“遮挡缺检监督 `N2` (`+2.733`) + 永久早锚双时间尺度记忆 `N3` (`+0.325`)”有效，但 `K-AnchorCAMEL`（`57.519` HOTA）仍未超过无新增头基线 `T2_TH040`（`57.572`）且后切换尾段扩至 `42,454`，距 `59.1` 晋级门差 `-1.581` HOTA。依 1–2 轮硬止损规则终止 CAMEL 局部修补路线，不扩 multi-seed `37/73` 或官方 `val`/`test`。局限性：仅单 seed (`13`)、复用 `motion_dev8`；`S13CAMELTrackWrapper.stats["tracks_with_early_anchors"]` 汇总计数器未自增，帧级已实际执行 `_record_early_anchor` / `_build_anchor_override`；保留 `b_m1_cal_th055_v1`、`b_audit_0024_0053_m1_th068_v1`、`c_n1_*_v1/v2`、`c_n2_*_v1` 失败尝试。
- **Exact Next Action**: 交由研究端审阅 [S13 报告包](../../reports/feasibility/s13_camel_calibration_and_dual_memory_20261128/README.md)（`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`s12_reference_comparison.csv`、`learning_curves.csv`、`diagnostics.json`、`cases.jsonl`）并立项 Route B（轨迹级漂移检测与全局重连）或 Route C（更高天花板端到端/序列关联模型）。工作树保持未提交、未推送。

---

### 2. Earlier Completed Task: S12 CAMELTrack 成对运动/方向遮挡边偏置 (`C'`) 与分配对齐 (`A'`) (`COMPLETED`)

- **任务书与协议：** [S12 具体执行与回传要求](S12_CAMEL_PAIRWISE_EDGE_AND_ASSIGNMENT_TASK.md)；[版本化协议](../../manifests/protocols/s12_camel_pairwise_edge_and_assignment_20261127.yaml)。
- **执行状态：** **COMPLETED（Stages A–E 在物理 GPU 1 上顺序完成并停止在 Stage E，等待研究端审阅与 S13 裁决）**
- **权威报告：** [reports/feasibility/s12_camel_pairwise_edge_and_assignment_20261127/README.md](../../reports/feasibility/s12_camel_pairwise_edge_and_assignment_20261127/README.md)
- **资源与检查：** `CUDA_VISIBLE_DEVICES=1`（`NVIDIA GeForce RTX 4090 D`），物理 GPU 0 禁用且未触碰；总耗时 **`8.871 GPUh`**（预算上限 `<= 9.0h`；B `0.313h`、C `7.936h` [20ep 四臂训练 `6.810h` + 8 次评测 `1.126h`；高于阶段子估计 `6.5h`]、D `0.623h`），新增数据盘存储 **`4.097 GiB`**（预算 `<= 15.0 GiB`）；`checks.json` **10/10 全通过**（`nonfinite_grad_steps=0`、`reload_diff=0.0`、TrackEval 导出差 `0.0`、Stage D MOT 逐字节一致、`16` 例配对证据、[`test_s12_camel.py`](../../tests/test_s12_camel.py) `3 passed`）。

#### Key Authoritative Findings (`motion_dev8`, `COMBINED_SEQ`, 7,565 frames)

1. **Stage B（零重训 `A'_infer` 复用 S09 `T_TWOSTAGE` @ `0.40` vs S11 `T2_TH040` = `57.572` HOTA / `40.845` AssA / `60.117` IDF1 / `832` IDSW）：**
   - `B1_A_DUAL_SOFTMAX_TH040`：`55.919` HOTA / `38.718` AssA / `58.154` IDF1 / `931` IDSW / `4,713` FN（`10` dustbin 拒识，`-1.653` HOTA）；
   - `B2_A_MARGIN_2CYCLE_DEFER_TH040`：`54.356` HOTA / `36.173` AssA / `52.843` IDF1 / `1,218` IDSW / `5,239` FN（`220` 次 `2-cycle` 互换、`1,244` 次暂缓，`-3.215` HOTA）。纯推理分配改法未改善、反而损伤基线。
2. **Stage C（同 S09 C1 TE 初始化、20ep `motion_train32` 受控四联组，`seed=13`、`last.ckpt` @ `0.40` 主基点 / `0.50` 参照）：**
   - `M0_NODE_CAP_CTRL`（`266,240` 新增参数）：`@0.40` `54.179` HOTA / `36.244` AssA / `55.354` IDF1 / `879` IDSW / `4,733` FN（`@0.50` `53.577`）。
   - **`M1_C_KIN_EDGE`（`146,305` 新增参数，Stage C 获胜组）**：`@0.40` **`57.033`** HOTA / **`40.275`** AssA / **`60.417`** IDF1 / `957` IDSW / `4,555` FN（`@0.50` `57.033` HOTA / `40.276` AssA / `956` IDSW）。相对同初始化容量对照组 `M0` 净增 **`+2.854` HOTA / `+4.031` AssA / `+5.063` IDF1**，显著优于 `T_TWOSTAGE_TH050`（`54.443`, `+2.590`）；但在 `motion_dev8` 上总体仍落后无新增边头的 `T2_TH040`（`57.572`）`-0.539` HOTA（`+125` IDSW，逐视频胜平负 `3/0/5`）。
   - `M2_C_KIN_DOA_EDGE`（`151,105` 新增参数）：`@0.40` `56.670` HOTA / `39.762` AssA / `59.318` IDF1 / `903` IDSW / `4,529` FN（`@0.50` 相同）；DOA 略降 IDSW（`-54`）与 FN（`-26`），总体 `-0.363` HOTA vs `M1`。
   - `M3_C_PRIME_PLUS_A_LOSS`（`151,105` 新增参数）：`@0.40` `52.025` HOTA / `33.586` AssA / `54.434` IDF1 / `954` IDSW / `4,744` FN（`@0.50` `52.545`），较 `M2` 退化 `-4.645` HOTA（`train/*` 全有限，仅个别 val epoch `val/unmatched_rej_loss=nan`）。
3. **Stage D（`M1_C_KIN_EDGE` 协同与 S11 同口径 Onset 解剖回放）：**
   - `D_M1_PLUS_B1_TH040`：`57.009` HOTA (`-0.024` vs `M1`)；`D_M1_PLUS_B2_TH040`：`52.627` HOTA (`-4.406` vs `M1`，`257` 次 `2-cycle` 互换严重损伤精度)。
   - Onset 解剖（`@0.50` 与 `@0.40` 均与在线 MOT 逐字节一致）：`onset_cross` 相比 S11 `149` 例降低 **`-36.2%` 至 `95` 例**（`gap==1`: `111->82`、`IoU>=0.30`: `134->83`、真目标缺检误抓: `94->57`、`2-cycle`: `34->20`），但同时 `post_switch_cross` 从 `31,791` 增至 `40,568/40,570`（`clean_match` `42,847->35,844`），残余切换形成更长持续污染段，未收敛至 `D2_SKIP_ONLY`（`63.781` HOTA）。

#### Decision, Limitations & Exact Next Action

- **Decision & Limitations**: `C'` 成对因果运动偏置相对同容量节点对照 `M0` 成效明确（`+2.854` HOTA），并真实压降 `36.2%` onset 切换；但整体闭环暂未能超越未加边头基线 `T2_TH040`（`57.033` vs `57.572`），且 `A'_infer`（`B1/B2`）与当前 `A'_train`（`M3`）均呈负面或无协同增益。仅单 seed (`13`)、复用 `motion_dev8`；不扩 multi-seed 37/73 或官方 `val`/`test`。
- **Exact Next Action**: 交由研究端审阅 [S12 报告包](../../reports/feasibility/s12_camel_pairwise_edge_and_assignment_20261127/README.md)（`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`learning_curves.csv`、`diagnostics.json`、`cases.jsonl`）并决定 S13 研究方向。工作树保持未提交、未推送。

---

### 3. Earlier Completed Task: S11 CAMELTrack 低阈值标定、149 例 Onset 解剖与冲突感知拒写无重训验证 (`COMPLETED`)

- **任务书与协议：** [S11 具体执行与回传要求](S11_CAMEL_ONSET_AND_CONFLICT_GATE_TASK.md)；[版本化协议](../../manifests/protocols/s11_camel_onset_and_conflict_gate_20261127.yaml)。
- **执行状态：** **COMPLETED（Stages A–E 在物理 GPU 1 上完成，已由研究端审阅并推进至 S12）**
- **权威报告：** [reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/README.md](../../reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/README.md)
- **资源与检查：** 0 次训练、`CUDA_VISIBLE_DEVICES=1`（`NVIDIA GeForce RTX 4090 D`），物理 GPU 0 禁用且未触碰；总耗时 **`1.008 GPUh`**（预算 `<= 2.0h`），新增存储 **`0.086 GiB`**（预算 `<= 5.0 GiB`）；`checks.json` **10/10 通过**，TrackEval 导出误差 `0.0`，Stage C MOT 与 S09 基准逐字节一致；保留 1 项预运行失败 record `c_onset_anatomy_v1`。

#### Key Authoritative Findings (`motion_dev8`, `COMBINED_SEQ`, 7,565 frames)

1. **Stage B 低阈值补充标定（`T_TWOSTAGE` @ `0.10 / 0.30 / 0.40` vs S09 `0.50`）：**
   - **`T2_TH040`** (`0.40`) 取得 **`57.572` HOTA / `40.845` AssA / `60.117` IDF1 / `91.184` MOTA / `832` IDSW / `4,642` FN** — 相对 `0.50`（`54.443 / 36.704 / 786 / 5,615`）净回收 `973` 个 FN，带来 **`+3.129` HOTA / `+4.141` AssA / `+6.488` IDF1**；继续降至 `0.30` / `0.10` 则略回落至 `56.595 / 56.594` HOTA。
2. **Stage C `149` 例真实闭环 Onset 解剖与早期锚点信号：**
   - **病因构成**：`74.5%`（`111/149`）为连续帧 `gap==1` 切换，`89.9%`（`134/149`）伴 `IoU >= 0.30` 空间重叠（中位 `0.556`），`74.5%`（`111/149`）`assignment_margin < 0.10`（中位 `0.0456`），`22.8%`（`34/149`）为 `2-cycle` 互换；`55` 例真目标框在场中 `34` 例强反转、`16` 例平局、`5` 例匈牙利竞争落败。
   - **可分性**：`-assignment_margin` 在 onset 上离线 AUROC 达 **`0.9432`**（5% FPR 召回 `73.8%`）；早期无冲突锚点 `anchor_reid_dist` 打破后切换自洽陷阱，在 `31,791` 例 `post_switch` 上 AUROC 达 **`0.7062`**（全量跨 ID `0.7058` vs `recent_reid_dist` `0.5251`）。
3. **Stage D 冲突感知拒写与早锚保留（`G1`–`G4` @ `0.50`）：**
   - `G1_CONFLICT_IOU030_TAU065`（`48.686` HOTA / `8,055` FN / `4,733` 跳写）相对无条件 `C0_TAU065`（`43.509` HOTA / `9,094` FN）挽回 `+5.177` HOTA，但 **`G1`–`G4`（`43.380–48.686` HOTA）全数低于 `T_TWOSTAGE_TH050`（`54.443`）与 `T2_TH040`（`57.572`）**；`G4` 早锚槽固定（`43.380`）进一步低于 `G3`（`44.442`）。拥挤区约 `42%` 成熟正匹配触发 `IoU>=0.30` 导致 `>98%` 误跳过并在遮挡时饿死模板更新。

#### Decision, Limitations & Exact Next Action

- **Decision (Case 2 Confirmed)**: 仅在写库端拒写无法弥补关联端强反转与竞争，**S12 直接立项训练端与分配端联合改进：`C'`（GAFFE 成对运动/方向遮挡边偏置）+ `A'`（双向边际/`2-cycle`/延迟解歧）**，同时纳入校准低阈基点 `0.40`（`57.572`）及 Stage C 发现的 `anchor_reid_dist`（`0.7062` 后切换可分信号）。本轮仅单 seed `13` 零重训推理、复用 `motion_dev8`，不宣称架构创新或未知集泛化。
- **Exact Next Action**: 交由研究端审阅 [S11 报告包](../../reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/README.md)（`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`diagnostics.json`、`cases.jsonl`）并冻结 S12（`C' + A'`）协议。工作树保持未提交、未推送。

---

### 4. Earlier Completed Task: S10 CAMELTrack 纯拒写基准分解与抗闭环污染实验 (`COMPLETED`)

- **任务书与协议：** [S10 具体执行与回传要求](S10_CAMEL_ANTICONTAMINATION_TASK.md)；[版本化协议](../../manifests/protocols/s10_camel_anticontamination_20261127.yaml)。
- **执行状态：** **COMPLETED（Stages A–E 在物理 GPU 1 上完成并停止在 Stage E，等待研究端审阅）**
- **权威报告：** [reports/feasibility/s10_camel_anticontamination_20261127/README.md](../../reports/feasibility/s10_camel_anticontamination_20261127/README.md)
- **资源与检查：** `CUDA_VISIBLE_DEVICES=1`（`NVIDIA GeForce RTX 4090 D`），物理 GPU 0 禁用且未触碰；总耗时 **`4.072 GPUh`**（预算 `<= 12.0h`），新增存储 **`4.27 GiB`**（预算 `<= 25.0 GiB`）；`checks.json` **14/14 通过**，TrackEval 导出与来源 CSV 误差 **`0.0`**；保留 3 项可追溯失败 attempt（`b_d2_skip_only_v1`、`c1_matched_iid_seed13_e20_v1`、`d_c3_soft_write_filter_w050_v1`）。

#### Key Authoritative Findings (`motion_dev8`, `COMBINED_SEQ`, 7,565 frames)

1. **Stage B `D2_SKIP_ONLY`（`gt_injected_on_miss = 0`，严格隔离探针）vs `C0` 零重训标量门控：**
   - **`D2_SKIP_ONLY`**（跳过 `2,170` 跨 ID + `1,136` FP 写入、0 漏配 GT 注入）：`HOTA = 63.781`、`DetA = 81.568`、`AssA = 49.940`、`IDF1 = 63.186`、`MOTA = 88.958`、`IDSW = 936`。相对 S09 `T_TWOSTAGE_TH050`（`54.443 / 36.704`）净增 **`+9.338` HOTA（`+13.236` AssA）**；并与 S09 `D2 v3`（`81.907 / 80.063`）清晰剥离出 `+18.126` HOTA 属于 `else:` 分支对漏配/错配帧的 GT 重连贡献。
   - **`C0_SIMPLE_WRITE_GATE`（零重训）**：`tau=0.60` `HOTA = 48.838`（`AssA = 29.847`、`IDSW = 1,225`）；`tau=0.65` `HOTA = 43.509`（`AssA = 23.925`、`IDSW = 1,666`）。硬截断低分刷新会损伤快速运动正匹配的模板适应。
2. **Stage C 受控 20-epoch 训练（`train32`，C1 TE 初始化，seed 13，`@ 0.50` 在线闭环）：**
   - `C1_MATCHED_IID_SWAP`（标定 `p_iid = 0.076880`，相对偏差 `0.26%`）：`HOTA = 51.780`、`AssA = 33.256`、`IDF1 = 49.964`、`IDSW = 888`；
   - `C2_CONTIGUOUS_TAKEOVER`：`HOTA = 48.210`、`AssA = 28.936`、`IDF1 = 45.176`、`IDSW = 1,228`；
   - `C3_CONSISTENCY_GATED_TE`（ConsistencyGateHead 参数增量 `0.83%`）：`HOTA = 49.781`、`AssA = 30.765`、`IDF1 = 46.604`、`IDSW = 1,110`；虽相比 `C2` 回升 `+1.570` HOTA / `+1.829` AssA，但含合成污染三组均低于 S09 无污染 `T_TWOSTAGE_TH050`（`54.443`）。
3. **Stage D 软拒写滤网与真实闭环污染 AUROC：**
   - `C3_WITH_SOFT_WRITE_FILTER`（`w_last < 0.50`）：`HOTA = 49.313`、`AssA = 30.201`、`IDSW = 1,106`。
   - `T_TWOSTAGE_TH050` 真实闭环写入（`76,658` 次）：`C3` 全局跨 ID `AUROC = 0.5002`、`F1 = 0.0259`（成熟轨 `hits>=3` `0.5032`），尽管合成验证集 `val/cons_acc = 0.9896`。拆解显示 `31,791/31,940` 跨 ID 写入为切换后已自洽的漂移尾段（`AUROC = 0.4997`）；即便仅在 **`149` 例首次切换 onset** 上，`C3` 仅得 `AUROC = 0.6220`，亦大幅落后于 `1 - sim`（`AUROC = 0.8512`）。

#### Decision, Limitations & Exact Next Action

- **Decision & Limitations**: **对当前合成替换假设（`C2` 连续接管训练 + `C3` 当前局部因果一致性头）为明确的负结果，不扩展 multi-seed 37/73，不碰官方 `val/test`。** 纯停写污染确有 `+9.338` HOTA（`+13.236` AssA）空间，但合成同帧替框污染训出的识别器存在显著 sim-to-real 失配，且短窗局部一致性难以检测漂移数帧后已内部自洽的错误轨迹。本轮仅单 seed (`13`)、复用 `motion_dev8`。
- **Exact Next Action**: 交由研究端审阅 [S10 报告包](../../reports/feasibility/s10_camel_anticontamination_20261127/README.md)（`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`learning_curves.csv`、`diagnostics.json`、`cases.jsonl`），基于 `D2_SKIP_ONLY`（`+9.34 HOTA`）、`149` 例 onset `1-sim AUROC=0.8512` 与 `C2/C3` 失败原因重新决定下一轮方向。工作树保留未提交、未推送。

---

### 5. Earlier Completed Task: S09 CAMELTrack Threshold Calibration, Two-Stage Baseline & Failure Attribution (`COMPLETED`)

- **Protocol**: `s09_camel_calibration_and_attribution_20261126` (`v1`, [protocol manifest](../../manifests/protocols/s09_camel_calibration_and_attribution_20261126.yaml))
- **Execution Status**: **COMPLETED (Stages A–E finished on physical GPU 1; stopped at Stage E pending research review)**
- **Authoritative Report**: [reports/diagnostics/s09_camel_calibration_and_attribution_20261126/README.md](../../reports/diagnostics/s09_camel_calibration_and_attribution_20261126/README.md)
- **Compute & Storage**: `CUDA_VISIBLE_DEVICES=1` (`NVIDIA GeForce RTX 4090 D`), physical GPU 0 unused; total `8.486 GPUh` (B `0.495h`, C `7.477h`, D `0.514h`, limit `<= 16h`); extra off-repo storage `6.30 GiB` (limit `<= 40 GiB`, `1.3 TiB` free). All `checks.json` assertions pass (`13/13`, `0.0` TrackEval export max diff).

#### Key Authoritative Findings (`motion_dev8`, `COMBINED_SEQ`, 7,565 frames)

1. **Online Closed-Loop Calibration & Two-Stage Baseline (`online_closed_loop`, GT-free)**:
   - Calibrating S08 `T_SCRATCH` (`@ 0.1`: HOTA `53.981`, AssA `36.096`, IDSW `1451`) to `0.50` improves HOTA modestly to `55.215` / AssA `37.900` / IDSW `1333` (`@ 0.519729`: `54.444` / `36.875` / `1412`), whereas `P_OFFICIAL @ 0.50` scores `63.874` / `49.399` / `606` (vs `66.993` / `54.516` / `638` `@ 0.1`). Threshold miscalibration is not the bottleneck.
   - `train32`-only Two-Stage (`C1` 3 single-cue TE pretrains + `C2` 20-epoch joint GAFFE, `val/sim_auroc = 0.99225`, `val/loss = 0.2391`) cuts `T_TWOSTAGE_TH050` (`0.50`) official IDSW nearly in half (**`786`** vs `1333`/`1451`), while global AssA stays **`36.704`** (`HOTA = 54.443`, `IDF1 = 53.629`, `MOTA = 90.373`). `@ 0.5460` (`T_TWOSTAGE_TH_COMP`): `51.712` HOTA / `33.319` AssA / `889` IDSW.
2. **D1 Similarity Margin Attribution (`786/786` & `1412/1412` 100% official IDSW coverage)**:
   - `T_TWOSTAGE_TH050`: **52.29%** (`411`) misassociation reversals (`margin < -0.05`), **25.95%** (`204`) high-score ties (`|margin| < 0.05`), **17.43%** (`137`) unmatched/new track, **4.33%** (`34`) Hungarian contention losses; `60.05%` after `gap > 1`, `76.08%` with competing GT `IoU >= 0.3`, median margin `-0.0755`.
3. **D2 Privileged Clean-History Probe (Strictly Isolated `privileged_clean_history_probe`, `v3`)**:
   - Preventing `1,108` cross-ID and `1,319` FP observations from contaminating tracklet galleries under strict 1-to-1 GT routing raises `T_TWOSTAGE_TH050` by **+43.359 AssA** (`36.704 -> 80.063`), **+38.524 IDF1** (`53.629 -> 92.153`), and **+27.465 HOTA** (`54.443 -> 81.907`), surpassing `P_OFFICIAL @ 0.1` (`54.516` AssA); `dancetrack0037` recovers AssA `21.796 -> 84.008` (`+62.212`), `dancetrack0044` recovers AssA `24.757 -> 78.349` (`+53.592`).
   - *(Preserved non-authoritative earlier attempts on disk: `d2_..._v1` multi-clone/shared-`age` artifact [`IDSW=2281`]; `d2_..._v2` `Tensor.age` `TypeError`.)*

#### Decision, Limitations & Exact Next Action

- **Recommended S10 Direction**: Route primarily to **`B'` (anti-contamination / self-healing gallery update)**. **Explicit limitation**: `D2 v3` is a non-deployable GT-routed counterfactual on reused `motion_dev8` (`seed 13` only), and **`1,108` momentary single-frame cross-ID predictions (`830` CLEAR IDSWs)** still fire even from clean galleries (though clean galleries immediately self-heal on subsequent frames rather than cascading).
- **Exact Next Action**: Research side reconciles [S09 report bundle](../../reports/diagnostics/s09_camel_calibration_and_attribution_20261126/README.md) (`aggregate_metrics.csv`, `per_sequence_metrics.csv`, `d1_idsw_margins_summary.json`, `cases.jsonl`, `diagnostics.json`) and freezes an explicit **S10** task & versioned protocol (`B'` primary). Working tree remains uncommitted and unpushed per handoff policy.

---

### 6. Completed / Stopped Historical Tasks

- **S08 (COMPLETED, superseded by S09 for threshold/two-stage analysis)**: [S08 Task](S08_CAMEL_BASELINE_TASK.md) | [S08 Report](../../reports/baselines/s08_camel_baseline_20261125/README.md) (`CONTINUE`, `T_SCRATCH @ 0.1` vs `P_OFFICIAL @ 0.1`).
- **2026-11-26 Research Review & Literature Audit**: [docs/research_status_review_20261126.md](../research_status_review_20261126.md).
- **Stopped Branches**: `P1`, `R1`, `R2`, `E3`, `E5`, `S03`, `S04`, `S06` (`STOP_S06_NO_SEEDS_37_73`; CPU postmortem in [S07 report](../../reports/diagnostics/s07_s06_checkpoint_postmortem_20261124/README.md)).

</details>
