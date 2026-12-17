# S49 旧预测的时间尺度核验 · 服务器任务书 v1

**2026-12-17 · 研究设计已冻结，待用户交由服务器执行。尚未锁定运行环境或运行。** [协议](../../manifests/protocols/s49_temporal_audit_v1_20261217.yaml) · [研究依据](../research/s49_temporal_decision_20261217.md) · [权威回传](../../reports/feasibility/s49_ownership_v1_20261217/README.md) · [任务契约](../experiment_task_contract.md)。沿用[模板](../templates/server_experiment_task.md)。S49 主实验维持 STOP。本次仅授权独立的 CPU 补充核验，用户交付服务器后从 A 开始。

## 论文问题与决定

系统消融章节要判断 SELF 对 S4 和 MATCH 的全视频身份匹配增益，有多少来自跨窗口保持同一身份对应的损失减少。历史五组输出各自闭环，唯一新操作是离线改变身份匹配的时间范围。同一轨迹上配对变更评测范围，跨臂只比较整套策略，不识别单次写入的因果效应。

这轮只读现存文件，最多一轮。满足全部门仅返回研究端审阅，任何一项不满足则归档，缺失则不确定并停止。无多种子或全量晋级权。若将来另立方法，最低投入线为同口径对 S4、S0_MIX、S0_DET、REF_MK3 每个均满足 [S49 六门](../../manifests/protocols/s49_ownership_v1_20261217.yaml#L52)，并对 SELF、MATCH 每个均达到 HOTA +0.20、AssA +0.30、IDF1 不降、IDSW 不增，对按 SELF 同状态配额只看 ON 分差的清除对照及仅依赖 ON 的清除对照也须各满足后四门。判据只用于资源取舍。另案才可考虑 13/37/73 和正式 val。

## 数据和责任

- 输入为协议列出的 8 段全长 7,565 帧、5 组 MIX 共 40 个旧预测文件。S4 为 S47 v2 历史输出，其余为 S49，73 为新臂原种子、历史标签。无新随机数、训练、初始化或选模。YOLOX 微调包含这八段，MIX 拟合用 train32，SAM 重叠未知。已有分数和局部案例已看，时间分解未看。只作探索性诊断。
- 根目录为服务器 /home/imc/yzy/MOT。数据根为 /media/imc/data/mot-data。S4 从其下 runs/s47_online_lifecycle_v2_20261217/stage_b/predictions 取，匹配 historical_input_locks.reference_prediction_hashes。其余从 runs/s49_ownership_v1_20261217/stage_b/predictions 取，匹配 prediction_lock.inventory。先锁齐 40 份原预测，后按 a_summary.gt.gt_sha256 查验 datasets/dancetrack/train 下八份 gt/gt.txt。GT 只用作离线诊断。禁止回填、改写父产物或读取其他划分。
- 研究端提供[纯计算参考](../../scripts/s49_temporal.py)与[合成测试](../../tests/test_s49_temporal.py)。脚本主入口仅导出汇总界。服务器负责实现旧预测读取、SciPy 求解、交叉核验和报告，命令尚未实现。[预处理参考](../../scripts/export_s16_c.py#L40)与[CLEAR 参考](../../scripts/s48_stage_b.py#L132)仅供核对。固定 historical_input_locks 中 score_env 和 TrackEval 父提交，确认 TrackEval 无修改。在 A 内先留存实际命令、配置、源码和脏改动、输入锁、协议和任务快照及时间。冲突即停。
- 全程 CPU，CUDA_VISIBLE_DEVICES 为空，不探测 GPU。最多 4 线程、2 GiB 新增磁盘、90 人分钟，含工程、等待、修复共 90 分钟墙钟。只用数据根下 runs/s49_temporal_audit_v1_20261217/attempts/r0，至多一次路径、接口或导出修复记为 r1，保留失败及复用链。不得换算法、列、阈值、输入或追加时间。

## 矩阵与验收

服务器收到本轮任务后按 A → B → R 自动推进，A 验收通过才进入 B。阶段上限 25、45、20 分钟，不能借时。超时、缺失、非有限值或冲突直接转 R 保存已有证据。

| 阶段 | 操作与输出 | 继续条件 |
|---|---|---|
| A | 锁环境、文件和 40 行覆盖，核对 8 段 seqinfo.ini 帧数。跑参考单测，用服务器求解器与测试穷举比对全部合成夹具。 | 锁与测试全通过，方可 B |
| B | 每视频每臂只在全段做一次原 pedestrian 预处理，保留每帧。算分窗计数，复验全段 IDTP、FP、FN、IDSW，回传分解、切换与审计。禁止更新官方分数。 | 40/40 和全部算术检查通过才判门。结束转 R |
| R | 在 `reports/diagnostics/s49_temporal_audit_v1_20261217/` 按[报告规范](../experiment_reporting.md)和[模板](../templates/report_bundle/)导出小表、病例、结果、资源、偏差和校验清单。 | 更新入口、索引及进度后停。无自动推送、重评、GPU 或 S50 |

每帧以预处理相似度 ≥0.50 的**所有**边计数。ID 保持全视频编号，块内每对权重为出现帧数，求最大权一对一部分匹配，空块为零。窗口宽 w 按协议全部相位平均，每个相位首尾截断、不删空帧，每帧恰计一次。整段只解一次。行列为块内活跃 ID，补零或等价矩形求解。逐段保存整数相位总和及分母 w。严格计算 B1 ≥ B8 ≥ B32 ≥ B128 ≥ Bfull；Bfull 与原始 IDF1 还原的 IDTP 完全一致。复算五组总体 IDF1 误差均 ≤1e−10 点，逐段 CLEAR 计数与原表一致。全局交换两个预测 ID 名称须对所有 B 无影响，各臂自比三项均为零。不重算 HOTA，不用新诊断覆盖旧结果。

主量 A = (B32 − Bfull)参照 − (B32 − Bfull)SELF，单位为行人帧。分别相对 S4 和 MATCH，**两组均须**合计 A 至少达到对应已知 IDTP 差额的一半（846、137），严格正向至少 4 段，逐一去掉任一视频后合计仍严格为正。采用整数分子比较。以一半定义“主要”，四段和留一用于限制集中度。这些是已知总体后的研究取舍，不能作显著性或独立确认。短窗损失增加时须并列披露，禁止据此称整体更稳定。其余窗口、其他臂、计数分层都不补主门。

## Git 回传与停止点

1. coverage.csv 40 行、locks.json、resolved_commands、环境版本和源快照。counts.csv 40 行，含 GT、预测数、各 B 分子分母、原 FP/FN/IDSW/IDTP、每项误差、阈值与来源。phases.csv 每视频每臂 169 个相位合计，另列全段。给出每帧 CLEAR 选中但 Identity 未纳入的边的总次数。保存原始输入及大账本哈希。
2. contrasts.csv 含 SELF 对 S4、MATCH 和其余三新臂分别对 S4 的 5 组 × 8 段，每行给全段差、容量、窗内、跨窗三项、IDSW 差及留一合计。gates.csv 给两参照各三门及总裁决。按视频配对，不把相位、身份或帧当独立样本。缺段不补零。仅报告逐段、总体、留一敏感性。
3. 按 S48 定义导出 CLEAR 切换后新 tid 连续同 GT 同 tid 的帧数，缺帧即截断，片尾截尾单列。S4 与[旧记录](../../reports/diagnostics/s48_identity_diagnostics_b_completion_20261217/evidence/clear_new_tid_holds.csv)逐键核对。按 1、2–8、9–32、≥33 帧回传次数及分母。保持时长不能当作错误时长。每组按各层最早的（视频、帧、GT、tid）取一例，缺层说明，列前后各 8 帧的匹配或缺失，不跨臂对齐 tid 数值。
4. README 回答三个问题。增益落在哪个时间尺度？相对 MATCH 能否保持？哪些视频的切换成本与全局收益并存？报告实测成本、具体未验证项和失败尝试，训练字段记不适用。无论结果如何，研究端单独裁决后续。
