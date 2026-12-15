# S41 · 后半段的框能否改变前半段的评测配对？

**2026-12-15 · v1 · DESIGN_ONLY_NOT_RUN**　[科学协议](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml) · [文献和推导](../research/s41_icml_evaluation_novelty_20261215.md) · [任务规范](../experiment_task_contract.md) · [报告规范](../experiment_reporting.md)

## 身份与决策

当前可下发 **S41-A，已有材料补交**。收到本任务的执行指令默认只做 A。即使 A 全过也须导出停机。**S41-B 为另行下发的科学诊断**，仅在研究端确认 A_PASS 并明确下发 B 后执行。两个阶段独立报告。原 [S40](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/README.md) 的 M3 五项均未过，继续停止，不接受改参数或追加种子。此处不跑新的跟踪方法。

对应论文第 4 章评测边界和 ICML 评测研究。唯一主问题是在同一组预测 ID 上，只把后半段的 A0 框换成 S40 最强简单校正 MIX 的框，能否让 TrackEval 在字节相同的前半段将同一 GT 配给不同预测 ID，并实质改变该段的关联评估。只判断评分过程，不声称修复身份、提高跟踪性能或改变真实排行榜。该诊断不参与闭环晋级，任何结果都禁止直接扩到多种子、全验证集或盲测。

## A　现有材料清单与执行矩阵

只读 `/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215/`，与 [S40 清单](../../reports/diagnostics/s40_m3_output_controls_v1_20261215/artifacts.json) 和 [S40 导出逻辑](../../scripts/s40_score.py#L333) 对照。严禁运行 S40 入口、读取 GT、重新评测、推理或训练。

| 步骤 | 来源与操作 | 回传和硬门 |
|---|---|---|
| A0，10 分钟 | 核对上一提交 a5f44bc 中 S40 报告和当前协议所列哈希。锁定 score_summary、fit_summary、lock_summary、reconciliation_id_maps 四个 JSON，以及 predictions 下 7×8 个 txt | 回传四份文件的字节数和 SHA-256，环境、版本、源码和实际路径锁，56 个预测与 fit_summary.locked_prediction_sha256 比较。只返回小型摘要 |
| A1，10 分钟 | 使用下方提取器读取已有字段，复核七组九项指标的 7 行汇总和 56 行逐段。每段另核帧范围、行数、唯一帧-ID 键与分数顺序一致，逐臂 78,549 行 | 导出 evidence/s40_existing.json，含七组 × 八段和总体的 idsw、after_gap、consecutive、high_overlap_iou030。另存逐段键哈希、行数、可用性和源定位。A0/M3/MIX 的 IDSW 为 630/814/925，A0/M3 的 after_gap 按 S38 参考为 504/505，不一致先停止并说明 |
| A2，10 分钟 | 汇总，读回比对，更新索引 | 仅有证据且检查全部通过可标 A_PASS_STOP_FOR_REVIEW。若字段缺失或哈希冲突，保留查到的材料并列明缺口，INCONCLUSIVE。不得重建丢失文件 |

在服务器仓库根目录创建独立报告目录，按模板建包并预建 evidence 目录后执行。下列入口已通过本地模拟输入测试，未在服务器实跑。四个服务器 JSON 需对应 S40 的原始哈希。提取器负责哈希、字段和 CSV 一致性，A0 的运行锁、A1 逐行键复核及 A2 报告由服务器补齐。

```bash
CUDA_VISIBLE_DEVICES="" /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/s41_extract_s40.py --out reports/engineering/s41a_s40_existing_evidence_20261215/evidence/s40_existing.json
```

**材料解释**。consecutive = idsw − after_gap。high_overlap_iou030 是发生切换当帧，同一 GT 与其他 GT 最大 IoU ≥ 0.30 的事件数，可能与 after_gap 重叠，不相加。若原有事件表已经落盘，附路径、字段、哈希和匿名化首例。若只有分组计数，标明没有交叉表，不根据汇总猜各人的原因。预测大文件不进 Git。锁文件缺失时提取器会报错，可从仍有可信哈希的 score_summary 单独摘录现有字段并标 PARTIAL，不得标通过。

**A 在此无条件停止。下文不能由 A 自动触发。**

## B　科学设计与执行矩阵（另行授权）

CPU 只读复用 S40 预测。DanceTrack train 的 motion_dev8 精确序列与帧数见[协议](../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)与[切分](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml)。保留 1 到 T 全部帧，含空帧。开发集已多次查看，YOLOX-X 微调覆盖 train40，SAM 预训练重叠未知，MIX 与 M3 用 train32 拟合。只复用已有结果。无初始化、可训练参数、优化器、模型选择和随机重复。固定预测，不重跑独立轨迹。S40 的 IDSW 差异来自 CLEAR，不能替代本轮 HOTA 匹配证据。

**每段唯一切点** k = floor(T/2)。前段为 1..k。组内同帧原始 ID、行序、分数和除坐标外各字段必须完全一致。以每行的原始文件为准，后半段只替换 MOT 第 3–6 列，禁止重新舍入、读 GT 决定干预。先锁 32 份预测的哈希再允许 GT 离线评测。空帧不删除。A0、MIX 的 seed 为 NA，复用 M3 的组合标历史 seed 73。

| 配对 | 全片参照 | 干预输出 | 用途 |
|---|---|---|---|
| 主比较 | R0 = 全片 A0 | X0 = 前 A0 后 MIX | 比较同一个跟踪器的同一个前段 |
| 次比较 | R3 = 全片 M3 | X3 = 前 M3 后 MIX | 较小的实际几何改动，不能挽救主比较 |

| 步骤 | 服务器负责实现的操作 | 通过后动作 |
|---|---|---|
| B0，20 分钟 | 核 A 交付、环境与源锁，复核 24 份源预测。生成 4×8 预测，锁定后按 S40 版 TrackEval 预处理，检查原始 ID 映射、GT、逐帧行全集、顺序、分数和前段相似度逐元素一致 | 不一致直接导出，不取交集。通过进 B1 |
| B1，30 分钟 | 独立 CPU 入口，跑下述代数例和负对照，实现与官方逻辑分离的匹配记录器。检查空帧、完全平分、行列不等、重复原始 ID 报错和无可行替代边 | 正例翻转、负例不变，才进 B2 |
| B2，60 分钟 | 固定 S40 的 MotChallenge2DBox 和 TrackEval 版本，每条件全长仅一次官方计分。先核 R0/R3 的 2 组汇总、16 个逐段与 S40 的五项百分点差 ≤ 1e−5、四项计数相同。所有组 19 阈值 TP/FP/FN 与记录器一致，AssA/DetA/HOTA 同容差 | 验收通过进 B3，失败只导出，不手改匹配 |
| B3，100 分钟 | 对两对共 16 个配对视频做前段对应关系比较。计算主指标、四种负对照、证书、分层和案例。逐段和各阈值全导出 | 无论结果进 B4 |
| B4，30 分钟 | 按模板回传完整、失败及跳过记录。研究端复核主门 | 一律停止，不自动进入下一轮 |

当前仅提供 A 提取器。B 由服务器新建独立入口，参考 [S40 评测](../../scripts/s40_score.py#L279) 以及 [TrackEval HOTA](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b/trackeval/metrics/hota.py)。勿直接运行会清空旧目录的 S40 脚本。预先记录实际命令、完整依赖、评测器 commit、源码/脏补丁及配置。不得修改官方计分器，旁路记录需逐阈值对齐。

### B 的算法和门槛

1. 按原生数组 0.05 到 0.95 共 19 个阈值。每帧先基于全片对齐矩阵 G 乘局部相似度 S 进行矩形匈牙利分配，再按原生 epsilon 过滤。使用原始 GT ID 和预测 ID。前段每个 GT 目标帧恰属同 ID、异 ID、仅参照匹配、仅干预匹配、均未匹配之一。按段核总数。对每个异 ID 在两侧分别禁止选中边后重解同一完整矩形指派，保持基数，最优总权与最佳排除解差值均 > 1e−10 才记严格换配。不可行记 +∞ 并用显式标记导出。平分和数值不确定者保留在分母，另计。
2. 主指标为 R0/X0、α=0.50 前段，1000 × 严格换配数 / 双方均匹配数。先合计分子分母。逐段同报，零分母标 NA，不能记为阳性。再固定完整视频求出的前段匹配，**仅以前段**两侧各自的配对次数 m、GT 出现次数 g、预测出现次数 p 计算 100 × Σ[m²/(g+p−m)] / Σm，求和只计 m>0，跨视频 ID 隔离，按 TP 合并。取 X0 减 R0。此为诊断 AssA，不是官方 COMBINED_SEQ。总体分母为零判不确定。
3. 必须同时满足每千次共同匹配至少 **1 次**严格换配、至少 **4/8** 段有严格换配、前段诊断 AssA 绝对差至少 **0.10 点**。这是预设的投入标准，不能称为显著性。逐段留一复算三项，另报 R3/X3、各阈值、进出及有多少变化接近平分。样本单位为视频，8 段仅做描述，不把目标帧、阈值或两对比较当重复。任一科学门失败停止，不调切点或改阈值。全过仅允许研究端评估是否值得另立第 2 轮独立确认。若仅一段主导、证书近乎空泛或无决策影响，仍可终止。
4. 四个负对照的前段原始匹配都必须不变。分别做输入原样复制、只用前段计算 G、对干预组沿用参照的 G，以及逐帧 CLEAR 前段回放。只用前段的两边互比，不要求与全片参照相同。正对照用[两帧例](../../tests/test_s41_evidence.py)验证严格翻转。证书按[研究报告](../research/s41_icml_evaluation_novelty_20261215.md#bound)逐个检验 α=0.50 的前段参照已接受边，回传可证稳定比例、耗时和反例数。任何已证稳定边被换掉均判实现或假设出错，结果不确定。无证书不等于不稳定。

证书采用 W(M) − W(N) > 1e−10 的充分条件。每对每段及汇总同时列前段参照已接受边总数、局部 S ≥ 0.50（沿用原生 epsilon）的候选数为 1 或 ≥2 的边数、各层已认证数、未认证数、换配数和违反数。按实际原始 ID 比较，已认证边失配或转配均算违反。局部候选数不构成认证。证书仅用于前段，后段用共现情况构造界，不能用后段实际 IoU 缩紧区间。

## 回传和停止点

- A 包为 `reports/engineering/s41a_s40_existing_evidence_20261215/`，B 包为 `reports/diagnostics/s41_hota_prefix_audit_v1_20261215/`。按[模板](../templates/report_bundle/README.md)各自独立建包。A 索引 S40 既有 CSV，不制造新成绩。B 回传全精度官方 aggregate_metrics.csv 4 行、per_sequence_metrics.csv 32 行，九项、分母、源定位齐备。不可把诊断写进官方列。
- B 另交 `threshold_parity.csv`（4×9×19，含汇总）、`prefix_pairs.csv`（2×9×19）、`controls.json`、`certificates.csv`（2×9）、`leave_one_out.csv`（2×8）、`cases.jsonl`。每对每类按序列、帧、GT ID 升序取首例，类为严格换配、非严格异 ID、进入、退出、未变同 ID。零类明记。附前后 GT/预测框、ID、IoU、G、指派目标、排除差、阈值、源定位。大矩阵和原始轨迹只在数据盘，示例不含影像。Git 应能回答换配多少、能否排除平分和实现差异、是否改变关联诊断。
- 两包均保存 ISO 时间、基线及脏源锁、执行快照、哈希、实际覆盖、命令、版本、成本、遗漏项、失败与重试谱系。使用不可变 attempt ID，禁止覆盖。无训练曲线写 omissions。提交前逐格复核源表、哈希、口径和所有序列，声明独立复现范围。
- 服务器代码目录 `/home/imc/yzy/MOT`，大文件限 `/media/imc/data/mot-data`。CPU 总线程 ≤8，CUDA_VISIBLE_DEVICES 为空，不初始化 CUDA，不探测任何卡，映射不适用。A 限 30 分钟、实现 1 人时、2 GiB RAM、0.25 GiB 新盘。B 限 240 分钟、实现 8 人时、16 GiB RAM、3 GiB 新盘。各阶段计入修复，记录各进程峰值。全流程仅一次非科学路径、导出或 API 兼容修复，保留原尝试。失败、预算超限、OOM、非有限计算或输入不一致停止并导出，禁止重复计分。
- 分别更新 LATEST、reports/README、progress_log。无明确授权不提交推送。回信含任务版本、完成组、缺口、权威路径和停止点。不得把历史 S40 停止改写为新跟踪路线获准。
