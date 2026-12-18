# S52 v1 · 邻框内容的选择与身份关联 · 12 小时夜间任务

2026-12-18　**设计冻结，待用户下发，运行锁未生成，未开跑。** [版本协议](../../manifests/protocols/s52_neighbor_value_v1_20261218.yaml) · [模型](../../scripts/s52_neighbor.py) · [矩阵与判门](../../scripts/s52_design.py) · [任务规范](../experiment_task_contract.md) · [报告规范](../experiment_reporting.md)。

## 1　研究问题和决策

学位论文的轻量关联章节检验一个可否定的命题。保留邻框完整特征供注意力寻址，只从邻框位于主体框外的格子读取内容，能否在共享检测特征上改善身份关联。主臂固定 **V_OUT / HYBRID / AUTO**。两个同轮 BASE 均为系统对照。模型内的替代解释用只改键、键值同改和等量错位取格检验。

- 已见 [S50](../../reports/feasibility/s50_source_v1_20261218/README.md) 的关头结果、[S51](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/README.md) 的三种子增量及[跨策略复算](../research/s51_policy_transfer_20261218.csv)。S50 关闭。尚未见 S52 真实数据成绩。框外可能是背景或第三个人，检测框几何不能当作像素归属。
- [v0.1 草案](S52_NEIGHBOR_VALUE_DRAFT.md)仅留档。用户给出 12 小时窗口，本版增加预定半强度对照、独立论文复核及过门后自动确认，保持原主模型与开发门。研究端已经提供模型和判门实现，服务器负责接入训练、标定、推理、守护、评分和导出。文内命令只用于 CPU 验收。
- **两项研究分开判。** D 是新模型开发轮。P 是 S51 已通过三种子邻框门后的同期复核，只比较历史方法 K0 与 BASE，另测 HYBRID 并锁定阈值，消除跨运行和最终标定两种疑问。只有 D 双门通过才允许 F 在完整 val25 上确认四个新模型。D 不通过则关闭新设计，仍可完成 P。P 不为 D 补票。任何分支均不得自动进入第三轮、其他库、test35 或上传榜单。

## 2　领取、时间与安全

从 [LATEST](LATEST.md) 领取本任务并遵守 [AGENTS](../../AGENTS.md)。收到正式下发即登记 t0、时区、单调时间和绝对截止时间 t0+43,200 秒。首次落盘即使用唯一 ID 和新目录。将本次 HEAD、工作树、任务与协议原文和 SHA256、当时已知结果写入不可变快照。协议中的 base_commit 为设计来源，不回退。用户交付后通过验收即自动推进，不等待中间确认。不得在多个会话重复启动。

仓库根目录执行如下 CPU 检查。训练端继承 [S51 r4 运行环境](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/evidence/r4_execution_lock_ab.json)的只读路径。新进程禁止继承任意额外 PYTHONPATH。CPU 评测环境另用协议 score_python，PYTHONPATH 仅保留仓库 scripts。

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/scripts:/media/imc/data/mot-data/third_party/FDTA:/media/imc/data/mot-data/runs/s26_yolox_train40_realtime_and_motip_20261209/python_deps:/media/imc/data/mot-data/runs/s51_b2_paper_ablation_v1_2_20261218/environment/r4"
py=/home/imc/anaconda3/envs/mot-det/bin/python
"$py" -B scripts/s52_check_handoff.py
"$py" -B -m unittest discover -s tests -p 'test_s52*.py' -v
```

预期 PASS_REPO_ONLY、9 项测试零跳过。检查不等价于真实输入验收。A0 实测 torch 2.6.0+cu124、SciPy 1.13.0、OpenCV、NumPy、YOLOX、TrackEval 和环境来源，前两项须与 S51 r4 一致。仅可同版本只读路径重绑定，禁改历史目录和基础环境。未实现的入口由服务器先实现，再分别锁定阶段命令、解析后配置、源码、依赖、资产和安全补丁。不可调用旧轮调度器或写旧运行根。导出器也须在首次输出前锁定。

- 在服务器 tmux 或等价持久守护进程中启动，控制进程禁用 CUDA，保存日志、PID、状态和定期心跳。每次 CUDA 启动前仅定向核对允许卡的物理编号、PCI、UUID、占用和内核异常。仅用已核验的物理 1、2、3、4、6、7，按物理序调度，各进程仅暴露一个允许 UUID，记录环境、逻辑 cuda:0 与物理映射。严禁探测或使用物理 0、5，禁止无差别扫描。A1 与测速仅用物理 1。其他卡不足则排队，不触碰其他任务。
- 从 t0 累计 **720 分钟墙钟、54 GPUh、40 GiB 新增数据盘**，工程、空闲、失败、重试与报告均计时。建议 A0/A1 100 分钟，D 130 分钟，P 120 分钟，F 280 分钟，留 90 分钟余量与回传。阶段间可借时，最后 45 分钟只做 R。CPU 进程须有独立看门狗，按所有在途进程核算剩余 GPU 秒，硬顶前停止本轮工作。缺卡、缺关键证据或预估无法完成整组即标明原因，不能挑小组保成绩。
- A1 后按各臂实测第 5..12 步平均秒数×正式步数估算训练，另计标定、推理、CPU 评分和排队。参照 S50 C 阶段 1,518.745 GPU 秒覆盖 96,768 标定帧次和 60,520 正式帧次，按比例估算并计 1.3 倍余量，D 后用实际吞吐更新。预估按当前可用卡做分配，记录公式及拟合任务的最长队列。单个上界估算超限先用已完成正式阶段实际成本复核，不凭某一慢启动步终止。如果 P 可完成但 P+F 不足，先完成 P，F 标记资源不足。不得提前打开 val GT 估时。
- 兼容修复全轮共 3 次，r0..r3 独立。仅允许路径、同版 API、空输入、数据布局、序列化、调度或等义导出。每次保存失败现场、父 ID、复用文件核验与定向回归。禁止削减组、改种子、损失、batch、精度、门槛、改锁放行。OOM 只可原条件排除无关内存占用，不杀他人进程。新 Xid、链路异常、掉卡、非有限状态或 GT 越界立即停全部本轮任务，保存现场并转 R。无授权不 commit/push。

## 3　科学条件

### 3.1 数据职责与统一训练

使用 [S27 清单](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/input_splits.json)的准确视频和 1..N 帧。以 [S51 资产锁](../../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/evidence/asset_locks.json)核实 S26 YOLOX-X train40、投影及 65 份只读缓存的 summary、boxes、ROI、offsets。保持 0.10、NMS 0.70、原始顺序和 PAFPN FP16 256×7×7，FeatureReader min_conf=None。冻结检测器，禁止使用历史关联权重。不得把 S51 读取所有 train40 GT 的预检直接套到 D。

| 阶段 | 关联训练与标定 | 评分范围 | 种子与每组训练 |
|---|---|---|---|
| D | [motion_train32](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml)，只排除 0001、0023、0061、0080 最后 128 帧作标定。拟合范围 33,719 帧 | 同清单 dev8 整段 7,565 帧，0044 整段不进入关联训练或标定 | 73，16,681 查询/轮，33,366 步，100,086 次曝光 |
| P、F | train40 的排序下标 0、8、16、24、32 的最后 128 帧标定，含 0044。拟合 41,156 帧 | val25 整段 25,508 帧 | 各 13、37、73，20,355 查询/轮，40,710 步，122,130 次曝光 |

D 先封存所有预测和账本后才可由 CPU 打开 dev8 GT。D 完成且判门写入不可变文件后，P/F 才可开放 train40 训练 GT。P/F 开跑前锁定所需矩阵，全部已授权 val 输出封存后一次性放行 val GT。若 F 中途失败不可恢复，先终止全部后续 val 推理、留存覆盖和盲锁，再对已完整 P 与已完成 F 如实评分，F 不得晋级。拟合与标定读取各自范围的监督，推理与测速零 GT。记录数据访问日志。上游检测器见过 dev8，val25 已反复开发，D 与 F 的训练集有重用，不声称未见过的独立盲测。

从头初始化。每个 seed 重置 Python、NumPy、torch、s26_detector.SEED、s26_trackers.SEED。保持 [S26](../../scripts/s26_trackers.py) 的 PairTrainDataset.sample、pair_objective、原增强与训练循环，D 借用 [S50](../../scripts/s50_fit.py) 的四尾段适配语义，P/F 用五尾段。每段 13 帧起步长 2，跳过无检测查询，历史 1..12 抽四个，保留概率 0.75。按上轮顺序用 Random(seed+epoch) 原地打乱，epoch 1..6，增强流 Random(seed+19) 仅初始化一次。关联、双向对比、可见性、分离权重 1/0.5/0.35/0.1。FP32，关闭 TF32，AdamW lr 3e−4 逐步余弦至 3e−5，weight decay 0.01，batch=3 含尾批，梯度裁剪 2。固定第六轮末权重。无 S50 辅助头、额外损失或打分。相同 split/seed 的初值、样本顺序、增强流须相符。

### 3.2 模型与对照

调用 `s52_neighbor.build_model(s26_trackers, arm)`。K0 单独用 [S34](../../scripts/s34_ablation_model.py) 的 `AblationTemporalAssociation(256, True, True, 0)`。按 arm 重建后严格加载 state_dict。全为 356,482 个可训练参数。K_OUT 的 K 指注意力的键，K0 指邻框数为零。正式训练、增强、标定、推理和测速都走对应 encode。各组强制走原 B2_PAFPN_RT 数据与原损失路径，不能用新名字触发旧的 ViT/MOTIP 分派。

原 B2 对每个主体 i 选择同帧正 IoU 前三个邻框 j，保持主体 4 个分区与所有位置、相对几何、padding 和原注意力层。邻框 7×7 的每格中心由 j 映射回图像，落在 i 的半开矩形外就保留。自适应池化四分区由行列 0..3 和 3..6 组成，中心线复用。各区 16 格中有 1..15 格保留时，令 Δ 为保留格投影内容均值减全区投影内容均值。零格、16 格、无效邻框均置 Δ=0。Δ 不包含位置或几何。每个有向框对独立计算。

| 模型 | 键增量 | 值增量 | 范围 |
|---|---:|---:|---|
| BASE | 0 | 0 | D、P，作为 F 同轮参照 |
| V_OUT | 0 | Δ | 唯一主臂，D、过门后 F |
| K_OUT | Δ | 0 | 寻址对照，D/F |
| KV_OUT | Δ | Δ | 同时裁剪，D/F |
| V_ROT | 0 | 每区布尔掩码转 180° 后的 Δ | 数量匹配的错位对照，D/F |
| V_HALF | 0 | 0.5Δ | 仅 D，强度敏感性，不可事后替主臂 |
| K0 | 无邻框 | 无邻框 | 仅 P，同期重训的 S51 对照 |

若只看到收益，不能断言外侧等于未遮挡区域。记录每段有效有向邻框数、0/16 格回退数、部分替换分区数和保留格直方图；按真实帧统计，另列合成增强。模型 audit 回调接收 valid 与保留数，分母为有效框对乘四，不把 padding 计入。BASE 可只读复算掩码计数。测速关闭统计。

### 3.3 策略与标定

每份权重接 [PLAIN](../../scripts/s24_track.py) 的 PolicyTracker 与 [HYBRID](../../scripts/s31_hybrid.py) 的 HybridTracker，均 strict=True，含原有高低匹配、出生、历史、输出及 HYBRID 特有 OCR。标定、正式、截断和测速用一致的编码与策略。每个序列、候选从空状态开始，重置 ID、RNG 与 Kalman。AUTO 每模型每策略每 seed 单独按 [S50 标定公式](../../scripts/s50_online.py) 扫 27 个合法点，低门≤高门。按尾段分别算 IDTP 再汇总。目标为 200×IDTP/max(1,GT+pred) − 0.15×switches − 5×max(0,pred−GT)/max(1,GT)。平局按切换少、高门大、低门大、外观权重小。回传所有候选、分数量纲、实际阈值与边界命中，不使用 MOTIP 阈值。

FIXED 复用同数据同 seed 同策略 BASE 的 AUTO 标定，独立从首帧跑，即使参数恰好相同也保留运行记录。BASE 自身 AUTO 即固定参照。禁止重复拟合、共享轨迹状态或挑最优政策替换主结果。

## 4　自动顺序与决策

唯一矩阵来源为 [s52_design.matrix](../../scripts/s52_design.py)。主键为 (seed, arm, policy, AUTO 或 FIXED)，另以 scope 和 attempt 隔离。相同 seed 的 P 与 F 共用 BASE 的训练和推理记录。P/F 的六卡首批为 BASE 和 K0 各三种子，若 F 获准再按 V_OUT、K_OUT、KV_OUT、V_ROT 各 13/37/73 排队。D 按矩阵模型顺序各一卡。只在上一阶段通过并有预算时继续。

| 阶段 | 工作和证据 | 通过动作与失败出口 |
|---|---|---|
| A0 | 第 2 节静态检查。按 S51 文件锁逐项验 65 份缓存、上游版本、路径、帧数和 D 拟合索引。只用元数据与 offsets 预核 P/F。对结果 JSON 做真实写入读回，检查 Python 标量、空分组、GT 拒读、缺行拒判、失败报告和余量。 | 锁定全部运行入口后进 A1。无法验证转 R。 |
| A1 | 物理 1 先跑 D 的六个模型及 K0 各 12 步，仅用 D 训练样本，不能续训。核对同权原 B2、无交叠、相同框、无有效邻框、逐分区空选格和全选格回退，误差 ≤1e−5。部分重叠验证新取值生效、V_ROT 保留数一致、V_HALF 增量减半、K0 固定四键、组间隔离、注意力参数梯度 12 步并集非零有限。跑两套策略 0001 前 200 帧和小型模拟回传。 | 记录峰值、吞吐及各阶段资源投影，通过进 D。失败不判科学门。 |
| D | 6 次训练、324 个标定候选、12 AUTO+10 FIXED，176 段，166,430 帧次。0012 物理截断前 200 帧逐组对齐。物理 1 用 0012 全段同步测速 BASE 和 V_OUT 的两套 AUTO 策略，前 20 帧预热，batch 1，原图单次检测至输出，排除解码。预测和账本完整封存后 CPU 单次 TrackEval。 | D 科学门通过则锁定 P+F，未通过则锁定 P，记录 F 为 NOT_RUN / GATE_STOP。D 工程不完整转 R。 |
| P | 独立复核，6 次拟合，324 个候选，12 AUTO+6 FIXED，450 段，459,144 帧次。核对六轮末权重、训练暴露、所有 0004 的 200 帧物理截断。 | 已获准且预算足进 F，否则转 V。P 不以任何 val 成绩选择 F。 |
| F | 仅 D 双门通过且剩余时间足够。追加 12 次拟合、648 个候选、24 AUTO+6 FIXED，750 段，765,240 帧次。仅 V_OUT 额外跑两策略固定点。0004 截断标准同 P。 | 完成或终止后转 V。禁止按种子择优。 |
| V | 全部 val 推理结束及哈希复验通过后才开放 GT，一次正式 TrackEval，成绩按 P/F 分开判定。完整 P 共 18 个总体，P+F 共 48 个总体。 | 核对所有正式值、覆盖和门后转 R。无已封存完整组则只报缺口。 |
| R | 记录工程验收、实际资源、科学门和各阶段停止原因，更新交接。 | 仅至报告交付。禁止自动追加。 |

**判门运算。** 先核各阶段所有总体、逐视频、标定与来源再调用 `s52_design.evaluate`，禁止把缺失行填零。D 用 dev8，P 用 bridge，F 用 confirm 并带上同轮 P。官方 TrackEval pedestrian COMBINED_SEQ 0–100 分，计数为整数，保持完整精度。P/F 先按 seed 取总体差再平均。按视频展示时先在视频内取种子平均，精确零才记平，不以逐段平均替代官方聚合。三种子仅描述波动，无显著性主张。

- **D 系统门**。取两个 BASE/AUTO 的 HOTA 较高者，平手 HYBRID。V_OUT/HYBRID/AUTO 须 HOTA ≥ max(57.572,参照)+0.75，且 ΔAssA ≥1、ΔIDF1 ≥0、ΔDetA ≥−0.50、IDSW 不增。
- **D 归因门**。HYBRID/AUTO 下 V_OUT 对 K_OUT、KV_OUT、V_ROT 分别须 ΔHOTA ≥0.30 且 ΔAssA >0。HYBRID/FIXED 下 V_OUT 对同策略 BASE 的 HOTA 和 AssA 也都须严格提高。PLAIN 和 V_HALF 只作为迁移与强度证据。两门均过才允许进入完整确认。只过系统门可记系统观察，主机制仍停。
- **P 论文复核**。同策略 BASE 减 K0，分别对 PLAIN 和 HYBRID 判定。AUTO 三种子均值 ΔHOTA ≥0.50 且 ΔAssA ≥0.80，至少两个相同种子两项均正，固定 BASE 阈值下两项均值也均正。PLAIN 失败须并列原 S51 成绩及冲突；两策略都通过才支持“在两套策略下复现”。只做一轮，不改旧结论的历史记录。
- **F 确认门**。参照按三种子平均 HOTA 选一个 BASE 策略，禁止逐种子取强者。系统门改为均值 ΔHOTA ≥0.75，保留其余四项均值条件，另要求至少两个种子同时提高 HOTA 与 AssA。归因门同 D，比较三种子平均差。PLAIN 下另报 V_OUT 对 BASE，两指标任一不升均不宣称跨策略稳定。两门通过也只交研究端审阅代价和案例。未通过关闭，不以 P 或次要臂改判。预算不足或关键缺失标 INCONCLUSIVE。

## 5　回传与停止点

权威目录 `reports/feasibility/s52_neighbor_value_v1_20261218/`。按 [报告模板](../templates/report_bundle/README.md)新建，保留所有尝试和未执行原因。Git 应能回答外侧取值是否胜出、相同阈值下是否仍有收益、这些收益在两套策略中能否复现。

1. README 首屏分列 D、P、F 的授权条件、预计与完成覆盖、工程状态、科学决定、完整性警告和停止点。run_manifest.json、checks.json、artifacts.json 和 evidence/ 附运行锁、完整命令、配置、依赖、来源、GT 边界、资源、失败、补丁及复用谱系。真实脚本与配置留在仓库，模型、缓存、日志、轨迹和逐帧大账本留在数据盘。
2. learning_curves.csv 逐轮列各损失、有效参数、真实更新量、样本与增强哈希、步数、梯度、lr、耗时、末权重。evidence/calibration.csv 列全部候选及选择，evidence/coverage.csv 列每次运行及分母，另附盲锁、前缀、速度、分区计数和逐门实测原值。各阶段可独立恢复，评分后导出失败只从原评分修复。
3. aggregate_metrics.csv、per_sequence_metrics.csv 按模板九指标全精度导出，包含所有计划组状态、来源定位和缺失原因。完整复核原始评分、种子和逐视频计数，交付配对差、最差视频、IDSW、FPS、显存和训练成本。不跨轮混用原 S51 锚点。
4. 盲态账本以序列、帧、检测原始行号作键，保留两轮匹配、被选轨迹、打分、发射、旁人变化。D/F 对 V_OUT 和 BASE，P 对 BASE 和 K0，各策略 AUTO 分别统计。按 [S50 common_stats](../../scripts/s50_diagnose.py)在离线一对一 IoU≥0.5 后按同 GT 的相邻共同发射间隔 1..30 帧比较各自身份连续性，不跨臂直接对齐 tid。diagnostics.json 报改善、损伤、均连续、均断裂与不可判定分母，cases.jsonl 按 seed、序列、帧、检测号取各层首两例，附前后 8 帧和旁人影响，缺层记零。只作独立闭环描述，不推断注意力因果。
5. 更新 LATEST、报告索引、进度。回信给出版本、覆盖、主要结果、偏离、权威报告、实际停止点及研究端待审事项。到 R 为止。
