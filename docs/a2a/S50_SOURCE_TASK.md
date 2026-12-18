# S50 v1 · 训练局部身份来源关联头

**2026-12-18 · 研究设计冻结，待用户下发。尚未执行。** [协议](../../manifests/protocols/s50_source_v1_20261218.yaml) · [研究决策](../research/s50_direction_20261218.md) · [A2A 规范](../experiment_task_contract.md) · [模板](../templates/server_experiment_task.md) · [汇报规范](../experiment_reporting.md)。独立轻量跟踪路线。S49 仍然关闭。

## 1　身份与决策

论文问题是能否通过可控遮挡来源监督，让一次检测前向产生的局部特征更适合在线身份分配。主要终点为 DanceTrack motion_dev8 官方 TrackEval pedestrian COMBINED_SEQ HOTA。主要模型 FULL 与 LOCAL 只差配对响应损失。B2 和另行校准的 HYBRID 是两套同检测、同训练范围的系统参照。数据已反复用于开发，研究端已看到 [S27](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md)、[S31](../../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md)、[S34](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/ablation_2x2_and_k.csv) 及 S49 结果，未见本轮成绩。

**先训练，再做完整闭环。** 第 1 轮一次性跑完六次训练、七组标定、八组独立闭环。开发门与机制门分开，详见第 5 节。若通过，仅建议再用一轮做独立确认。均未通过就关闭。服务器不升级多种子、完整 val、其他库或 test，不提交榜单。

### 服务器领取与第一步

任务 ID 为 `s50_source_v1_20261218`。从 [LATEST](LATEST.md) 只领取这一项。先读 [AGENTS](../../AGENTS.md)，从服务器仓库根目录记录接收时间、实际 HEAD 与工作树。协议中的 `base_commit=211bf73…` 是设计所依据的历史版本，勿回退到该提交。记录本次任务书、协议、检查脚本的 SHA256 和含时区的冻结时间。协议、文件锁或入口冲突时回传差异，禁止自行重算锁来放行。

下列两条是本地验证过的 CPU 检查。使用具备 PyYAML 和 PyTorch 的解释器，在服务器 A0 重新执行并保存 stdout、stderr 和退出码。

```sh
CUDA_VISIBLE_DEVICES='' python -B scripts/s50_check_handoff.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -B -m unittest discover -s tests -p 'test_s50_source.py' -v
```

预期 `PASS_REPO_ONLY`、22 项文件锁、6 项单测通过且零跳过。该检查不访问服务器数据盘、真实 GT 或 GPU。通过后继续 A0 的运行集成，不能据此直接开 B。服务器负责实现 S50 专用训练、跟踪、评测适配和调度入口。运行环境优先用协议的 `paths.python` 与 `score_python`，缺失时仅允许解析到同一环境的实际路径，记录版本和差异。每个阶段首次执行前归档可重放命令、配置、代码快照、依赖和输入锁。

## 2　输入与模型

- 使用[固定拆分](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml)的 motion_train 32 段与 motion_dev 8 段。[S27 清单](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/input_splits.json)仅取 train 元信息。每段 1..N，32 段共 34,231 帧。仅保留 0001、0023、0061、0080 的末 128 帧供标定，共 512 帧。**原 S27 的 0044 属 dev8，整个视频排除出训练和标定。** 其余拟合帧共 33,719，实际采样查询帧数按读取器确定。dev8 完整 7,565 帧。YOLOX-X 曾用 train40 微调，不能声称检测器未见 dev8。旧 B2 权重及 test/val 数据禁用。
- 数据盘为 /media/imc/data/mot-data。使用协议 S26 根目录的 detector_features/train 下按序列封存的 summary.json、index.npz、boxes.bin、roi.bin。核对 [S27 缓存校验](../../scripts/s27_prepare.py#L113)的 train 部分。conf=0.10，NMS IoU=0.70。读取 [FeatureReader](../../scripts/s26_trackers.py#L216) 的 pafpn、min_conf=None，原序 N×256×7×7 FP16 转 N×49×256。禁止重排、二次 NMS 或改检测阈值。若仅 ROI 文件缺失，允许用同权重同投影同推理设置在完成 GPU 安全预检后于物理 1 在新目录恢复缺失文件，要求 boxes、offsets 与原记录一致、ROI 字节哈希等于原 summary。其余输入缺失或冲突先回传，禁止就地覆盖。
- 训练与标定 GT 只取 train32，生成专用 inventory，仅含这 32 个 train 条目和上述四尾段；沿用 [PairTrainDataset.sample](../../scripts/s26_trackers.py#L315) 的采样语义。按 train32 排序，每段从 13 帧起到拟合终点步长 2，跳过无检测查询帧。历史在 1..12 无放回抽四个间隔，各以 0.75 保留，至少一个。按原 IoU 0.25 串联历史、原预测与 0.04 抖动，检测与 GT 一对一 IoU ≥0.50，末次历史命中定义正边。关联训练、标定、在线推理三套进程和数据权限分离。dev8 标注只在所有预测及决策记录封存后由 CPU 评测读取。A0 可核对清单中预存的 dev8 GT 哈希字段，不能打开 dev8 GT。
- 每个训练组从随机初始化的 [S26 B2](../../scripts/s26_trackers.py#L69) 开始，256 输入、128 隐层、K=3、历史 4、MAX_AGE=30。共用 seed 73，显式设置 Python/NumPy/Torch、s26_trackers.SEED 和 s26_detector.SEED。先建同一 B2，再建 [SourceHead](../../scripts/s50_source.py)，验证 B2 初始张量逐字节一致、新头初始张量五组一致。禁止直接运行会写 S26 的入口，另建 S50 专用根和入口。Frozen detector 不反传。训练阶段按原流程用 combine，在线仍用 0.70 combine + 0.30 anchor 再归一化。

### S26 适配边界

- [原构造器](../../scripts/s26_trackers.py#L289)硬编码了 5 个尾段。S50 专用构造器仅加载 [train_inventory](../../scripts/s50_check_handoff.py) 生成的 32 段元信息，并将尾段断言改为与协议中四个区间逐项相等。该函数参数为已解析的 S50 协议、拆分 YAML 和 S27 清单 JSON。保留旧字段名 `train40_calibration_suffixes` 仅为兼容。先核对服务器 S26 对应元信息，再打开 train32 的 GT。不得为满足旧断言补回 0044、重新按步长取段或加载旧 40 段后过滤。
- 拟合、标定与输出绑定到本轮路径。保持 `s26_detector.feature_folder` 指向只读 S26 缓存，若有合规恢复，另列新文件路径与哈希。每组 `order` 从排序后的同一拟合列表开始，epoch 1..6 在上轮顺序上按 `random.Random(73 + epoch).shuffle(order)` 打乱，原增强的 `random.Random(73 + 19)` 每次独立训练只初始化一次。所有新头绑定 B2 的 PAFPN 架构和网格分支，不能把新组名直接交给 S26 字符串分派，否则可能误走 ViT 或 MOTIP。
- 逐候选重新初始化 tracker，四尾段各从局部帧 1 开始，GT 用原帧号。每段分别求 IDTP 后汇总四段的分子分母，再求一次代理目标。每组每候选必须为 512 帧，禁止继承旧日志的 640 帧分母。HYBRID 只复用 S31 策略，禁止调用其默认划分或加载历史权重。

## 3　训练矩阵与推理接线

| 组 | 训练 | 在线得分 | 新增训练监督 |
|---|---|---|---|
| B2 | 原 B2，356,482 参数 | 原 PolicyTracker | 无 |
| HYBRID | 复用此轮 B2 末轮 | [S31 HybridTracker](../../scripts/s31_hybrid.py) 独立标定，含原 OCR | 无 |
| POOL | B2 加两个无偏置投影，共 372,866 参数 | 池化向量对各历史投票 | 双视图来源面积比例交叉熵 |
| HEAD | 同参数 | 49 格分别对历史投票 | 只用原损失，关联 BCE 经过新分数 |
| BAG | 同 HEAD | 同 HEAD | 同 POOL 的面积监督，先平均局部概率 |
| LOCAL | 同 HEAD | 同 HEAD | 双视图逐位置来源交叉熵 |
| FULL | 同 HEAD | 同 HEAD | LOCAL 加配对响应损失 |
| FULL_OFF | 复用 FULL 末轮 | FULL 的标定值，强制新增分数为零，从第 1 帧重新跑 | 无再训练或再标定 |

**接线约束。** 参考代码实现数学核心，服务器负责集成、命令、配置、GPU 守护和报告。以下是接口说明，不能当作已验证的服务器命令。

1. 完整继承 [pair_objective 与 train_pair](../../scripts/s26_trackers.py#L403) 的基础损失和增强。新组使用 encode_spatial 取得输出归一化之后、池化之前的 z、原 pooled f、原 visibility logits l。单模型单进程 eager 模式。记历史表征为 m。两个独立无偏置 128→64 投影，L2 归一化，8 倍点积在所有现存历史列 softmax。POOL 以 f 代替 z。其他组依 sigmoid(l) 的归一化权重平均各格概率。新增分数为 0.15 × (平均概率 − 1/历史数)，不足两条历史或无检测返回零。历史数按每帧本来要传入 score_parts 的列数确定，先投票再做原合法性约束，后续不重新归一化。
2. 仅将新增分数加到 combine_scores **之后**。训练在原 0.40 外观权重下使用 BCEWithLogits(8×(新总分−0.43), positives)。原双向 InfoNCE、可见性、分离损失及 [cut_paste](../../scripts/s22b_train.py#L122) 全保留。基础四项权重为 1、0.5、0.35、0.1。原可见性监督不被来源标签覆盖。所有附加损失反传到 B2 与两个投影，禁止 detach。参数加入同一优化器并计入裁剪。
3. 对有新增监督的四组，在原 CPU sample 上用 make_twins(positives,73,epoch,int(seq[-4:]),frame)。只用正边行列各唯一的检测，不足三人则该样本新增损失为零，原损失照训。独立随机流选至多四名主体，每名选另两名不同来源。在同一个 7×7 网格内，高宽各在 2..4 均匀选，左上角均匀合法。两个视图在同一矩形拷贝两个来源同位置的原始 token，保留主体框。各视图独立 group 以隔离同帧邻居。新损失用 paired_training_loss(head,b2,ex["tokens"][query],boxes[query],mem,twins)，索引相对于当前帧，绝不能用拼接的全历史索引。没有额外 memory 更新或混合视图跟踪。
4. 区外目标为主体对应的历史列，区内为各自来源的历史列。POOL、BAG 的目标为区域面积比例。LOCAL、FULL 采用逐格 CE，按所有主体、两视图和 49 格平均。四组新增 CE 权重均为 0.25。FULL 另加 0.10 × 配对损失。令 p 为每格对历史的概率，a、b 为两个来源列，D = [(pᴬₐ−pᴬᵦ)−(pᴮₐ−pᴮᵦ)]/2。每主体分别计算区内 (1−D)² 均值与区外 D² 均值，再等权平均两区和主体。区外只约束两来源的相对偏好。配对分支仅训练期存在。记录实际有效样本和复制格数。
5. 训练沿用原 FP32、TF32 关闭、AdamW、lr 3e−4、weight decay 0.01，batch=3，梯度裁剪 2，按步余弦降到初始 lr 的 0.1。6 个 epoch，每轮 N 个相同拟合查询，保留尾批，6×ceil(N/3) 步，仅选 epoch 6。原始顺序、逐轮 shuffle、增强 RNG 逐组一致。独立记录 N、优化步、原始样本、复制次数、有效梯度和训练曲线。工程冒烟不接续训练。
6. 在四个尾段上从空状态分别标定。所有组使用 STRICT_HIGH_EMIT，修正 [S26 默认非严格代理](../../scripts/s26_trackers.py#L751)，参考 [S27 实现](../../scripts/s27_pair.py)及 [Hybrid 标定](../../scripts/s31_track.py#L31)。权重 {0.25,0.40,0.55} × 高门 {0.35,0.43,0.51,0.58} × 低门 {0.30,0.38,0.46}，仅低≤高，共 27 组。最大化原 matched-IDF1 proxy − 0.15×代理切换 − 5×max(0,pred−GT)/max(1,GT)，平局依次取切换少、高门大、低门大、权重小。公开全部候选和最优值是否在边界。先复算分数量纲和实际生效阈值，S50 无 MOTIP computed_sim_threshold。
7. [在线路径](../../scripts/s23_track.py#L80)须同时修改标定、正式、前缀和测速的得分入口。真实推理无 GT、混合视图或未来帧。保留原 [两轮匹配](../../scripts/s22b_track.py#L56)、出生、锚更新、漏检和 [严格输出](../../scripts/s24_track.py#L29)。新头只加分，不直接写历史。每段重置轨迹、ID、Kalman 和 RNG。FULL_OFF 也独立演化。若复用按帧特征，只可复用 m 参与前的量，不能缓存跨参数组合的历史或合成分数。

## 4　执行矩阵与资源

用户把本任务交给服务器后，A0 → A1 → B → C → D → R 在各工程检查通过后自动继续。除 D 的正式判门外，不因某项分数、局部准确率、训练损失下降缓慢或某段成绩中止。缺任务输入、预算无法覆盖整组、修复用尽或不可修复错误则进入 R，写明 INCONCLUSIVE、保留已完成组和所有未运行组。禁止根据中间结果减少对照。

| 阶段 | 服务器动作与回传 | 通过条件 |
|---|---|---|
| A0 | 从 [报告模板](../templates/report_bundle/) 建立唯一 run，先验协议锁，记录 Git、任务、配置、环境、源码和脏补丁。核实 S26 权重、投影、40 份缓存、32/8 拆分、四尾段、拟合索引哈希和磁盘。实现新入口并在各阶段开始前锁定解析后的命令。 | 6 组共同初值一致，5 个新头初值一致，训练样本无 dev8、无尾段，第 1 节两项 CPU 检查通过。 |
| A1 | 物理 1 单卡先跑工程冒烟。六训练组各 12 步，FULL 额外在拟合集顺序中首个合格样本检查两投影和 B2 反向。取 FULL 冒烟第 12 步权重，在 0001 的 1..200 帧从空状态分别跑关头路径与原 B2 路径，固定原默认 (0.40, 0.43, 0.36) 和严格输出。再做六卡训练耗时、显存和剩余额度预估。 | 有效配对样本存在，FULL 的增量、辅助损失和两投影梯度非零且有限。禁用头时总分与原路径绝对误差 ≤1e−6，预测行相同。只检验接线。 |
| B | 六组分别独占允许卡，按 B2、POOL、HEAD、BAG、LOCAL、FULL 顺序分派，资源部分空闲时按队列执行。全量六轮，记录 loss 各项、步数、梯度、样本、额外视图、曲线、末轮权重和耗时。 | 六组均完成，无非有限值，原始样本序列一致，四组辅助视图的来源、位置、次数哈希一致。 |
| C | 标定 7×27 个配置，8 组在 dev8 跑 64 段共 60,520 帧次。每组对 0012 物理截断 200 帧与完整前缀核对。测速 B2 和 FULL。封存预测、配置、诊断账本后才可 D。 | 配置重算一致，预测字段合法、覆盖齐全、无 dev8 GT 读取、前缀一致、所有文件留存不可变哈希。 |
| D | CPU 复验 64 份预测及全部配置、决策账本的锁后打开 dev8 GT，按 [原评测接口](../../scripts/s42_score_helper.py#L69) 对全部条件一次运行原 TrackEval。另作同状态及共同检测诊断，输出全精度判门。 | 8 组官方总体、64 行逐段均完整，指标有限且导出与源一致。D 完成直接进入 R。 |
| R | 产出报告包，复核源值、覆盖、门及哈希，更新 LATEST、reports 索引、进度并停止。 | 缺证据不判科学失败，禁止选择性删组、发起第二轮或自动提交推送。 |

- 预算自服务器开始实施计，含工程等待至交付总墙钟 6 小时，累计 24 GPUh，新增数据盘 40 GiB，工程实施不超过 120 人分钟含在总墙钟内。A0/A1 建议 90 分钟，B 建议 150 分钟，C/D 建议 90 分钟，阶段间可借时，留 30 分钟 R。A1 首批编译不作稳态估时，按余时预判，资源不足先记录。两次兼容修复额度按全轮累计，只准路径、环境接口、日志、无语义变化的布局和调度修复。r0、r1、r2 独立目录，复用需核对完整输入、环境、代码和内容哈希并记录父尝试。失败不覆盖，OOM 不自动改 batch、精度、模型或样本。
- 仓库 /home/imc/yzy/MOT，数据根 /media/imc/data/mot-data。启动前核对物理编号、PCI、UUID、当前占用及内核记录，排除物理 0、5，尤其禁止探测 5。仅允许物理 1、2、3、4、6、7 对应的已核验 UUID，按物理序，各单卡进程只见自己的 UUID，逻辑 cuda:0。记录 CUDA_VISIBLE_DEVICES、逻辑物理映射、PCI、占用和 pre/postflight。禁用无差别 GPU 扫描，不干预他人进程。硬件异常、新 Xid、链路丢失、掉卡或非有限训练状态立刻停本任务并保留失败。CPU 进程禁用 CUDA。禁止写历史 run 和改动基础环境。

## 5　判门、样例与停止点

**系统价值。** 主臂 FULL。对每个新头单独报告能否过同一投入线。参照 R 取本轮独立校准 B2、HYBRID 中总体 HOTA 较高者，平手取 B2。以 0–100 点计，须 HOTA ≥ max(57.572, HOTA_R) + 0.75，且相对 R 的 AssA ≥ +1.00、IDF1 不降、DetA ≥ −0.50。IDSW、逐段胜负、FPS 和显存并列披露，任一变坏须在摘要点明。57.572 是历史投入底线。SELF、MK3、SAM 及旧 val25 分数另表参考，不能作轻量同预算对照。未测到端到端速度不得声称实时性。逐视频以同一序列配对，完整精度下差值恰为零计平，另报中位差与最差序列。单种子不作显著性推断。门槛只用于决定是否追加资源。

**方法增量。** FULL 过系统线后，对 LOCAL、BAG、HEAD、POOL 各须 HOTA ≥ +0.30、AssA ≥ +0.40，才进入配对增量复核。FULL_OFF 用于说明额外推理分支的贡献，不替代重训对照。即使判门通过，仍需评估 IDSW、效率、梯度尺度和交互样例，禁止宣称因果确定或首创。

- FULL 过两门为 REVIEW_PAIRED。FULL 只过系统门为 REVIEW_SYSTEM。若 FULL 未过系统线但有其他新头过线，标记 EXPLORATORY_ONLY，原主结果仍失败。所有过线新头中按 HOTA、AssA、IDF1 降序，IDSW 升序，再按 POOL、HEAD、BAG、LOCAL、FULL 排序，仅推荐首个进入独立确认审阅，注明事后选择风险。各臂全表必须保留。无新头过线则 STOP，此路线不再调参。
- 仅研究端复核可另立第 2 轮。若立项，冻结获选模型与最强简单对照、B2 及 HYBRID，DanceTrack train40→val25，配对 13/37/73，校准统一严格。要扩大至第二库与盲测，要求相对较强基础参照三种子平均 ΔHOTA ≥0.75、ΔAssA ≥1、ΔIDF1 ≥0、至少两种子 HOTA 增，且报告全部代价。未过即停。第 2 轮不在本次授权内。
- C 在 FULL 的每个真实帧更新状态前，用同一份预测、历史与合法边移除新增分数后重做两轮分配，影子结果不得写回。禁止再次调用会推进 Kalman 的 prediction。封存两套分配、原检测行号和历史末次实测的帧与检测行号，D 才加 GT 标签。以 GT 一对一 IoU≥0.50 标记当前检测及各历史最后实测检测的身份。仅双方都分配且三者标签齐全时比较正确性，另报出生、漏配、不可判定、其他身份损伤、强重叠（当前与另一检测框最大 IoU≥0.30）、轨龄和距上次观测帧差。独立 FULL 与 B2、LOCAL 的共同检测连续性按 [S47 第 6 节](S47_ONLINE_LIFECYCLE_TASK.md#6残余错误共同检测和案例)同 GT 相邻共同命中间隔 1..30 帧统计。按成功、损伤、均正确、均错分层，各层按序列、帧、检测编号取首两例，回传上下文及同帧旁人影响，缺层写零。无跨臂直接 tid 对齐。
- 测速固定物理 1、同环境、0012 全段、前 20 帧仅预热。原图经 S26 YOLOX-X 一次前向提 ROI、关联至输出，batch=1，同步计时，排除文件解码，报告检测、特征、关联、总毫秒、FPS 与峰值显存。轨迹成绩仍取封存缓存路径。测速故障单列，不能覆盖已完成正式结果。
- 权威目录见协议。按模板回传 run_manifest、覆盖、9 指标原值及源定位、总体与逐段、各组对照及逐门原值、训练曲线和选择记录、校准全网格、样本曝光、附加监督有效比例、分数和分配真正改变的分母、病例、效率、所有失败与修复、预算和清单。用 Git 表能回答“哪套系统胜出、配对项贡献多少、代价落在哪里”。原始模型和大账本留盘。无自动 Git 写入、无外部上传。

## 6　回传契约与终点 R

回传至 `reports/feasibility/s50_source_v1_20261218/`。数据盘工作目录为 `/media/imc/data/mot-data/runs/s50_source_v1_20261218/`。按[报告包模板](../templates/report_bundle/README.md)填表，所有阶段保留 attempt ID。以下为完整运行的预期覆盖，失败时交付已有证据和缺口。

| 阶段 | Git 中的必需证据 | 可复核的最小覆盖 |
|---|---|---|
| A0/A1 | `run_manifest.json`、`checks.json`、`evidence/preflight.json`、`evidence/smoke.json` | 仓库锁和运行锁分列，数据、GT 权限、初值、六组各 12 步、关头误差、GPU 映射和剩余资源 |
| B | `learning_curves.csv`、`evidence/fit.csv` | 6 次训练各 6 轮。按组列 N、步数、实际更新的参数量、输入与增强摘要、损失分量、梯度、末轮权重哈希。逐步原始记录留盘 |
| C | `evidence/calibration.csv`、`evidence/blind_lock.json`、`evidence/efficiency.csv` | 189 行含三元组、计数、目标值和选择标记。64 段预测、账本及配置的锁定时间和复验结果，8 次前缀校验，B2/FULL 各 1 次测速 |
| D | `aggregate_metrics.csv`、`per_sequence_metrics.csv`、`evidence/gates.csv`、`diagnostics.json`、`cases.jsonl` | 8 个总体、64 个视频结果，seed 73。模板九指标完整精度与源定位。每一项门列出条件、参照、原值、差值、阈值和是否通过。保留关闭头、同状态和跨组比较各自分母 |
| R | `README.md`、`artifacts.json`、更新后的 manifest 和 checks | 计划与完成覆盖、所有失败、偏离、复用、资源实耗、原始证据引用及报告文件哈希。记录实际执行的检查及无法核验项 |

执行状态、规范中的科学决定与本轮判门标签分列。两类 REVIEW 对应 `CONTINUE`，仅交研究端评审。EXPLORATORY_ONLY 和 STOP 均对主方法记 `STOP_CURRENT_METHOD`，前者另列候选。未完成关键比较记 `INCONCLUSIVE`，不以零填缺项。若仅缺测速，保留主分和判门，标明覆盖不全和速度未知。若评分后汇总出错，复用封存的原始分数恢复导出，不再次评分。

**回信按此顺序写**　任务与版本 → 完成组和分母 → 主结果或工程验收 → 失败、偏离和限制 → 权威报告路径 → 停止点及请研究端裁决的事项。更新 [LATEST](LATEST.md)、[报告索引](../../reports/README.md)和[进度](../progress_log.md)后在 R 停止。未经用户明确授权不提交或推送。
