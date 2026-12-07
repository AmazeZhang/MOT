# 在线多人跟踪研究调研：文献、数据集、方法与评价指标

**文献检索截至 2026 年 12 月 1 日｜12 月 2 日补核指标｜硕士课题研究端报告**  
**研究问题**　在单摄像头 RGB 视频中，人外观相似、交叉或暂时不可见时，怎样判断真正限制身份连续性的环节，并选择能检验这个判断的基准和指标？

## 一、对研究决策影响最大的三个结论

1. **优先补足对“当时能看见什么”的解释。** 同一次换 ID，可能源自真实目标没有检测框、框仍在但特征更像邻人、正确旧 ID 已经失效，或匹配时证据齐全却作出错误分配。这四种情形对新方法的要求不同。ByteTrack 说明低置信度框有时仍可关联；FDTA 直接改检测器输出的实例特征；OA-SORT 则针对遮挡造成的位置代价偏差。若只看 IDSW 总数，这三种机制都像在解决同一个问题。[ByteTrack](https://arxiv.org/abs/2110.06864) · [FDTA，§3–4](https://arxiv.org/html/2512.02392v1) · [OA-SORT](https://arxiv.org/abs/2603.06034)
2. **论文主结果宜用 DanceTrack，跨场景复验优先 SportsMOT；若主张升级到“可见性”，PersonPath22 的标注更有判别力。** DanceTrack 让外观相似且频繁换位，SportsMOT 改变运动和拍摄条件，PersonPath22 能用同一人的可见框与完整人体框核验遮挡代理。三种数据分别回答方法是否有效、能否迁移、所称机制能否被直接观察。[DanceTrack](https://dancetrack.github.io/) · [SportsMOT](https://mcg-nju.github.io/SportsVideo/SportsMOT.html) · [PersonPath22](https://amazon-science.github.io/tracking-dataset/personpath22.html)
3. **公开表里最值得对标的是受控增量。** 在 DanceTrack test 上，MOTIP2-L 的同骨干消融把 HOTA 从 71.5 提到 73.4，AssA 从 61.7 提到 64.9，DetA 只变 0.1 点。这支持三项空间先验作为一个组合改善关联。同一模型把验证集也用于训练，HOTA 又到 76.1。后一个差值回答训练数据的问题；任何单项先验的作用要读单项消融。项目自己的开发集分数应另表呈现。[MOTIP2，表 1 与 §4.4](https://arxiv.org/html/2610.10391v1)

## 二、方法演进：干预位置决定对照组

下面按跟踪器作出决策的顺序组织代表作。表中“怎样验证”是对本课题的研究判断。经典方法和近期方法承担不同的对照职责，年份新旧不能代替可比性。

| 干预位置与代表作 | 方法实际改变了什么 | 怎样验证它与当前问题相关 |
|---|---|---|
| 候选检测与轨迹延续。ByteTrack（ECCV 2022） | 先关联高分检测，再利用低分检测尝试找回尚未匹配的轨迹。阈值会直接改变哪些人有机会被跟踪。 | 若重现的人只出现在低分框中，应先比较同一检测流上的低分框恢复，连同新增 FP、FN 和断片一起报告。[原文](https://arxiv.org/abs/2110.06864) |
| 运动状态与镜头运动。OC-SORT（CVPR 2023）、BoT-SORT（2022） | OC-SORT 用恢复的观测纠正遮挡期累计的运动估计误差；BoT-SORT 综合运动、外观及相机运动补偿。 | 转播镜头平移时，许多人的图像位移会一起变化。运动模型应在相同检测、相机补偿开关和输出时刻下比较。[OC-SORT](https://arxiv.org/abs/2203.14360) · [BoT-SORT](https://arxiv.org/abs/2206.14651) |
| 遮挡下的位置证据。OA-SORT（CVPR 2026） | 用遮挡描述、位置偏移和运动修正缓解局部遮挡时的位置混淆，给出了免训练方案。 | 若同一人的可见区域缩小时框中心系统漂移，便有一个比新训运动网络便宜的对照。还应测框中心误差改善后，实际竞争候选的排序有没有改变。[原文](https://arxiv.org/abs/2603.06034) |
| 非线性运动。DiffMOT（CVPR 2024） | 将扩散模型引入 tracking-by-detection 的非线性运动预测。其完整系统成绩表明这条路线可行。 | 检验概率建模的独立价值时，让匀速、确定性网络和生成模型面对相同合法检测及邻域；同时记录真候选缺失率、重连 Top-1 和耗时。离线用 GT 从多个样本中挑最佳只能描述上限。[原文与项目](https://diffmot.github.io/) |
| 多线索关联与身份表征。CAMELTrack（2025）、FDTA（CVPR 2026） | CAMELTrack 学习按上下文利用跟踪线索；FDTA 用空间、时间和身份三个适配器增强实例可分性，涵盖深度、历史和质量感知对比学习。 | “融合线索”“加入深度”“近邻对比”均有直接先例。先检查同一批框中真身份与最强竞争身份的分差，再看独立闭环；FDTA 表 4 的分项组合是有价值的消融范例。[CAMELTrack](https://arxiv.org/abs/2505.01257) · [FDTA，表 4](https://arxiv.org/html/2512.02392v1) |
| 时间记忆。MeMOT（CVPR 2022）、MeMOTR（ICCV 2023） | MeMOT 对长短历史分别编码后融合；MeMOTR 用长期记忆改善轨迹表示的一致性与可分性。 | 应控制历史跨度、读取 token 数、可训练容量和推理延迟。再问收益来自多看了几帧，还是同样多的历史中确实选对了观测。[MeMOT，§3.4](https://openaccess.thecvf.com/content/CVPR2022/papers/Cai_MeMOT_Multi-Object_Tracking_With_Memory_CVPR_2022_paper.pdf) · [MeMOTR](https://arxiv.org/abs/2307.15700) |
| 端到端身份分配。MOTR（ECCV 2022）、MOTIP（CVPR 2025）、MOTIP2（BMVC 2026） | MOTR 用轨迹查询跨帧传递状态；MOTIP 让当前检测根据历史预测 ID 词或 newborn；MOTIP2 在训练扰动、损失和表示中编码空间先验，并更换检测骨干。 | 要区分检测框消失、旧身份已释放、旧身份仍合法但输给竞争者。内部词可复用，离线对齐需跟踪同一词槽的分配代次。比较空间先验时使用同骨干开关。[MOTR](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136870648.pdf) · [MOTIP](https://arxiv.org/html/2403.16848v2) · [MOTIP2](https://arxiv.org/html/2610.10391v1) |
| 训练时看到的错误。Maksai 与 Fua（CVPR 2019）、Lee 与 Kim（UAI 2022） | 前者用模型自身产生的错误轨迹训练评分函数；后者从模拟跟踪器的真实候选构造事件监督。 | 把错误历史用于训练已有明确先例。新贡献需要分离难例重复、错配持续时间及错误与真实观测对应关系的影响。[前者](https://openaccess.thecvf.com/content_CVPR_2019/html/Maksai_Eliminating_Exposure_Bias_and_Metric_Mismatch_in_Multiple_Object_Tracking_CVPR_2019_paper.html) · [后者](https://proceedings.mlr.press/v180/lee22a.html) |
| 更长时间范围的图关联。SUSHI（CVPR 2023） | 在视频片段内逐层用图神经网络把短轨迹并成长轨迹，使短期与长期关联共用一个层级框架。 | 可帮助判断未来帧是否含有早期缺失的消歧证据。记录允许前视的帧数、何时输出、能否回改结果；与零延迟在线法并列时注明信息条件。[原文](https://openaccess.thecvf.com/content/CVPR2023/html/Cetintas_Unifying_Short_and_Long-Term_Tracking_With_Graph_Hierarchies_CVPR_2023_paper.html) |

**对论文原创性的判断。** 文献已经覆盖可学习记忆、真实错误训练、显式遮挡补偿、生成运动和空间 ID 先验。更有潜力的主张是精确指出哪条观测失真、错在哪个时刻、同输入简单策略为什么纠不回来，再展示额外机制扩大了哪些可恢复事件的覆盖。若同检测、同合法 ID、同输出延迟下的简单策略已能解释收益，应收窄方法主张。这个判断来自上表对照，仍需项目结果检验。

## 三、数据集选择：什么问题能从标注中得到答案？

| 数据集与拆分 | 目标、标注与场景 | 在本课题中的位置与限制 |
|---|---|---|
| **DanceTrack**。40 train / 25 val / 35 test | 单类人体框和身份；舞者衣着接近，关节运动和相对位置变化大。train、val 公开标注，test 隐藏。 | 主基准。项目的 32/8 是从官方 train 内部切分，四个困难开发锚点已被查看。本地核验 41,796 张 train 图、25,508 张 val 图。官方仓库 2026 年 3 月更新后指向 CodaBench，旧段落仍留有 CodaLab 链接。[官方仓库](https://github.com/DanceTrack/DanceTrack) · [测试入口](https://www.codabench.org/competitions/14885/) · [本地数据清单](../../manifests/datasets/dancetrack.yaml) · [开发划分](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml) |
| **SportsMOT**。45 train / 45 val / 150 test | 篮球、排球、足球，共 240 个片段；标注场上运动员，转播镜头和急停变向增加运动歧义。作者按比赛划分，避免同场比赛片段跨官方拆分。 | 首选第二基准，整体之外按运动项目列收益与代价。同配方在 SportsMOT 重新训练，验证方法跨场景可复现；冻结 DanceTrack 权重直接迁移，回答零样本迁移。主办方规则页限制其他跟踪数据集预训练，后者应单列研究设置。官方仓库仍指向旧 CodaLab，网页可查，本次未验证新提交能被评分。[数据与规则](https://mcg-nju.github.io/SportsVideo/SportsMOT.html) · [官方仓库](https://github.com/MCG-NJU/SportsMOT) · [评测代码](https://github.com/MCG-NJU/SportsMOT/blob/main/codes/README.md) |
| **MOT17**。7 个训练场景 / 7 个测试场景 | 行人、静止与移动镜头。每个场景以 DPM、FRCNN、SDP 三套公共检测发布，文件列表因而是每集合 21 段。 | 适合检查街景迁移及检测器依赖；三份同视频应作为同一场景处理。注明 public/private detection 和是否插值。截至调研日，原 MOTChallenge 官方站明确为静态归档，提交和评测已经关闭。可规划有标签数据上的场景级验证，论文中标清本地拆分。[MOT17 官方归档](https://motchallenge.net/data/MOT17/) |
| **MOT20**。4 train / 4 test | 高密行人，部分夜间场景。官方训练总表平均每帧 149.7 个标注框，最密训练序列为 226.6。 | 对拥挤区误配和关联计算量有压力；四段训练视频限制跨场景结论。原官方测试站同样已归档，记录成功/失败都要避免把相邻帧当独立复验。[MOT20 官方归档](https://motchallenge.net/data/MOT20/) |
| **PersonPath22**。138 train / 98 test | 236 段，大部分为固定安装镜头；提供同一人的完整人体框、可见框、身份和严重遮挡等属性。 | 若要检验“框重叠是否反映真实可见性”，优先级高于再加一个只读总分的行人榜。可见框面积/完整框面积仍是矩形代理；必须记录目标过滤与严重遮挡的官方处理。[项目与标注](https://amazon-science.github.io/tracking-dataset/personpath22.html) · [论文补充表 2](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136680493-supp.pdf) |
| **PoseTrack21**。按官方 MOT、多人姿态跟踪、person search 任务口径 | 同时给人体框、关节及关节遮挡、跨帧和跨视频人物身份。提供测试“哪些身体部位仍然可见”的标注。 | 仅当论文要主张部位或姿态有额外身份信息时优先。姿态标注可用于训练监督和离线分层；在线输入应来自实际姿态估计器，且计入延迟。姿态任务分数与框 MOT 分数独立报告。[论文](https://ieeexplore.ieee.org/document/9879117/) · [官方工具](https://github.com/andor/PoseTrack21) |

**选择原则。** 相同代码在两个数据集各自训练完成，支持配方可迁移；同一 checkpoint 跨域使用，支持权重迁移；引入可见框或关键点验证中间量，支持机制解释。三类证据的训练许可、标注需求与可作的结论不同。论文阶段优先把前两套主基准做扎实，仅在确有标注缺口时引入第三套。在 SportsMOT 若能取得比赛分组，描述性不确定性按比赛聚类更合理；缺少分组时报告逐视频结果和这个限制。[SportsMOT 数据说明](https://mcg-nju.github.io/SportsVideo/SportsMOT.html)

## 四、公开结果怎样读

以下均为**原作者**报告的官方测试集结果，HOTA、DetA、AssA、IDF1 为 0–100 点，按原文精度抄录。表内没有本项目成绩。“常规”沿用各论文与额外训练数据对比的行，须进一步核对通用检测预训练、网络规模与推理策略，才可开展方法归因。

| 数据集 / 配置 | HOTA | DetA | AssA | IDF1 | 来源与可比较范围 |
|---|---:|---:|---:|---:|---|
| DanceTrack test / MOTIP，常规 | 69.6 | 80.4 | 60.4 | 74.7 | 原始 ID 预测系统参照。[MOTIP 表 1](https://arxiv.org/html/2403.16848v2) |
| DanceTrack test / FDTA，常规 | 71.7 | 81.0 | 63.5 | 77.2 | 特征适配系统参照；模块增量见作者自己的表 4。[FDTA 表 1、4](https://arxiv.org/html/2512.02392v1) |
| DanceTrack test / MOTIP2-L，关闭三项空间先验 | 71.5 | 83.0 | 61.7 | 73.8 | 与下一行使用同一 DEIM 骨干和训练设置。[MOTIP2 表 1](https://arxiv.org/html/2610.10391v1) |
| DanceTrack test / MOTIP2-L，开启三项空间先验 | 73.4 | 83.1 | 64.9 | 77.0 | 成对差为 +1.9 / +0.1 / +3.2 / +3.2 点。[MOTIP2 表 1](https://arxiv.org/html/2610.10391v1) |
| DanceTrack test / MOTIP2-L，train+val 训练 | 76.1 | 84.9 | 68.4 | 79.6 | 数据使用发生变化，另列。此权重不能用于同一 val 的无重叠评测。[MOTIP2 表 1 注](https://arxiv.org/html/2610.10391v1) |
| SportsMOT test / MOTIP | 72.6 | 83.5 | 63.2 | 77.1 | 作者注明只使用 SportsMOT train 作为跟踪训练集。[MOTIP 表 2](https://arxiv.org/html/2403.16848v2) |
| SportsMOT test / FDTA | 74.2 | 84.1 | 65.5 | 78.5 | 在运动场景中的系统参照。[FDTA 表 2](https://arxiv.org/html/2512.02392v1) |
| SportsMOT test / MOTIP2-L | 76.0 | 85.6 | 67.5 | 78.9 | SportsMOT 域内训练的系统参照。[MOTIP2 表 2](https://arxiv.org/html/2610.10391v1) |

**项目坐标。** 已有 G1 在 DanceTrack **完整 val** 上的 OC-SORT 为 HOTA 52.059、AssA 35.130、IDF1 51.623。S15 在 **dev8** 上原生 MOTIP 为 71.619 / 60.535 / 75.231，官方权重存在 DanceTrack train 重叠风险；MIX 与 PREFIX 的八个输出文件均相同。由此可以判定 S15 这一评分组合没有胜过简单对照。直接拿 71.619 与上表 69.6 相减，会把拆分、训练历史和运行策略同时混入差值。S16 在写作时由用户确认运行中，本地尚无回传结果。[G1 官方导出](../../reports/baselines/g1_ocsort_val_20261111/trackeval_summary.txt) · [S15 总体 CSV](../../reports/feasibility/s15_motip_branch_evidence_v1/aggregate_metrics.csv) · [S15 审阅](../../reports/feasibility/s15_motip_branch_evidence_v1/CLAIMS_FROM_RESULTS.md)

## 五、指标：一次 ID 切换能损失多少身份信息？

**HOTA** 在每个定位阈值 α 上计算 HOTA(α) = √[DetA(α) × AssA(α)]。DetA 是 TP/(TP+FP+FN)；AssA 在每个真阳性匹配上，计算其 GT 身份与预测身份的时间关联 Jaccard，再按匹配平均。TrackEval 在 0.05 到 0.95 的 19 个阈值上平均 HOTA(α)。因此，将报告中已经分别平均的 DetA 和 AssA 相乘再开方通常得不到报告的 HOTA。跨序列应采用 TrackEval 的 COMBINED_SEQ，另给逐视频胜平负。代码以各阈值累计计数、匹配权重合并序列，八个视频 HOTA 的算术均值代表另一个问题。[HOTA 原文](https://arxiv.org/abs/2009.07736) · [TrackEval 实现](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py)

| 指标 | 回答的问题 | 本项目使用时的边界 |
|---|---|---|
| DetA、DetRe、DetPr、LocA | 人是否被输出，漏失和误报如何权衡，匹配框的定位质量怎样？ | 固定检测缓存也可能因轨迹确认、出生规则改变最终输出框数。应核对输入检测与输出轨迹两层。[HOTA 定义与实现](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py) |
| AssA、AssRe、AssPr | 同一 GT 的匹配是否集中在同一预测轨迹，一条预测轨迹是否混入他人？ | AssRe/AssPr 可辅助区分断裂与混合，统计只在匹配及指定阈值语义下成立。同步读检测指标、轨迹例子及不可见区间。[HOTA 原文](https://arxiv.org/abs/2009.07736) |
| IDF1 | 通过整段 GT 与预测身份的一对一最优映射，多少身份检测得到正确解释？IDF1 = 2 IDTP /(2 IDTP + IDFP + IDFN)。 | 适合衡量长期保持同一身份。事件何时发生、几帧后恢复，不能从一个 IDF1 数推回。[Ristani 等原文](https://arxiv.org/abs/1609.01775) · [Identity 实现](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/identity.py) |
| MOTA、IDSW、Frag、FP、FN | MOTA = 1 − (FN+FP+IDSW)/GT 检测数。IDSW 统计匹配身份切换，Frag 统计已跟上的 GT 被中断又恢复跟踪。 | 减少一次切换与减少一次漏报在 MOTA 的分子中同权，后续持续错多少帧不会按帧再扣 IDSW。IDSW 和 Frag 使用评测器的匹配历史及过滤规则。[CLEAR MOT](https://doi.org/10.1155/2008/246309) · [TrackEval CLEAR](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/clear.py) |
| 时间尺度指标、成本指标 | 身份能保持多久，系统需要多长时间才能输出一个决定？ | Local Metrics 提出限制轨迹匹配时间范围，可补充短期与长期解释。另列端到端毫秒/帧、输出延迟（帧）、设备、输入分辨率、是否含 detector；低 FPS 与使用未来帧是两个不同代价。[Local Metrics for MOT](https://arxiv.org/abs/2104.02631) |

**一个能手算的反例。** 单人 100 帧，预测框每帧与 GT 完全重合，无漏报或误报，预测 ID 中途恰好换一次。若 ID 分成 50+50 帧，两条预测轨迹都只覆盖半个 GT；若分成 90+10 帧，则一条轨迹保住九成历史。两者的计数指标相同，持续性指标却明显不同。

| 两个预测 ID 各持续多久 | IDSW | Frag | MOTA | DetA | AssA | IDF1 | HOTA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 帧 / 50 帧 | 1 | 0 | 99 | 100 | 50 | 50 | 70.71 |
| 90 帧 / 10 帧 | 1 | 0 | 99 | 100 | 82 | 90 | 90.55 |

令第一段占比为 p，AssA = p²+(1−p)²，IDF1 = max(p,1−p)。这是依指标定义构造的算例，单位为点；没有遮挡、出生、漏检或第三人干扰。它解释为什么报告总 IDSW 时还要标出错配持续和覆盖的 GT 帧数。[HOTA](https://arxiv.org/abs/2009.07736) · [Identity](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/identity.py)

**实现复核（12 月 2 日）。** 依项目 G1 锁定的 TrackEval 提交 `12c8791b`，逐帧输入同一个 GT、预测 ID 在第 51 帧或第 91 帧切换、匹配相似度恒为 1。直接调用原版 HOTA、CLEAR、Identity 的 `eval_sequence`，两组共 14 个输出均与推导在浮点容差内一致。此检查覆盖指标计算函数；数据集读入、忽略区域处理和评分网站属于另一个验证环节。[项目版本锁](../../manifests/upstreams/trackeval.yaml) · [固定版本实现](https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics)

## 六、怎样把文献转成对本课题有用的判断

| 回传里看到的现象 | 文献提示的竞争解释 | 最有价值的现有证据 |
|---|---|---|
| 人重新出现后断成新 ID | 曾有低分框被过滤；原轨迹释放；两者都合法但打分失败。三类损失对应检测、生命周期、关联三个位置。 | 对所有重现事件逐层给分母：有可匹配检测 → 正确旧身份仍在 → 正确边可同时分配 → 真正选中。保留其他、不可标注与被截尾的数量。[ByteTrack](https://arxiv.org/abs/2110.06864) · [MOTIP](https://arxiv.org/html/2403.16848v2) |
| 两框交叉时错误上升 | IoU 高可能来自视角投影；被挡者的可见中心可能漂移；外观表征也可能混入邻人。双人场景里两框互相的 IoU 完全相同。 | 比较可见/完整框、分开后的运动残差和真候选相对邻人的分差。可见性若只有预测代理，要标明其可靠性和适用数据。[PersonPath22](https://amazon-science.github.io/tracking-dataset/personpath22.html) · [OA-SORT](https://arxiv.org/abs/2603.06034) |
| 运动离线误差降低，闭环 AssA 没有提升 | 预测更靠近真框，但最强竞争者仍胜出；也可能根本没有合法真候选。 | 以全部真实缺口为分母，分报候选覆盖、有候选时 Top-1、无条件重连率及误接原本正确目标数。有限固定延迟和使用未来帧需单列。[DiffMOT](https://diffmot.github.io/) · [SUSHI](https://openaccess.thecvf.com/content/CVPR2023/html/Cetintas_Unifying_Short_and_Long-Term_Tracking_With_Graph_Hierarchies_CVPR_2023_paper.html) |
| 总分上涨但原因不清 | 检测器升级、加入 val、分数标尺变化，或小部分视频贡献了绝大多数收益。 | 对齐帧、检测器谱系、追踪预训练、阈值校准数据、选模规则和时间预算；并列完整序列聚合、逐视频差及全部种子。以同状态回放解释机制，以独立闭环判断系统收益。[MOTIP2 消融](https://arxiv.org/html/2610.10391v1) · [项目报告规范](../experiment_reporting.md) |

**取舍。** 在当前记忆、恢复、生成运动三条讨论之外，优先保留的科学问题是**部分遮挡时，可见区域的变化在多大程度上破坏了位置证据或身份证据**。这个问题能用 PersonPath22 的标注区分解释，有 OA-SORT 和 FDTA 等已有方法作为强对照；仅有整框 IoU 时仍有不可识别之处。另一条有明确适用条件的问题是身份生命周期：只有当正确旧身份在重现时已大量丢失，延长或学习存活策略才有投入理由，且须同时计算误接他人的代价。两者均为文献推导出的研究机会，现有证据不足以启动实验。

**当前交接动作。** S16 回传后先按原协议裁决，再用已有输出判断主要损失发生在哪一层。如果只收到总体指标，先索取已有逐视频指标、合法候选或轨迹导出。项目层面保留三种不同结论：公开系统分数说明外部竞争水平；校准同骨干的配对增量说明项目改动带来的效果；GT 离线诊断说明在哪类事件中可能存在机制。达到开发门后，再按原计划做 13/37/73 和完整基准确认。[S16 协议](../../manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261201.yaml) · [当前交接](../a2a/LATEST.md)

## 七、检索范围与复核边界

本报告采用定向主题综述。检索日期为 2026-12-01，重点覆盖 2020–2026 年及早期指标、训练暴露偏差的奠基文献。以 “multi object tracking DanceTrack”“tracking association metrics HOTA” 检索，再沿 detector/association、occlusion、memory、graph、identity prediction、motion diffusion、benchmark split 和 test submission 等词组合核查。优先使用原作者论文、会议论文集、作者项目、基准维护者公告及 TrackEval 实现。选入标准是能回答一个方法机制、提供一个可区分的标注维度或明确一条可比性条件。未穷尽所有论文、商业跟踪器或动态榜单，公开数值没有做独立模型复现。

多库检索工具出现接口错误，检索覆盖不能当作系统综述的完整记录。数据拆分、SportsMOT 参赛规则、DanceTrack 迁移公告与 MOTChallenge 原站归档状态按官方页面核对。公开测试成绩取固定论文版本，可能与后续模型或榜单条目不同；未登录测试服务、实际提交预测或下载额外数据。项目数值由 Git 中已有导出读取。上文合成算例已核对固定版评测代码。报告用于研究端决策，尚未经过作者逐条人工审稿。


## 八、2026-12-07 增补：衔接 S20/S21 后的架构级候选汇总（方案 X / Y / Z）

结合本报告（2026-12-01）梳理的“干预位置→对照规则”与后续 **S16 B2（DiT/FM 离线探针）、S19（R50-DETR+MOTIP 6 轮收敛）及 S20（洁净 `YOLOX-X + OC-SORT`）** 的实证教训，在 **S21 站稳洁净检测底座后**，研究端为 **S22** 凝练出三条超越“仅微调后端匹配规则”的架构级候选主线（完整 2025–2026 文献对照、代码链接与细节展开见 [S22 架构级创新调研](s22_arch_e2e_vit_dit_survey_20261207.md)）。

### 1. 三条候选主线的统一对照与选型矩阵

| 候选主线 | 核心结构改造与借鉴前沿 | 针对的实证痛点 | 依本报告原则必设的对照组与机理证据 | 6 卡（`1,2,3,4,6,7`）调度模式 |
|---|---|---|---|---|
| **方案 X（优先推荐）：强检测骨干 + `ViT/Adapter` 局部遮挡可见性解耦与端到端/图关联头** | 依托 S21 `YOLOX-X`（或升级 `DEIMv2-DINOv3`）提供高召回框与视觉特征；借鉴 **`FDTA`（SA/TA/IA 特征适配器）** + **`OA-SORT`（可见中心偏移）** + **`DINOv2/DINOv3` 局部 patch token**（或训练期 `SAM2` 掩码/伪遮挡蒸馏），学习局部可见权重、全身中心偏移 `(dx, dy)` 与去遮挡实例嵌入，配合非对称更新与跨帧图/端到端 ID 头 | 直击 S20 **`70.56%` 高交叠互换** 与 S11 **`63.1%` 真目标缺检误抓邻框**（替代 S11 误拒写 `42%` 的 `G1–G4` 硬门控） | ① 同洁净检测流上比对 `OC-SORT + Byte` 及洁净学习关联基线（如去泄漏版 `CAMELTrack`）；② 分步消融：`+可见中心偏移` vs `+遮挡局部 token/特征解耦`；③ 用 **`PersonPath22`（visible/full box）** 直接检验可见性预测精度；④ 跨场景复验 **`SportsMOT`** | **混用最优**：全骨干放开或强对比学习用 **6 卡同步 DDP**；冻结主干训轻量适配器、多超参消融与 `13/37/73` 多种子切换为 **6 卡异步并发** |
| **方案 Y（现代全 Transformer 路线）：`DEIM / DEIMv2（DINOv3 ViT）` + 解耦端到端 ID/轨迹解码器** | 借鉴 **`DEIM` / `DEIMv2`**（Dense O2O + MAL，集成 `DINOv3` 与 Spatial Tuning Adapter `STA`）替代慢收敛的 `R50-DETR`；耦合 **`MOTIP2`（BMVC 2026）** 空间先验与 **`LA-MOTR`（SOTD+SGLA）/ `MATR`** 检测-关联解耦解码 | 同时解决 S17/S19 `R50-DETR` 检测底盘偏弱（`DetA ~ 64–67`）与传统端到端检测/关联目标互相干扰问题 | ① 严格同骨干消融（关闭/开启解耦适配器与空间先验，参照 `MOTIP2` 表 1 口径）；② 同 `train32 -> dev8` 零泄漏对照下必须显著超越 `S19 M_BASE_CLEAN (48.421)` 与洁净 strong TbD；③ `DanceTrack val/test` + `SportsMOT` | 训练主期用 **6 卡同步 DDP**（控分辨率与局部冻结以约束在 `60–120 GPUh` 内）；多种子与跨基准评测转 **6 卡异步并发** |
| **方案 Z（慎选生成式路线）：`1–2 步 Consistency / DiT` 群组交互轨迹重锚定** | 借鉴 **`DiffMOT`（D2MP）** 与 **`ConsistencyTrack`**，用 1–2 步 Consistency / Shortcut Flow 替代多步采样，输入融合**视觉/上下文交互拓扑**而非裸点坐标 | 主攻 S20 **`89.07%` 断链后切换** 与舞蹈长尾非线性转身重构 | ① 必须以同架构/同参数的**确定性交互 Transformer + 恒速/卡尔曼对照**为直接对手（严防重演 P1 输恒速与 S16 B2 仅 `+1.2%` 且 `IoU` 微降）；② 严格考核端到端推理延迟与自然闭环 `AssA` 净增益 | 小模型/多超参消融与多种子采用 **6 卡异步并发**；若联训大视觉上下文骨干则用 **6 卡同步 DDP** |

### 2. 衔接 S21 回传的收口约束

1. **所有方案均严禁再出现检测/划分泄漏**：必须建立在 S21 锁定的 `motion_train32` 洁净检测/权重基准之上，任何对比不得引用含 `train40` 的旧缓存当作同口径对手；物理 GPU `0` 与 `5` 永久禁用。
2. **先立强对照、两轮止损、再扩权威基准**：`S22` 在固定洁净检测流或新骨干上选定 **方案 X / Y / Z 其中一条**，最多给 **1–2 轮** `dev8` 闭环过门验证；一旦在强对比线上稳定胜出，立刻冻结超参扩至 **`13/37/73` 三种子 + `DanceTrack val/test` + `SportsMOT`**（若走方案 X，同步补 **`PersonPath22`** 可见性真值机理实验）。
