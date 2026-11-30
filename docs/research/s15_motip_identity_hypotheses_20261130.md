# Route C 调研与选题决定（2026-11-30）

**建议给一次闭环可行性实验，暂定为候选主线。** 把 MOTIP 的两个高分身份保留下来，本身具有很高的先例重合度。较有价值的问题是，交叉期间同一观测可以写进两套互斥的身份历史。下一帧解码时，两套历史都可能支持各自先前的猜测。能否利用不含争议写入的共同历史，辨别哪一支拥有独立的身份依据？只有在相同的 MOTIP 候选、算力和输出时刻下胜过普通多假设及仅用共同历史的对照，才值得将其发展为论文方法。

## 最近的先例与重合

| 一手来源 | 原作者已经做了什么 | 对本课题的约束 |
|---|---|---|
| [Kim 等，ICCV 2015，Multiple Hypothesis Tracking Revisited](https://openaccess.thecvf.com/content_iccv_2015/papers/Kim_Multiple_Hypothesis_Tracking_ICCV_2015_paper.pdf)，轨迹树、全局相容性及 §3.5 | 对一个观测保留多种关联；每个假设更新自己的外观模型，按跨帧分数与互斥约束选解，N-scan 剪枝 | 多分支、晚决定和每分支维护历史均为既有技术。比较时需固定公开输出的延迟及是否能回改历史 |
| [Kim 等，ECCV 2018，Neural Gating Using Bilinear LSTM](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Chanho_Kim_Multi-object_Tracking_with_ECCV_2018_paper.pdf)，proposal gating、scoring 与 memory update | 每条 surviving proposal 有独立的 LSTM 状态，用新观测和该状态给候选打分，处理遮挡与缺测 | **最接近的机制对照。** 把 LSTM 换成 ID decoder、把树宽限制为二，已有问题和核心机制仍然重合。须单独检验抵抗分支自我强化这项增量 |
| [Maksai 与 Fua，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Maksai_Eliminating_Exposure_Bias_and_Metric_Mismatch_in_Multiple_Object_Tracking_CVPR_2019_paper.pdf)，§3–4；[Tracklet Searching and Ranking](https://arxiv.org/abs/2003.02795) | 已有候选轨迹搜索、排序，以及用预测产生的历史训练评分器的研究 | 后续若训练可学习评分器，仅增加排序损失或加入错误历史，不足以支撑独立贡献 |
| [Gao 等，MOTIP，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Gao_Multiple_Object_Tracking_as_ID_Prediction_CVPR_2025_paper.pdf)，ID decoder、ID assignment 与 trajectory augmentation | 在历史轨迹及其 ID word 的条件下预测当前检测的身份或 newborn；训练已有轨迹扰动 | 单次解码已经有多个词的分数。真正影响后续判断的是给同一检测写入什么身份，以及选中的历史能否进入下一帧 |
| [MOTIP2，2026 预印本](https://arxiv.org/abs/2610.10391)，§3.2–3.4 | 从训练数据、损失和表示三个层面引入空间先验，包括近邻错配、空间 ID 损失与空间锚点 | 它直接处理近邻混淆；本提案检验固定权重下的历史依赖。跨体系公开分数只作背景。若主张可迁移至 MOTIP2，必须实际做同模型增量 |
| [FC-Track](https://arxiv.org/abs/2603.12758) 与 [本项目 S14](../s14_research_review_20261130.md) | 前者已有重叠后局部配对纠正，S14 在固定 CAMEL 轨迹上更改输出 ID | Route C 在歧义出现时分支，胜者的内部特征与 ID 配对进入下一次解码，可验证前向影响。若实现只交换输出标签，研究问题就退回 S14 |

**新颖性判断为高重合、窄差异、尚待验证。** 问题和场景均与神经 MHT 重合，分支状态和跨帧评分也有直接先例。本次核查的上述方法中，尚未确认与“用同一冻结 ID decoder 同时评估分支条件历史和屏蔽争议写入的共同历史，并在零输出延迟下选择后续 ID 状态”完全等价的实现。这是一个可证伪的差异，不能据有限检索宣称首次。共同历史与普通分支高度相关，两种分数的均值是决策规则，不能解释成独立似然相乘。相似服装下共同历史也可能缺乏信息；屏蔽近期帧可能丢失最重要的运动线索。

## 工程可行性与证据门槛

项目已验证官方模型在一段训练视频上的 200 帧推理。固定版本的 RuntimeTracker 先从 DETR 取框与 output embeddings，再构造 trajectory_features/boxes/id_labels/times/masks，经 trajectory_modeling 和 id_decoder 得 ID 分数，最后分配 newborn、更新词队列与内部轨迹。可在检测器之后复用完全相同的观测。DanceTrack YAML 的分配策略为 object-max，源码还支持 Hungarian；不能直接拿弱分配器当唯一基线。词表槽可复用，对外 ID 和内部词不是同一对象。[S01 验收](../../reports/feasibility/s01_visual_association_20261120/README.md) · [固定版本运行代码](https://github.com/MCG-NJU/MOTIP/blob/ffc0e905ac196a603027eca8d18fb0dff48c8bcc/models/runtime_tracker.py) · [DanceTrack 配置](https://github.com/MCG-NJU/MOTIP/blob/ffc0e905ac196a603027eca8d18fb0dff48c8bcc/configs/r50_deformable_detr_motip_dancetrack.yaml)

研究单位是完整视频，机制单位是一次有合法备选的身份歧义事件。S14 仅约 12% 的候选到达决策，单个事件贡献了全部 18 次错误观测。S15 因此同时记录正确映射能否进入候选、错误来自剪枝还是证据不足、原本正确的身份受多少损伤。官方 DanceTrack 权重可能已经见过 motion_dev8。即使本轮过门，也只支持投入一次规范的训练与确认，不支持毕业论文直接以本轮结果宣称泛化。

**论文主线的取舍。** 若双分支主要收益可由普通 MHT 或只看共同历史解释，结束这项创新主张。若同骨干增益和机制均过门，再做仅用指定训练数据的配对多 seed 训练、完整 DanceTrack val、冻结后 test；跨场景主张以 SportsMOT 同骨干复验为准。第一轮全量负结果也能补充 S14 的误差分析章节。详细条件见 [S15 任务](../a2a/S15_MOTIP_TASK.md)。

## 检索记录

2026-11-30 使用三类检索词：MOTIP identity prediction ambiguous trajectories、multiple hypothesis tracking pedestrian association、multi hypothesis tracking transformer identity branching；另查 branch-specific recurrent memory、tracklet ranking、MOTIP2 spatial priors。paper-search 本机 CLI 与说明中的 JSON 参数不一致，改用文本模式；多源索引存在失败。用作者论文、CVF/ECVA、arXiv 和官方固定版本代码交叉定位。提取并查阅了 MOTIP、MOTIP2、2015 MHT、2018 neural gating 四篇的方法文本，另以相关论文和项目证据核查边界。检索不穷尽专利、未公开稿件和所有同义术语。
