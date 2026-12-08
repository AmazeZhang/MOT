# S23 实验完整性审计

2026-12-08。独立上下文的 GPT-6.2-Sol ultra 同家族暂定裁决为 **`WARN`**。dev8 配对确认通过，val25 完整门因原生 B0 的高交叠切换条件失败，LONG 依协议停在 dev8。本次审计读取归档并复算指标，未重放训练、在线轨迹或 TrackEval。[结构化审计](EXPERIMENT_AUDIT.json) · [检查](checks.json)

| 检查 | 状态 | 证据 |
| --- | --- | --- |
| A. GT 与因果边界 | PASS | 33 段 dev8 与 val25 的 GT 哈希一致。关联模型训练和标定在 train32 使用标注；提取和在线跟踪只读图像或缓存，GT 在闭环完成后进入正式评分。验证 16 个正式首段前缀及 Stage A 三段工程前缀记录。[跟踪](../../../scripts/s23_track.py#L209) · [评分](../../../scripts/export_s23.py#L74) |
| B. 评分口径 | PASS | 正式 TrackEval 比例换算为 0–100 点，计数保留整数。train32 标定的匹配 IDF1 用 GT 加预测的分母，属于几何匹配代理。[正式指标](../../../scripts/run_s15_motip.py#L681) · [标定](../../../scripts/s23_track.py#L273) |
| C. 源结果与覆盖 | PASS | 20 个汇总、296 个逐段记录中共 2,844 个导出字段与其源定位一致。另核对 2,844 个 TrackEval 原始明细字段及 CLEAR 计数。12 个 dev8 条件中四组复用原有档案。16 份新评测均链接准确权重与 train32 标定，八组新训练 299,148 个有限步、168 档标定。[指标](aggregate_metrics.csv) · [运行清单](run_manifest.json) |
| D. 实际执行 | PASS | TrackEval 和 CLEAR 错因处理实际运行于新 dev8 八组与 val25 八组。三种子汇总、两类晋级门和 2×2 消融均能对账。[控制器](../../../scripts/s23_pipeline.py#L293) · [消融](ablation_decomposition.csv) |
| E. 范围、对照和来源 | WARN | G1 与 S16 已经全量评测 val25，S23 的前置审计在产生新结果以前披露。Stage A 在首个 val 视频做无 GT 工程核验，Stage D 做一次正式评分。冻结文档误把 `dancetrack0001` 写成 dev8，工程核验保留该 train32 视频并补实际 dev8 首段。第 13 种子复用发现轮。三种子共用视频，新增两对模型分别按 train32 标定，整组效应包含外观权重差。标定尾部排除于关联拟合，早期 S21 检测器的监督仍覆盖整个 train32。[披露](../../../scripts/s23_assets.py#L174) · [标定](calibration.csv) |
| F. 评测分类 | PASS | 正式跟踪及 CLEAR 离线诊断使用真实标注。标定匹配、前缀验收与独立闭环案例分别是代理、工程证明和描述性观察。高交叠计数基于同帧其他 GT 框 IoU ≥0.30，绝对次数受匹配覆盖影响。B0 归档输出含轨迹，缺少候选分数与同状态关联证据。[CLEAR](../../../scripts/run_s16_b1.py#L329) · [案例](cases.jsonl) |

运行前锁定的 val25 实现对三类对照均要求高交叠 IDSW 减少。若按附表只比较配对学习 B1，五项配对检查全过。对原生 B0，B2 高交叠切换增加 187、总切换增加 341.7，完整门唯一失败项为高交叠切换。18/25 段胜出以每段三种子配对 HOTA 均值差大于零计算。[逐项裁决](diagnostics.json)

Git 提交 `1620117` 早于首轮尝试，锁定源码与正式执行可对账。一次 PyAV 兼容修复及受影响的六个首次作业都仍有归档，62 个成功 GPU 作业都用规定 UUID。总消耗 3.310 墙钟小时、9.719 GPUh、16.663 GiB。运行锁关联评测树、源码哈希和命令，缺少不可变的完整 Python 包清单。预训练权重沿用 S22b 已核实的官方 ImageNet-1K 配方与 SHA-256，仍缺图像级重复清单。[运行清单](run_manifest.json) · [证据索引](artifacts.json)
