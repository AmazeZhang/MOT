# S15 · MOTIP 双候选分支与共同历史证据

规范：[实验报告规范](../../../docs/experiment_reporting.md) · 协议：[protocol_snapshot.yaml](protocol_snapshot.yaml) · 状态：**COMPLETED** · 科学决定：**STOP_CURRENT_METHOD**。

## 一页结论

- 本轮冻结官方 MOTIP 权重，0 个新增可训练参数、0 次优化器更新；在 train32 选择父配置后，仅执行一次 dev8 四组闭环。全部 GPU 工作显式使用物理 GPU1（`CUDA_VISIBLE_DEVICES=1`，逻辑 `cuda:0`），GPU0 未参与。
- train32 六组父配置按完整精度 AssA→HOTA 选择 `Hungarian@0.3`（AssA `83.151895`，HOTA `87.327576`）。资源门发现 47 个事件、45 个可评分，7 个三规则不全一致，因此按协议开放 dev8。
- MIX 在 dev8 达 HOTA **72.152436**、AssA **61.393893**、IDF1 **75.554738**，绝对底线通过；但与 PREFIX 的 8/8 轨迹逐字节相同，HOTA/AssA 增量均为 `0`，IDF1 比最强指标对照 SELF 低 `-0.051938` 点。MIX 对 NATIVE 的逐视频 HOTA 为 `2/6/0` 胜/平/负，对 PREFIX 为 `0/8/0`，未过相对增量或 5/8 视频门。
- MIX 同状态 26 个事件中，11 个有稳定互异 pre2 GT 锚，6 个在决胜帧双方可标注；这 6 个事件 A/B 最终映射均相同，故相对 SELF 与 PREFIX 的新增正确、错误、净收益均为 `0/0/0`，机制门失败。
- 200 帧同步端到端中位数：NATIVE `10.787s`，MIX `14.175s`，倍率 `1.314x`，通过 `≤1.5x` 成本门。全部成功 GPU 阶段墙钟求和下界 `1.853` GPUh（未含部分计时器外前置构建，非精确毛卡时），数据盘当前约 `589.5` MiB。
- 完整性审计：**WARN (fresh same-family provisional)**。该开发证据复用 DanceTrack train，官方权重存在训练重叠；仅一个继承 checkpoint、推理 seed13，不支持泛化、独立确认或“首次”主张。并按审计要求披露工程限制：`active_pair_limit_frames` 计数未递增、`forced-A fallback` 参数会被规则覆盖（本次唯一 `no_legal_b` 事件仍选 `A` 未影响结果）、A/B 出生词槽为隐式共序、及运行时未同步保存未跟踪源码哈希。

## 设计与可比较性

- 冻结协议随 Git `a8fac67` 下发；运行前没有另存独立时间戳文件，限制已披露。执行源、dirty patch、第三方 SHA、权重和环境见 `runtime_lock.json`。
- train32 为 32 段/34,231 帧，dev8 为 8 段/7,565 帧。所有条件共享完全相同的 FP32 DETR 检测、框、类别和原始 query embedding；分支读同帧同检测索引。
- 在线触发、A/B 推进、SELF/PREFIX/MIX 评分与提交从不读取 GT。GT 仅用于 train32 的官方父配置选择、dev8 输出后的 TrackEval，以及 MIX 同状态离线机制标注。
- PREFIX 在任何事件枚举结果产生前修正为评分 B 当帧实际选择的映射；校准结果当时已知，但没有分支事件或 dev8 结果。未在 dev8 后改阈值、触发或裁决规则。

## dev8 官方 TrackEval（0–100 分）

| 条件 | HOTA | AssA | IDF1 | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| NATIVE | 71.618688 | 60.535204 | 75.231450 | 692 | 2147 | 1243 |
| SELF | 72.106850 | 61.366814 | 75.606676 | 691 | 2147 | 1243 |
| PREFIX | 72.152436 | 61.393893 | 75.554738 | 695 | 2142 | 1245 |
| MIX | 72.152436 | 61.393893 | 75.554738 | 695 | 2142 | 1245 |

完整精度总体与逐视频值见 `aggregate_metrics.csv`、`per_sequence_metrics.csv`。MIX 绝对指标明显超过历史 CAMEL 参考不构成 S15 贡献；科学比较必须是同 MOTIP 骨干的 NATIVE/SELF/PREFIX。

## 解释、限制与决定

已观察到普通 SELF 相对 NATIVE 提高 `+0.488162` HOTA，而 PREFIX/MIX 提高 `+0.533748`；但 MIX 没有超过 PREFIX，且输出完全相同。因而数据只支持“冻结 MOTIP 上有限宽双分支可改变少数开发视频”，不支持“共同历史证据补足普通分支评分”这一增量主张。

按协议 C/D 任一失败即结束当前实现：不自动训练 seed13/37/73，不跑官方 val/test 或 SportsMOT，不在已查看 dev8 上微调规则。若未来继续 Route C，应换一个有独立可检验增量的假设，而不是重扫 MIX 权重。

## 验证与交接

- 工程门：0027 前 200 帧原生/关闭包装器 1,673 行逐行一致；合成状态机 15/15；纯逻辑测试 7/7。
- 指标：10 行总体、224 行逐视频；raw evaluator summary 精确导出，官方 detailed CSV 的文本舍入最大差见 `checks.json`。MIX/PREFIX 8/8 tracker bytes 相同。
- 案例：改善 `0`、误伤 `0`、无变化 `3`，按固定事件 SHA 顺序，见 `cases.jsonl` 与 `evidence/`。
- 大型 tracker、缓存、事件与官方 evaluator 结果留在 `/media/imc/data/mot-data/runs/s15_motip_branch_evidence_v1`，Git 只保存小型报告、配置、证据和哈希。
- 下一步：停止 S15 当前实现；由研究端基于审计和 `CLAIMS_FROM_RESULTS.md` 决定新的、非同规则微调的研究问题。
