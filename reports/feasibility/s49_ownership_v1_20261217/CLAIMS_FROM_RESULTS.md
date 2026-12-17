# 主张边界

冻结裁决为 `STOP`。ROBUST 的 HOTA 为 63.76736，较历史 S4 增加 0.05696 点，AssA 下降 0.02570 点，IDSW 增加 75 次，逐段 HOTA 胜 3/8。对四个历史参照的 HOTA 增量均低于 1.50 点。 [全精度判门](evidence/gates.csv)

ROBUST 在 8/8 段出现预设的分歧写入，且写入槽位后来实际参与空间读取。相对 JOINT、SELF、MATCH 的 HOTA 分别为 −0.28324、−1.99777、−1.47837 点，三组比较的 AssA 和 IDF1 增量也全部低于门槛。写后读取证据成立，冻结的关联增益假设未获支持。 [逐轮写入证据](evidence/ownership_by_rollout.csv) · [完整病例](cases.jsonl)

SELF 在新臂中 HOTA 数值最高，较历史 S4 增加 2.05473 点，IDSW 同时增加 70 次。这是预设对照的描述性观察，本轮以 ROBUST 判门。所有分数来自复用的单种子 `motion_dev8`。历史检测器训练包含这八段，SAM 训练重叠未知，`REF_MK3` 使用 60 帧前视。 [全精度差值](evidence/score_deltas.csv) · [协议](../../../manifests/protocols/s49_ownership_v1_20261217.yaml)

同族只读完整性审阅为 `WARN`。单独无额外锚同组复读未执行，严格工程验收标为 `INCOMPLETE`。案例支持检查写入、读取和分配变化的时间关系，单次写入的身份因果归因仍缺证据。 [审阅](EXPERIMENT_AUDIT.md) · [病例上下文](evidence/case_context.jsonl)
