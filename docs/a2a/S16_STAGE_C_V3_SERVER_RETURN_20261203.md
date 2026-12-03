# S16 Stage C v3 服务器交接

本轮以 `290bf1b` 上的冻结协议为任务入口，2026-12-03 17:51（北京时间）结束于 Stage E。两臂训练、各一次完整 dev8 闭环评测和报告导出均已完成。五项数值达标，完整性复核发现训练上下文执行偏差，晋级暂缓。[冻结协议](../../manifests/protocols/s16_c_runtime_v3_20261202.yaml) · [权威报告](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md)

## 已验证的训练范围

两臂从相同 COCO-only DETR 初始化开始，使用 DanceTrack `motion_train32` 的 32 段训练 3 个 epoch，seed 为 13。两臂都沿用 30 帧 clip 中 4 帧参与 DETR 反向传播的上游配置。训练仅在物理 GPU 1、2、3、4、6、7 上执行，逐次核对了 PCI、UUID 与占用，退出检查未发现新增 GPU 硬件错误。

| 条件 | 权威训练 ID | 优化步 / 全局 clip 曝光 | 可训练参数 | 训练 GPUh |
|---|---|---:|---:|---:|
| `M_BASE_CLEAN` | `s16_c_base_train_v1` | 16,653 / 99,918 | 58,919,264 | 50.197 |
| `M_OUR_TIER1` | `s16_c_tier1_train_v1` | 16,653 / 99,918 | 59,116,721 | 53.979 |

两臂的共享参数初始 SHA-256 相同。关闭新增项的输出比对、未来帧扰动和推理端标注隔离测试通过。最终 20 步短测覆盖两个条件的全部 rank，Tier 1 的新模块有非零有限梯度，InfoNCE 与遮挡监督在真实训练样本中触发。正式训练全部 199,836 条 rank-step 记录连续，所记录的 loss 和两组梯度范数均有限。短测预估为 19.017 墙钟小时和 111.670 GPUh，低于 22 小时和 132 GPUh 门。

## 评测谱系与产物定位

采用每臂第 3 个 epoch 的固定 checkpoint 在 dev8 做一次闭环评测，共 8 段、7,565 帧，两臂均使用 `object-max@0.20`。baseline 的 `s16_c_base_dev8_v1` 在读取 checkpoint 时触发 PyTorch 兼容性错误，零推理帧，前后检查无新增 GPU 错误。兼容性修复只涉及加载，保留了权重、数据、阈值与评测政策。恢复后两个 checkpoint 均在 CPU 上通过哈希和逐字节重载核验。恢复计划指定 `s16_c_base_dev8_v2` 和 `s16_c_tier1_dev8_v1`。

原始权重、逐 rank 日志和轨迹位于服务器 `/media/imc/data/mot-data/runs/s16_motip_trainable_memory_and_dit_probe_20261201/`，其中 `stage_c_v3/runtime_lock.json` 记录短测、配置和源文件哈希，`stage_c_v3/source_snapshot/` 保存正式训练源码。恢复命令与修订记录在 `stage_c_v3/eval_compatibility_retry_v1/plan.json`。 [当前状态](LATEST.md)

## 正式读数

| 条件 | HOTA | AssA | IDF1 | IDSW |
|---|---:|---:|---:|---:|
| `M_BASE_CLEAN` | 41.553 | 27.381 | 42.438 | 5,090 |
| `M_OUR_TIER1` | 43.537 | 30.055 | 45.043 | 3,201 |
| 整包差值 | +1.984 | +2.674 | +2.604 | −1,889 |

官方 TrackEval `COMBINED_SEQ`。比例项为 0–100 分，差值为百分点。HOTA 胜出 5/8 段。拥挤三段 IDSW 从 4,341 降至 2,652（−38.91%），其中缺口后分配到新出现 ID 的切换从 353 降至 308。`0012`、`0020` 和 `0024` 的 HOTA 下降，整体 FP 增加 602、FN 减少 175。两臂的批外端到端评测均包含图像读取、检测、跟踪和写出，平均耗时 56.80 → 60.26 ms/帧。[总体指标](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/aggregate_metrics.csv) · [逐序列指标](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/per_sequence_metrics.csv) · [离线诊断](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/diagnostics.json)

Stage C 记录的总耗用为 105.0935 GPUh，包含六卡短测与保留失败尝试、两次训练和评测。数据盘训练目录约 4.1 GiB。环境为 Python 3.12.2、PyTorch 2.2.2（CUDA build 12.1）、torchvision 0.17.2、Accelerate 0.31.0、SciPy 1.14.1；上游 MOTIP 为 `ffc0e905ac196a603027eca8d18fb0dff48c8bcc`。[配置、账本和门槛](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/run_manifest.json)

## 复核与交接

训练实现沿用原生 MOTIP 的 GT 匹配构建历史槽位。虽然记忆所读框、外观和分数来自检测器，槽位分配与历史有效掩码仍由训练标注决定。短测验证了固定槽位下的时间掩码和在线推理的 GT 隔离，遗漏对训练槽位来源的校核。当前查询还包含协议未明确规定的运动距离加权记忆混合。完整性复核对协议执行给出 `FAIL`，该裁决为同模型家族暂定复核。[完整性审计](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/EXPERIMENT_AUDIT.md)

两行总体与十六行逐序列的 162 个字段逐一匹配官方全精度导出，并回查 TrackEval 原始明细。以现有训练和评测产物核对覆盖、已执行取舍以及失败谱系，未复跑训练或评测。证据保留为 seed 13、复用 dev8 上已执行整包的观察结果。历史 `T2_TH040` 使用不同检测与关联链路，另列参照。[校验](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/checks.json) · [主张边界](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/CLAIMS_FROM_RESULTS.md)

接手人的第一步是审定训练输入偏差及既有产物的可复用范围，再决定 Route A 候选归因计划。服务器停在 Stage E，未开展归因、多种子或更大范围评测。交接文件留在工作树，未提交或推送。[Route A 候选计划](../research/route_a_history_conflict_handoff_20261201.md)
