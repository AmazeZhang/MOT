# S21 洁净 YOLOX-X 底座第二轮与原版 OC-SORT 标定

北京时间 2026-12-07 18:40:12 完成并停在 Stage E。MOT17 初始化组训练 16 轮，COCO 延长组训练 24 轮。冻结裁决为 **`FOUNDATION_GATE_MET`**。两组均在 0.30 过门，按检测门选定 **MOT17 初始化组**，并完成该组 train32 检测缓存。S22 等待研究端另行立项。

| 条件 | 阈值 | 总体 DetA | 拥挤三段 DetA | 0.30 逐段胜过 S17 |
|---|---:|---:|---:|---:|
| YOLOX_MOT17CH_TRAIN32_CLEAN | 0.30 | 76.493 | 69.974 | 7/8 |
| YOLOX_MOT17CH_TRAIN32_CLEAN | 0.45 | 76.439 | 69.838 | 7/8 |
| YOLOX_MOT17CH_TRAIN32_CLEAN | 0.60 | 75.711 | 68.665 | 7/8 |
| YOLOX_COCO_EXT24_CLEAN | 0.30 | 75.261 | 68.167 | 7/8 |
| YOLOX_COCO_EXT24_CLEAN | 0.45 | 75.381 | 68.107 | 7/8 |
| YOLOX_COCO_EXT24_CLEAN | 0.60 | 74.742 | 66.939 | 7/8 |

绝对门使用同一个 0.30 或 0.60 阈值同时达到总体 75.0 与拥挤三段 66.0，0.30 逐段比较至少胜出 6/8。0.45 只参与报告和固定跟踪对照。各检测臂只在 dev8 推理一次，三种跟踪配置各自独立重放同一个缓存。[冻结协议](protocol_snapshot.yaml) · [完整精度](aggregate_metrics.csv)

| 检测流与分配 | HOTA | AssA | IDF1 | IDSW |
|---|---:|---:|---:|---:|
| YOLOX_MOT17CH_TRAIN32_CLEAN / OCSORT_060_NOBYTE | 41.710 | 25.060 | 40.351 | 968 |
| YOLOX_MOT17CH_TRAIN32_CLEAN / OCSORT_060_USEBYTE | 43.168 | 25.915 | 41.708 | 1127 |
| YOLOX_MOT17CH_TRAIN32_CLEAN / OCSORT_045_NOBYTE | 42.245 | 25.063 | 40.882 | 1044 |
| YOLOX_COCO_EXT24_CLEAN / OCSORT_060_NOBYTE | 42.425 | 26.087 | 41.771 | 1008 |
| YOLOX_COCO_EXT24_CLEAN / OCSORT_060_USEBYTE | 43.556 | 26.896 | 43.574 | 1255 |
| YOLOX_COCO_EXT24_CLEAN / OCSORT_045_NOBYTE | 42.243 | 25.421 | 41.401 | 1132 |

同阈值开启 Byte 后，MOT17 初始化组和 COCO 延长组的 HOTA 分别增加 1.458 和 1.131 点，身份切换增加 159 和 247 次。COCO 延长组的 Byte@0.60 为六组中总体 HOTA 最高，MOT17 初始化组的同策略在拥挤三段 HOTA 更高。检测底座的冻结排序按总体检测 DetA。CLEAR 标签描述同一缓存上各自闭环的事件，尚无同状态匹配归因。[分层指标](diagnostics.json) · [证据边界](CLAIMS_FROM_RESULTS.md)

总墙钟 6.962 小时，记账 34.032 GPUh，均在目标内。七次 GPU 作业的映射和前后检查均通过，未记录新增 GPU 内核错误。条件性 train32 缓存为 32 段、34,231 帧、269,354 条检测记录，已核对逐段哈希与覆盖。比较限于训练 seed 13 和复用的 dev8，两臂同时改变初始化与训练日程。[运行谱系](run_manifest.json) · [完整性审计](EXPERIMENT_AUDIT.md) · [历史参照](historical_comparison.csv)
