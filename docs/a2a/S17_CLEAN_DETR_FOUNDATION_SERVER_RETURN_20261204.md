# S17 洁净检测底座 · 服务器交接

2026-12-04 02:27（北京时间）完成 Stage A–E 并停止。**底座门未通过。** train32 微调使 dev8 DetA 从 55.893 提高到 67.219，增加 11.326 个百分点，8 段均有提升。末轮结果距绝对门槛 72.000 仍差 4.781 个百分点。[冻结协议](../../manifests/protocols/s17_clean_detr_foundation_20261203.yaml) · [权威报告](../../reports/baselines/s17_clean_detr_foundation_20261203/README.md)

## 执行与权重

- 项目起点为 `1575ec3`，MOTIP 为 `ffc0e905`。采用原生 `ONLY_DETR=True` 单帧微调配方，COCO-only 初始化，seed 13。train32 的 32 段、34,231 帧和 dev8 的 8 段、7,565 帧在序列名与解析路径上无重叠。已复用的 dev8 仅用于末轮固定读数。
- Stage A 的 10 步短测和 100 步测速通过后，按阶梯锁定上游默认 20 epoch。首个短测在固定端口修复前退出，零优化步，保留原记录。Stage B 完成 57,060 步、684,720 帧次曝光（含补齐），342,360 条逐 rank 记录均有限。对末轮 checkpoint 完成 SHA-256 和 CPU 张量重载核验。
- 训练使用物理 GPU 1、2、3、4、6、7，两次评测仅用 GPU1。GPU0、GPU5 全程排除，前后检查无新增 GPU 内核错误。首个短测至 Stage E 共 7.840 小时、46.056 GPUh，数据盘产物约 1.89 GiB。[运行谱系与消耗](../../reports/baselines/s17_clean_detr_foundation_20261203/run_manifest.json)

末轮产物为数据盘 `runs/s17_clean_detr_foundation_20261203/attempts/s17_b_train32_v1/epoch20.pth`，SHA-256 为 `8438540dd343d09a0dc54a2fe5764bea9a13283fcff7942499cef2f73d74cd6e`。权重作为 S17 的候选底座归档。[产物索引](../../reports/baselines/s17_clean_detr_foundation_20261203/artifacts.json)

## 数值门与剩余瓶颈

| 冻结条件 | 实测 | 判定 |
|---|---:|---|
| DetA 相对 COCO 起点提高 ≥8.000 点 | +11.326 | 通过 |
| DetA ≥72.000 | 67.219 | 未通过 |
| 逐视频 DetA 胜出 ≥7/8 | 8/8 | 通过 |
| train32 与 dev8 零重叠 | 序列与解析路径均无交集 | 通过 |

同一推理尺寸和固定分数阈值 0.30 下，两臂各前向一次。DetRe 从 66.192 升至 75.243，DetPr 从 72.150 升至 80.736，GPU1 同步前向均约 34.53 ms/帧。IoU 0.50 的 FP 减少 7,055，FN 减少 8,234。拥挤三段 DetA 为 49.603 → 57.544，其余五段为 64.434 → 82.407。拥挤三段仍占末轮 10,361/12,200 次 FN 和 5,795/6,682 次 FP，`0044` 的末轮 DetA 最低，为 49.943。[总体](../../reports/baselines/s17_clean_detr_foundation_20261203/aggregate_metrics.csv) · [逐视频](../../reports/baselines/s17_clean_detr_foundation_20261203/per_sequence_metrics.csv) · [分层](../../reports/baselines/s17_clean_detr_foundation_20261203/diagnostics.json)

本轮以独立帧的 TrackEval 匹配汇总检测表现，S16 的 63.938 来自闭环跟踪，匹配口径不同。固定上游评估路径没有 COCO AP/AP50。本轮完成的是单 seed 的检测底座比较。

## 复核与下一步

从现有服务器源结果复核两行总体、十六行逐视频、阈值统计、资源账本、运行前后硬件证据和当时的源码快照。同模型家族暂定审计为 `WARN`，限制涉及单 seed、既有 dev8、S16 口径差异及运行时依赖快照缺失。核对结果未触发训练或评测重跑。[校验](../../reports/baselines/s17_clean_detr_foundation_20261203/checks.json) · [完整性审计](../../reports/baselines/s17_clean_detr_foundation_20261203/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/baselines/s17_clean_detr_foundation_20261203/CLAIMS_FROM_RESULTS.md)

接手时先审阅拥挤三段的现有召回和误检分布，确认该权重仅作候选基线归档。当前停在 Stage E，未启动 S18 或额外实验，工作树未提交、未推送。
