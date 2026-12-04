# S17 train32 检测底座

已完成 Stage A–E，判定 `FOUNDATION_GATE_NOT_MET`。DetA 55.893 → 67.219（+11.326 个百分点），逐视频胜出 8/8，距预定绝对门槛 72.000 差 4.781 个百分点。[服务器交接](../../../docs/a2a/S17_CLEAN_DETR_FOUNDATION_SERVER_RETURN_20261204.md)

| 条件 | DetA | DetRe | DetPr | LocA | TP | FP | FN | ms/帧 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DETR_COCO_INIT | 55.893 | 66.192 | 72.150 | 84.667 | 60,665 | 13,737 | 20,434 | 34.530 |
| DETR_TRAIN32_CLEAN | 67.219 | 75.243 | 80.736 | 86.938 | 68,899 | 6,682 | 12,200 | 34.526 |

两条件各完成 dev8 的 8 段、7,565 帧。逐视频 DetA 差值中位数 +11.786，最小差值为 dancetrack0044（+5.606）。使用相同输入尺寸和上游分数阈值 0.30。TrackEval 在每帧独立匹配检测框，从 19 个 IoU 阈值的合并统计量计算检测指标，TP/FP/FN 使用 IoU 0.50。延迟是物理 GPU1 上的同步前向时间。历史 S16 DetA 63.938 来自闭环跟踪，列作背景参照。固定上游评估路径无 COCO AP/AP50。[总体](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [分层](diagnostics.json)

在物理 GPU 1、2、3、4、6、7 上锁定并完成 20 个 epoch、57,060 个优化步、684,720 帧次曝光（含 DDP 补齐）。Stage A–C 记账 46.056 GPUh。首次短测因 DDP 端口退出，未产生优化步。末轮权重 CPU 重载逐项相等。接手人从固定门槛、单 seed 和反复使用的 dev8 的证据边界出发审定后续任务。[配置与谱系](run_manifest.json) · [曲线](learning_curves.csv) · [自检](checks.json)

拥挤三段的 DetA 从 49.603 升至 57.544，其余五段从 64.434 升至 82.407。拥挤三段贡献末轮 84.9% 的 FN 和 86.7% 的 FP（IoU 0.50），是接手时优先核对的现有证据。权重仍为候选底座，S18 未启动。[分层统计](diagnostics.json) · [完整性审计](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)
