# S30 v2 · `SAM 2.1` 像素级可见性蒸馏与教师-学生闭环报告

状态 `COMPLETED_STAGE_E`。SportsMOT 主张1=False（排球 Δ vs Y2=[-0.15496015548706055, -0.7091403007507324, -1.0975062847137451]），DanceTrack 主张2=NOT_MET（3种子均值 HOTA=59.121, GPU1 FPS=[19.27, 19.27, 19.25]），机理对齐={'volleyball_lower_l1': True, 'overall_higher_auroc': True}，test35 触发=False。

复用 S30 v1 隔离 `/media/imc/data/mot-data/envs/sam2`（`Python 3.11.15 / torch 2.5.1+cu121 / sam2.1_hiera_small.pt`），落实 `area_grid` 局部整数裁剪积分与 `offload_state_to_cpu=False` 两项零语义提速，联合提取门 `4.5h`；物理 GPU `0/5` 与原 MOT 环境全程未触碰。

## 3 种子汇总 (`COMBINED_SEQ` / 分层)

| 范围 | 条件 | HOTA mean±std | AssA mean±std | IDF1 mean±std | IDSW mean |
| --- | --- | --- | --- | --- | --- |
| dance_val | B1_PAFPN_RT | 57.064 ± 0.115 | 40.758 ± 0.279 | 56.880 ± 0.346 | 2319.0 |
| dance_val | B2_PAFPN_RT_SAM2_DISTILL | 59.121 ± 0.141 | 43.737 ± 0.266 | 59.109 ± 0.532 | 2211.0 |
| dance_val | B2_PAFPN_RT_Y2 | 59.607 ± 0.583 | 44.345 ± 0.901 | 59.716 ± 1.029 | 2104.7 |
| sports_val | B1_PAFPN_RT | 58.171 ± 0.445 | 49.198 ± 0.535 | 58.974 ± 0.322 | 1899.7 |
| sports_val | B2_PAFPN_RT_SAM2_DISTILL | 58.944 ± 0.293 | 48.801 ± 0.891 | 58.903 ± 0.562 | 2080.3 |
| sports_val | B2_PAFPN_RT_Y2 | 59.575 ± 0.500 | 51.708 ± 0.872 | 60.667 ± 0.678 | 1725.7 |
| sports_val_basketball | B1_PAFPN_RT | 55.982 ± 1.358 | 45.770 ± 1.394 | 55.910 ± 1.135 | 601.3 |
| sports_val_basketball | B2_PAFPN_RT_SAM2_DISTILL | 59.145 ± 0.402 | 47.873 ± 0.714 | 58.367 ± 0.566 | 619.3 |
| sports_val_basketball | B2_PAFPN_RT_Y2 | 59.256 ± 1.048 | 51.073 ± 0.957 | 60.161 ± 1.218 | 477.3 |
| sports_val_football | B1_PAFPN_RT | 54.747 ± 0.290 | 45.177 ± 0.461 | 55.366 ± 0.386 | 967.7 |
| sports_val_football | B2_PAFPN_RT_SAM2_DISTILL | 54.147 ± 0.429 | 44.142 ± 0.716 | 54.207 ± 0.548 | 1030.7 |
| sports_val_football | B2_PAFPN_RT_Y2 | 55.194 ± 0.270 | 45.878 ± 0.460 | 55.702 ± 0.461 | 899.0 |
| sports_val_volleyball | B1_PAFPN_RT | 68.225 ± 0.302 | 62.821 ± 1.427 | 72.019 ± 0.614 | 330.7 |
| sports_val_volleyball | B2_PAFPN_RT_SAM2_DISTILL | 66.735 ± 0.608 | 58.325 ± 1.639 | 68.521 ± 0.668 | 430.3 |
| sports_val_volleyball | B2_PAFPN_RT_Y2 | 67.389 ± 0.247 | 62.603 ± 1.730 | 70.485 ± 0.644 | 349.3 |

```json
{
  "at": "2026-12-10T20:40:48.390819+08:00",
  "claim1_pass": false,
  "claim1_gates": {
    "volleyball_mean_delta_vs_y2_ge_080": false,
    "volleyball_3of3_positive_vs_y2": false,
    "volleyball_mean_vs_b1_ge_minus015": false,
    "overall_3of3_positive_vs_b1": true,
    "overall_mean_vs_y2_ge_030": false
  },
  "volleyball_delta_y2": [
    -0.15496015548706055,
    -0.7091403007507324,
    -1.0975062847137451
  ],
  "volleyball_delta_b1": [
    -0.4394829273223877,
    -1.9980788230895996,
    -2.0332157611846924
  ],
  "sports_overall_delta_b1": [
    0.7208526134490967,
    0.4752814769744873,
    1.1209189891815186
  ],
  "sports_overall_delta_y2": [
    -0.6750106811523438,
    -0.2638816833496094,
    -0.9559214115142822
  ],
  "dance_hota": [
    59.18984413146973,
    58.95805358886719,
    59.2137336730957
  ],
  "dance_delta_b1": [
    2.2524118423461914,
    1.7954051494598389,
    2.1232008934020996
  ],
  "dance_mean_hota": 59.120543797810875,
  "dance_mean_delta_b1": 2.0570059617360434,
  "gpu1_fps": [
    19.26868284647673,
    19.266606332660636,
    19.24752593391206
  ],
  "speed_pass": true,
  "claim2": "NOT_MET",
  "claim3_gates": {
    "volleyball_lower_l1": true,
    "overall_higher_auroc": true
  },
  "test35_packaging_trigger": false,
  "independent_reproduction": false,
  "next": "STOP_STAGE_E; research-side review only; no rescue tuning"
}
```

[总体精度](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [种子汇总](seed_summary.csv) · [曲线](learning_curves.csv) · [效率](efficiency_frontier.csv) · [检查](checks.json) · [工件](artifacts.json) · [实验审计](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)

独立只读审阅已完成：`EXPERIMENT_AUDIT.md` = **`PASS`**（暂定，`independent_reproduction: NOT_RUN`），`CLAIMS_FROM_RESULTS.md` = **机理对齐成立（`L1 0.4626 -> 0.1142`、`AUROC 0.6676 -> 0.9605`），闭环跟踪主张不成立（`Claim 1 = FAIL`、`Claim 2 = NOT_MET`、`test35` 触发=False），正式决策 `NO_PROMOTION / STOP_ROUTE`**；零 GT 在线 `TEACHER_YOLOX_SAM2_REF` 全 25 段实测 `30.346 HOTA / 11.665 AssA / 83,115 IDSW @ 1.642 FPS / 5.114 GiB`。

限制：SAM2输出是模型伪参照，不是人工像素GT，不能称为已证明教师上界。 SportsMOT采用CROSS_TRACKING_DETECTOR_TRANSFER。Dance val25及Sports val45均有历史暴露，零本轮val调参。 teacher GT prompts include full training-video chunks; student loss excludes calibration tails, but teacher prompt/image processing may cross those training-tail boundaries. S27 reused Dance seed13 retains historical S26 non-strict calibration; new SAM2 and seeds37/73 use STRICT_HIGH_EMIT. efficiency_frontier.csv 中学生组 GPU 1 测速不含磁盘解码而 Teacher 含实时双环境 IPC 与解码。`independent_reproduction` 仍为 `NOT_RUN`。

数据盘原始产物 `/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_v2_20261210`。无自动 `commit/push` 或 CodaBench 上传。
