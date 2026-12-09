# S28 · 冻结 PAFPN + 轨迹列对齐 `YOLOX-VDA-MOTIP v2` 报告

执行状态 `COMPLETED` · 决策 **`CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`**。零检测重训，完全复用 S26 冻结 `train40 YOLOX-X 800×1440` 与 65 段 `PAFPN 7×7×256` 缓存；GPU `0/5` 零触碰。

## 1. Stage A（1-epoch 收敛与 OnlineV2 一致性门禁）

- `YOLOX_MOTIP_BASE_V2`: last20 final CE=`0.2147` (<1.00), top-1=`93.68%` (>=75%), Epoch-1 suffix `matched_idf1_proxy=81.981` (>=40.0), 200f prefix=`PASS`, gate=`True`
- `YOLOX_VDA_MOTIP_OUR_V2`: last20 final CE=`0.1847` (<1.00), top-1=`95.42%` (>=75%), Epoch-1 suffix `matched_idf1_proxy=79.784` (>=40.0), 200f prefix=`PASS`, gate=`True`

## 2. Stage C 官方 `val25` 闭环指标与 GPU 1 实测效率

| 条件 | id_th | nb_th | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | FPS (GPU1) | VRAM (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| YOLOX_MOTIP_BASE_V2 | 0.10 | 0.65 | 58.969 | 43.318 | 80.541 | 58.615 | 89.694 | 3264 | 16.95 | 0.824 |
| YOLOX_VDA_MOTIP_OUR_V2 | 0.10 | 0.55 | 56.106 | 39.546 | 79.892 | 55.627 | 89.168 | 4104 | 16.53 | 0.825 |

- 配对差值 (`OUR_V2 - BASE_V2`): **HOTA `-2.862`**, **AssA `-3.772`**, IDF1 `-2.988`, IDSW `+840`；对比 S27 `B2_PAFPN_RT` 3 种子均值 (`59.607`): **`-3.501 HOTA`**。
- 逐段对比 (`OUR_V2 - BASE_V2` 胜/平/负): `7/0/18`，中位数 `-2.934`。
- 晋级门 (`HOTA>=64.0`, `+1.5 HOTA`, `+2.0 AssA`, `FPS>=15.0`): `{'our_v2_min_hota': False, 'our_minus_base_hota': False, 'our_minus_base_assa': False, 'min_end_to_end_fps_gpu1': True}` -> **`CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`**。

资源合计 `4.019h / 15.229 GPUh`，新增磁盘 `0.325 GiB`。

[总体精度](aggregate_metrics.csv) · [逐段指标](per_sequence_metrics.csv) · [效率分解](efficiency_frontier.csv) · [学习曲线](learning_curves.csv) · [裁决详情](decision.json) · [工件清单](artifacts.json)
