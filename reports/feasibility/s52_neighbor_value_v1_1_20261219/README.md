# S52 v1 邻框取值与跨策略复核

- **执行状态:** `COMPLETED` · **停止阶段:** `R` · **停止原因:** Completed planned execution
- **授权与覆盖:** D(`dev8`) 授权=`True`; F(`val25` confirm) 授权=`False` · 总体 `40/70` · 逐视频 `626/1376` · 拟合 `12` 次 · 累计 `7.903 GPUh` / `120.6 min`
- **科学裁决:** D=`{'reference': 'HYBRID', 'passed': False}` · P=`{'PLAIN': True, 'HYBRID': True}` · F=`NOT_RUN / GATE_STOP`

[运行清单](run_manifest.json) · [核验](checks.json) · [冻结门](evidence/gates.csv) · [总体指标](aggregate_metrics.csv) · [逐视频指标](per_sequence_metrics.csv) · [训练曲线](learning_curves.csv) · [配对摘要](evidence/paired_summary.csv) · [诊断](diagnostics.json) · [案例](cases.jsonl)

## 核心摘要

- `D` `V_OUT_minus_BASE` (PLAIN/AUTO): ΔHOTA=`+0.364`, ΔAssA=`+0.430`, ΔIDF1=`-0.520`, ΔIDSW=`+3.00`, 逐段胜/平/负=`5/0/3`
- `D` `V_OUT_minus_BASE` (HYBRID/AUTO): ΔHOTA=`-1.353`, ΔAssA=`-1.771`, ΔIDF1=`-0.035`, ΔIDSW=`-33.00`, 逐段胜/平/负=`2/0/6`
- `P` `BASE_minus_K0` (PLAIN/AUTO): ΔHOTA=`+2.103`, ΔAssA=`+2.960`, ΔIDF1=`+2.517`, ΔIDSW=`-138.67`, 逐段胜/平/负=`18/0/7`
- `P` `BASE_minus_K0` (HYBRID/AUTO): ΔHOTA=`+0.991`, ΔAssA=`+1.528`, ΔIDF1=`+1.245`, ΔIDSW=`-4.00`, 逐段胜/平/负=`14/0/11`

## 实测速度 (dancetrack0012, GPU 1, batch=1, 不含图像解码)

- `BASE_HYBRID`: `17.49 FPS` (det `43.99 ms` + roi `1.85 ms` + assoc `11.32 ms`), peak VRAM `774.0 MiB`
- `BASE_PLAIN`: `17.85 FPS` (det `43.91 ms` + roi `1.88 ms` + assoc `10.23 ms`), peak VRAM `774.0 MiB`
- `V_OUT_HYBRID`: `17.35 FPS` (det `44.06 ms` + roi `1.86 ms` + assoc `11.73 ms`), peak VRAM `774.0 MiB`
- `V_OUT_PLAIN`: `17.63 FPS` (det `44.11 ms` + roi `1.87 ms` + assoc `10.76 ms`), peak VRAM `774.0 MiB`

## 完整性说明

本轮严格遵守物理 GPU 1/2/3/4/6/7 白名单与分阶段 GT 隔离；`dev8` 与 `val25` 均已复用开发，无未见过独立盲测或 `test35` 评测。
