# S52 v1 邻框取值与跨策略复核

- **执行状态:** `FAILED` · **停止阶段:** `R` · **停止原因:** D stopped: Worker d_prof_BASE_PLAIN exited 1:
/home/imc/anaconda3/envs/mot-det/lib/python3.10/site-packages/torch/functional.py:539: UserWarning: torch.meshgrid: in an upcoming release, it will be required to pass the indexing argument. (Triggered internally at /pytorch/aten/src/ATen/native/TensorShape.cpp:3637.)
  return _VF.meshgrid(tensors, **kwargs)  # type: ignore[attr-defined]
Traceback (most recent call last):
  File "/home/imc/yzy/MOT/scripts/s52_worker.py", line 342, in <module>
    main()
  File "/home/imc/yzy/MOT/scripts/s52_worker.py", line 325, in main
    profile_group(
  File "/home/imc/anaconda3/envs/mot-det/lib/python3.10/site-packages/torch/utils/_contextlib.py", line 116, in decorate_context
    return func(*args, **kwargs)
  File "/home/imc/yzy/MOT/scripts/s52_online.py", line 397, in profile_group
    raise RuntimeError(f"Live detection mismatch vs S26 cache on {arm}/{policy} frame {f}")
RuntimeError: Live detection mismatch vs S26 cache on BASE/PLAIN frame 603
- **授权与覆盖:** D(`dev8`) 授权=`True`; F(`val25` confirm) 授权=`False` · 总体 `0/70` · 逐视频 `0/1376` · 拟合 `6` 次 · 累计 `6.242 GPUh` / `76.0 min`
- **科学裁决:** D=`NOT_RUN` · P=`NOT_RUN` · F=`NOT_RUN`

[运行清单](run_manifest.json) · [核验](checks.json) · [冻结门](evidence/gates.csv) · [总体指标](aggregate_metrics.csv) · [逐视频指标](per_sequence_metrics.csv) · [训练曲线](learning_curves.csv) · [配对摘要](evidence/paired_summary.csv) · [诊断](diagnostics.json) · [案例](cases.jsonl)

## 核心摘要


## 完整性说明

本轮严格遵守物理 GPU 1/2/3/4/6/7 白名单与分阶段 GT 隔离；`dev8` 与 `val25` 均已复用开发，无未见过独立盲测或 `test35` 评测。
