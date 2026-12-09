# S28 Experiment Integrity Record

- Status: `SELF_VERIFIED_WITH_CHECKS` (`independent_reproduction: NOT_RUN`).
- Guarded CUDA attempts verified: `13` (all restricted to physical GPUs `1,2,3,4,6,7`; GPUs `0,5` excluded; zero kernel Xid/PCIe errors).
- Split/GT boundaries: `train40` suffix holdout (`640` frames) verified `val25_read=False`; `val25` rollout and GPU 1 profiling verified `gt_read=False`; zero `test35` or `SportsMOT` access.
- Reproducibility & checks: `unit_check.json`, `stage_a_gate.json`, `runtime_lock.json`, checkpoint SHA256 exact CPU reload, `dancetrack0004` 200-frame physical truncation byte-prefix equivalence, and `verify_s28_report.py`.
