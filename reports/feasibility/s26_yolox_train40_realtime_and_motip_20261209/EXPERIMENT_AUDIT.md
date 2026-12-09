# S26 完整性与工程审计 (`EXPERIMENT_AUDIT`)

- **Run ID**: `s26_yolox_train40_realtime_and_motip_20261209`
- **Audit Mode**: Deterministic / Workspace Reconciliation (`hands_off_independent_reproduction: NOT_RUN`)
- **GPU Safety**: Allowed `[1, 2, 3, 4, 6, 7]`, Forbidden `[0, 5]`, `forbidden_gpu_touched=False`
- **Data Isolation**: `train40` (`40` seqs, `41,796` frames) disjoint from `val25` (`25` seqs, `25,508` frames) and `test35`; `test35` & `SportsMOT` untouched.
- **Compute & Storage**: `5.580h` wall / `26.346 GPUh`, `14.799 GiB` disk.
- **Checks Ledger**: [checks.json](checks.json)
