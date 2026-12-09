# S27 完整性与工程审计 (`EXPERIMENT_AUDIT`)

- **Run ID**: `s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209`
- **Audit Mode & Verdict**: **`WARN` (Workspace / Deterministic Reconciliation)** — reconciled from on-disk receipts, source snapshots, guard logs, and `scripts/verify_s27_report.py`. As recorded in [checks.json](checks.json), both `fresh_agent_integrity_and_claim_review` and `independent_reproduction` are `NOT_RUN`; this audit does not fabricate an independent cross-agent rerun.
- **Git Anchor**: `4b5ce88745a9c57789f096f2e5b93d4d6e746bfb` (`4b5ce88`), paired with [source_change_record.json](source_change_record.json) and frozen per-stage locks (`runtime_lock.json`, `part1_calibration_resolution_lock.json`).

## 1. 硬件隔离、复用校验与可追踪修订

| Audit Item | Verdict | Observed Evidence |
| --- | --- | --- |
| GPU safety (`0` / `5` exclusion) | PASS | `30/30` guarded attempts in [run_manifest.json](run_manifest.json) reached `COMPLETED` on UUID-bound physical GPUs `(1,2,3,4,6,7)` with exact `logical_to_physical` mapping; `0` attempts touched physical GPU `0` or quarantined GPU `5`; zero kernel GPU errors reported. |
| Frozen S26 reuse & split isolation | PASS | Reused S26 `train40 YOLOX-X` weights, `65` PAFPN caches (`train40` `41,796` / `val25` `25,508` frames), and `seed 13` checkpoints/scores verified by SHA-256 (`preflight_v3.json`). `test35` (`35` seqs, `38,551` frames) had zero GT access (`gt_read: false`); `SportsMOT` untouched. |
| Authorized protocol amendment `v2` | PASS | Official `test35` frame count updated `38,448 -> 38,551` before any S27 CUDA results (`changed_before_s27_cuda: true`, [amendment_v2.json](amendment_v2.json)). |
| Report reconciliation & `test35` ZIPs | PASS | `scripts/verify_s27_report.py` passed (`exact fullprecision metrics`, `8×25=200` completed + `2×25=50` explicit `NOT_RUN` rows, `7` `test35` ZIPs / `35` seqs / `38,551` frames / `47,000,781` B, `916` pre-audit artifact hashes). |
| Total compute & disk | PASS | `1.487082` wall hours / `5.295701` GPU hours (`<= 7.0h / 35.0 GPUh` target), `7.265 GiB` added across `RUN` + `submissions/s27` (`<< 25.0 GiB` cap). |

## 2. 必须披露的审计限制与偏差 (`WARN` 依据)

1. **复用 `seed 13` 与新增 `seed 37/73` 标定代理存在策略差异（核心披露）**
   - 如 [part1_calibration_resolution_lock.json](part1_calibration_resolution_lock.json) 与 [diagnostics.json](diagnostics.json) 所锁定：S26 复用的 `B1_PAFPN_RT_s13` 与 `B2_PAFPN_RT_s13` 保留其原始 S26 **非严格发射代理**标定结果（均选 `[0.4, 0.35, 0.3]`）；而 S27 新增的 `seed 37/73` 在任何新标定或 `val25` 评测运行前显式锁定改用 **`STRICT_HIGH_EMIT` 代理**（`B1_s37=[0.55, 0.35, 0.3]`，`B2_s37=[0.4, 0.35, 0.3]`，`B1_s73=[0.4, 0.35, 0.3]`，`B2_s73=[0.55, 0.35, 0.3]`）。
   - **正式评测口径一致**：三组种子全部 `val25` 与 `test35` 正式推理均严格使用 `STRICT_HIGH_EMIT`，但标定搜索阶段的代理与新旧种子不完全同源，分析主张时须对照 `seed 37/73` 敏感性。
2. **Part 1 GPU 1 测速边界继承自 S26 `seed 13`**
   - [efficiency_frontier.csv](efficiency_frontier.csv) 中 `B1_PAFPN_RT`（`19.641135 FPS`, `0.755 GiB`）与 `B2_PAFPN_RT`（`19.397015 FPS`, `0.755 GiB`）复用 S26 `seed 13` 物理 GPU 1 实测记录，未对 `seed 37/73` 权重分别重测；`B0_KALMAN_MATCHED` 为本轮新增实测（`21.669825 FPS`, `0.723 GiB`）。三者均为同步 `batch=1` 计算耗时（不含磁盘 JPEG 解码）。
3. **`val25` 多次暴露与 `test35` 缺少线上真值分数**
   - `val25` 在 `G1/S16/S23/S24/S25/S26` 均被评测过，S27 3 种子用于检验多种子可重复性而非独立新数据集验证。
   - `test35` 七份提交包状态均为 `READY_NOT_SUBMITTED`，当前无官方线上 HOTA/AssA/IDF1 分数。
4. **`MOTIP v2` 停于 Stage A 100 步 CE 门槛，无法定位长训上限**
   - [stage_a_gate.json](stage_a_gate.json) 证实等参（`18,628,672` vs `18,909,569`，差 `1.508%`）、`130` 个共享张量一致初始化、全模块非零有限梯度及 `200` 帧物理前缀全部通过；但 100 步末 20 步平均身份 CE 分别为 `3.974651`（`BASE_V2`）与 `3.973358`（`OUR_V2`），未达 `< 1.20` 门禁，按协议终止（[stage_d_omission.json](stage_d_omission.json)）。
5. **独立闭环案例非同状态因果证据**
   - [cases.jsonl](cases.jsonl) 与 `evidence/` 包含 `seed 37/73` 各 `9` 例（共 `18` 例）GT 帧切换差异，全部属于**独立闭环 rollout** 下的事件共现描述（`score_and_legal_mask_evidence: NOT_RECORDED`），不能直接解释为单帧决策因果机制。
