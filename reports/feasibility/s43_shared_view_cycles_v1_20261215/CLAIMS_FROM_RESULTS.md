# S43 Round 1 Claims-From-Results Audit (`s43_shared_view_cycles_v1_20261215`)

- **Attempt & Lineage:** `attempt_003_stage_a_pass_eng_stop_support` (after two Stage A engineering failures: `attempt_001_failed_stage_a` due to empty `[16,30]` block gap in `synth_big`, and `attempt_002_failed_stage_a` due to `NameError: DATA` in `scripts/s43_stage_a.py:406`).
- **Status & Frozen Decision:** `STOPPED` (`STAGE_A_ONLY`) -> **`STOP_SUPPORT`** (Stage A engineering `PASS`; Stage A `train32` `WITNESS` opportunity gate `FAIL`; Stages B/C/D `NOT_RUN`).
- **Scope & Compute:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0.0 GPUh`, `gpu_probed = false`, GPU `0`/`5` untouched); `111.205s` Stage A wall time, `max_rss_mib = 1141.312`, `run_disk_bytes = 132,637,755`; `0` learned parameters, `0` optimizer steps, `0` training exposures; `seed = 73` (engineering/unit-test determinism only).
- **Independent Reproduction Claimed:** `false` (executed from dirty workspace at commit `62290e6394cc76e014d8536f1524e16ec34800f3`; `evidence/git_dirty.diff` is `0` bytes because S43 scripts `scripts/s43_{common,export,features,graph,mk3,solver,stage_a}.py` are untracked and hashed individually in `evidence/source_hashes.json`).
- **Authoritative Sources Audited on Disk:**
  - `docs/a2a/S43_SHARED_VIEW_CYCLES_TASK.md` (`sha256: 6f3b8bb5406e9c5d5bd90b7b49045d6c5f74cf722fe6c5fd35eabf96864ad069`)
  - `manifests/protocols/s43_shared_view_cycles_v1_20261215.yaml` (`sha256: c802abd9e2d61e36628885a52979340f93c1e1e67d77527b84ecb1d9859482fc`)
  - `reports/feasibility/s43_shared_view_cycles_v1_20261215/` (`README.md`, `run_manifest.json`, `checks.json`, `findings.json`, `diagnostics.json`, `cases.json`, `omissions.json`, `artifacts.json`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `evidence/{attempts.json,dev8_graph_stats.json,git_dirty.diff,source_hashes.json,stage_a_lock.json,stage_a_summary.json,train32_graph_stats.json}`)

---

## 1. Strictly Supported Claims (Verified on Disk)

Only Stage A provenance/engineering verification, the blind MK3 `15`-frame candidate graph census (`train32` and `dev8`), and the `train32` GT `WITNESS` opportunity test are supported by the audited artifacts.

### 1.1 Stage A Engineering Verification (`PASS`)
- **Provenance & Asset Locks (`provenance_and_asset_locks = PASS`):**
  - Verified SHA-256 locks for protocol, task, split manifest (`dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`), cycle contract fixture (`20b6740fae4b9ad7dc846f6bd2ee561110c8ec971e55056c97e4db5c83427c47`), S42 locks (`b0c3b4a2981783f9fa30213eb733685ff4bcf84888cd1506d1dec092405950d8`, `9a3d884ecff41c2c86...`), S40 `clamped_alpha = 0.9076528040395438`, `MOTIP TrackEval` (`ffc0e905ac196a603027eca8d18fb0dff48c8bcc`), and local `dinov2_vitb14_reg` (`86,583,552` parameters, `346,393,545` B, `sha256: 73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71`) with CPU hub load check.
  - Frame index counts match `seqinfo` across all `32` `motion_train32` (`34,231` frames) and `8` `motion_dev8` (`7,565` frames) sequences (`evidence/stage_a_lock.json`).
- **Exact `dev8` MK3 Byte Parity (`dev8_mk3_byte_parity = PASS`):**
  - Replayed MK3 on `motion_dev8` matches S42-004 locked MK3 `8/8` prediction text files bit-for-bit (`byte_identical = true` for all `8` files, summing to **`78,531`** rows: `dancetrack0012` `12,390`, `0020` `18,419`, `0024` `4,525`, `0033` `6,069`, `0037` `8,250`, `0044` `13,735`, `0053` `5,961`, `0086` `9,182`; `evidence/stage_a_lock.json`).
- **Solver & Brute-Force Contract Verification (`solver_7fixtures_300random_bf = PASS`):**
  - All `7` fixtures in `s43_cycle_contract_v1.json` and `300` random DP vs. exhaustive `3^(2k)` brute-force tests (`k = 2, 3, 4` x `100` trials, `seed = 73`), tie-breaking, and `COUNT` knapsack DP passed (`evidence/stage_a_summary.json`).
- **Rendering, Bijection & Prefix-Truncation Verification (`render_mask_shift_and_graph_tests = PASS`):**
  - `224x112` `RAW/BOX/MASK/SHIFT` rendering checks passed (`n_inside_test = 17,484`, `n_erased_test = 6,256`, `shift_erased_equal = true`, `empty_mask_shift_identical = true`, `zero_vec_counted = true`, `motion_exact_zero_ticks = true`).
  - Graph/propagation checks passed (`bijective_swap_restore = true`, `oversized_gt8_skipped = true`, `k3_k4_orientations_canonical = true`), and `dancetrack0012` achieved `81`-block `MOTION` causal prefix-truncation parity (`dt0012_motion_truncation_blocks_checked = 81`).
- **CSV Export Parity (`train32_csv_export_matches_source = PASS`):**
  - `aggregate_metrics.csv` (`2` `train32` rows + `14` `NOT_RUN` `dev8` placeholder rows) and `per_sequence_metrics.csv` (`64` rows = `32` `BASE` + `32` `WITNESS`) match source JSONs with `max_abs_diff = 0.000e+00 < 1e-9` (`checks.json`).

### 1.2 Blind Candidate Graph Census (Prior to Any GT)
Constructed deterministically from frozen MK3 `15`-frame non-overlapping blocks (`>=3` rows per adjacent block, half-open box `IoU >= 0.10`, simple directed cycles `k in {2,3,4}`, `>8`-vertex connected components skipped), sealed (`blind_graph_locks` SHA-256 recorded in `evidence/stage_a_lock.json`) before any `train32` GT access:

| Scope | Seqs | Frames | Total Blocks | Total Cuts | Cuts w/ Candidates | Eligible Comps (`<=8`) | Skipped Comps (`>8`) | Skipped Vertices (`>8`) | Candidate Cycles (`k=2 / 3 / 4`, Total) | Unique Nodes (`Crop Rows`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `motion_train32` | 32 | 34,231 | 2,303 | 2,271 | 2,025 | 3,444 | 250 | 3,252 | `11,151 / 6,464 / 6,410` (**24,025**) | 13,392 (40,176) |
| `motion_dev8` | 8 | 7,565 | 509 | 501 | 347 | 629 | 188 | 2,206 | `2,961 / 2,872 / 4,138` (**9,971**) | 2,974 (8,922) |

### 1.3 `train32` GT `WITNESS` Opportunity Test (`TrackEval COMBINED_SEQ`, `34,231` Frames)
Evaluated strictly on `motion_train32` inside an isolated CPU process after blind graph locking (`WITNESS`: GT matched-count dot product / `(rows_i * rows_j)` in ticks, `tau = 0`; `46` chosen cycles / `95` moved vertices):

| Condition | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BASE` (frozen MK3) | 81.272388 | 90.401530 | 73.091614 | 83.240683 | 95.816392 | 1,027 | 3,313 | 6,865 | 1,769 |
| `WITNESS` (GT diag) | 82.483053 | 90.271378 | 75.391787 | 84.925673 | 95.808178 | 1,063 | 3,306 | 6,858 | 1,768 |
| **Delta (`WITNESS - BASE`)** | **+1.210666** | -0.130153 | **+2.300173** | +1.684990 | -0.008214 | **+36** | -7 | -7 | -1 |

- **Frozen Stage A Opportunity Gate (`stage_a_opportunity_gate = FAIL` -> `STOP_SUPPORT`):**
  - `WITNESS - BASE HOTA >= +2.00`: **`+1.210666`** -> **`FAIL`**
  - `WITNESS - BASE AssA >= +3.00`: **`+2.300173`** -> **`FAIL`**
  - Strict per-sequence HOTA wins on `train32` `>= 8/32`: **`12/32`** (`12` improved, `6` worsened, `14` unchanged) -> **`PASS`**
- **Collateral Damage & Per-Sequence Extremes (`cases.json`, `diagnostics.json`):**
  - Even with GT `WITNESS` matching on `train32`, `IDSW` increased by **`+36`** (`1,027 -> 1,063`), `DetA` dropped `-0.130153`, and `6/32` sequences regressed in HOTA.
  - **Top-3 improved sequences:** `dancetrack0049` (`+14.594454` HOTA, `+21.712124` AssA, `+15.125338` IDF1, `IDSW +3`), `dancetrack0068` (`+9.691429` HOTA, `+15.609372` AssA, `+8.793970` IDF1, `IDSW +7`), `dancetrack0055` (`+7.051533` HOTA, `+11.996871` AssA, `+7.852155` IDF1, `IDSW -2`).
  - **Top-3 worsened sequences:** `dancetrack0006` (`-3.730655` HOTA, `-3.871614` AssA, `-2.444519` IDF1, `IDSW +5`), `dancetrack0032` (`-2.455294` HOTA, `-2.050030` AssA, `-3.601441` IDF1, `IDSW +1`), `dancetrack0098` (`-2.131116` HOTA, `-2.981865` AssA, `-0.928326` IDF1, `IDSW -2`).

---

## 2. Unsupported / `NOT_RUN` Scope & Explicit Non-Claims

Under `STOP_SUPPORT`, execution terminated cleanly at Stage A. The following are **strictly unsupported / `NOT_RUN`**:

1. **NO impossibility proof for all MOT postprocessing:**
   - The Stage A `STOP_SUPPORT` result is strictly bounded to **`15`-frame non-overlapping block cuts** with **`>=3` row vertices per adjacent block**, half-open box **`IoU >= 0.10`**, connected component size **`<=8`**, and **`k in {2,3,4}` persistent-ID cycles** applied on top of **frozen MK3** (and assessed via the `tau = 0` `WITNESS` GT-overlap proxy, which is neither a deployable method nor a global upper bound). It does **not** prove impossibility for `>8`-vertex dense components, different block/window granularities, birth/death/tracklet-relinking/box-repair mechanisms, or upstream association changes.
2. **NO `DINOv2` visual feature extraction or method comparison:**
   - Stage B (`dinov2_vitb14_reg` `train32` crop smoke & extraction) was **`NOT_RUN`**. Zero visual embeddings (`RAW/BOX/MASK/SHIFT` patch means, `CLS`) or pairwise `SHARED` vs. `BASE`/`MOTION`/`PTR`/`RGB`/`CLS`/`RAW`/`BOX`/`MASK`/`MEAN`/`SYNC`/`SEP`/`SHAM`/`COUNT` comparisons exist.
3. **NO `train32` calibration (`48` arms):**
   - Stage C (`12` rules x `4` thresholds `{zero, p50, p90, p97}`, `1,568` planned per-video rows) was **`NOT_RUN`**. No scalar thresholds `tau` were fitted or selected.
4. **NO `dev8` evaluation (`14` arms):**
   - Stage D (`14` arms x `8` sequences = `112` planned per-video rows) was **`NOT_RUN`**. All `14` `motion_dev8` rows in `aggregate_metrics.csv` explicitly record `missing_reason = NOT_RUN_STAGE_A_STOP_SUPPORT`, and `dev8` GT was **never read**.
5. **NO GPU execution & NO learned training:**
   - **`0.0 GPUh`**, `gpu_probed = false`, `CUDA_VISIBLE_DEVICES=""` enforced throughout; physical GPUs `0` and `5` untouched; `0` trainable parameters / `0` optimizer steps / `0` sample exposures (no learning curves).

---

## 3. Answers to the Three Task Questions (Strictly at Stage A Resolution)

- **Q1 (How many modifiable components exist?):**
  - **Verified blind candidate counts:** On `motion_train32`, `2,025 / 2,271` cuts have candidates yielding **`3,444`** eligible `<=8`-vertex components and **`24,025`** candidate cycles (`2`-cycles: `11,151`; `3`-cycles: `6,464`; `4`-cycles: `6,410`; `13,392` participating nodes / `40,176` crop rows), while **`250`** components (`3,252` vertices) were skipped for exceeding `8` vertices. On `motion_dev8`, `347 / 501` cuts have candidates yielding **`629`** eligible `<=8`-vertex components and **`9,971`** candidate cycles (`2`-cycles: `2,961`; `3`-cycles: `2,872`; `4`-cycles: `4,138`; `2,974` participating nodes / `8,922` crop rows), while **`188`** components (`2,206` vertices) were skipped for `>8` vertices.
  - **`NOT_RUN` portions of Q1:** Same-view degeneracy counts (`RAW`/`BOX`/`MASK`/`SHIFT`) and GT posterior same-graph net-gain comparisons of `SHARED` vs. `BASE`, `MEAN`, and `COUNT` were `NOT_RUN` because Stage B/D never executed. (Per-video and per-cycle-length cut breakdowns are recorded at split aggregate level in `diagnostics.json` rather than per-sequence candidate tables.)
- **Q2 (Does gain come from view sharing vs. fewer edits?):**
  - **`NOT_RUN` due to `STOP_SUPPORT`.** Neither `SHARED` nor `COUNT`, `MEAN`, `SYNC`, `SEP`, `SHAM`, or single-view arms were extracted, calibrated, or evaluated (`cases.json: dev8_same_graph_cases = []`).
- **Q3 (Can official closed-loop pass the 8-part gate on `dev8`?):**
  - **Stopped cleanly at Stage A (`STOP_SUPPORT`); zero `dev8` evaluation performed.** `train32` `WITNESS` failed the Stage A opportunity gate (`+1.210666` HOTA `< +2.00`, `+2.300173` AssA `< +3.00`, despite `12/32 >= 8/32` strict sequence wins). Per protocol `s43_shared_view_cycles_v1_20261215`, Stages B, C, and D were skipped (`14` `dev8` aggregate rows and `112` `dev8` per-sequence rows `NOT_RUN`, `dev8` GT untouched), and Round 1 closes without launching GPU jobs or retuning cuts/thresholds.
