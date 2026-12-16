# S46 Independent Read-Only Experiment Audit (`s46_memory_interaction_v1_20261216`)

- **Audit Verdict:** `PASS_WITH_CAVEATS`
- **Audit Mode:** Strict read-only inspection and CPU-only (`CUDA_VISIBLE_DEVICES=""`) hash/CSV/JSON/label/gate/table recomputation against [`docs/a2a/S46_MEMORY_INTERACTION_TASK.md`](../../../docs/a2a/S46_MEMORY_INTERACTION_TASK.md), [`manifests/protocols/s46_memory_interaction_v1_20261216.yaml`](../../../manifests/protocols/s46_memory_interaction_v1_20261216.yaml), and [`docs/experiment_reporting.md`](../../../docs/experiment_reporting.md). Zero GPUs probed or used; zero files mutated.
- **Independent Reproduction:** `independent_reproduction: NOT_RUN` (verified persisted Stage A/B/C outputs, provenance locks, source scripts, logs, raw GT labels, and ran [`scripts/s46_recompute_from_table.py`](../../../scripts/s46_recompute_from_table.py) + independent CSV/JSON recomputations without re-executing Stage A/B SAM 2.1 GPU reads or re-running Stage C optimization from scratch).

---

## 1. Stage A CPU-Only Locks, Input Integrity & Blind Bundle (`PASS`)

- **CPU-Only Execution (`evidence/stage_a_summary.json`):** `scripts/s46_stage_a.py` enforces `CUDA_VISIBLE_DEVICES=""` and 4-thread BLAS before imports. `stage_a_summary.json` records `gpu_probed: false`, `gpu_hours: 0.0`, `gt_read: false`, `wall_seconds: 9.3298` (`<= 7200s`), `new_disk_gib: 0.019285` (`<= 1.0 GiB`), `max_rss_mib: 1189.8` (`<= 32 GiB`), and `decision: "PASS_TO_B"`.
- **6/6 Repository Locks & External Asset Hashes (`evidence/stage_a_lock.json`):** Independently re-verified on disk:
  - All `6/6` locked repository files (`s44_exchange_credit_v1_20261215/evidence/stage_a_lock.json`, `dancetrack_motion_train_dev_v1_20261112.yaml`, `s36_amodal_sam2_st_idc_mot_20261213/runtime_lock.json`, `s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json`, `scripts/s36_engine.py`, `scripts/s36_common.py`) match both raw disk SHA-256 and LF-normalized SHA-256 (`disk == lf == expected`).
  - `weights/sam2/sam2.1_hiera_large.pt`: `sha256 = 2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` (exact match).
  - `runs/s43_shared_view_cycles_v1_20261215/stage_a/train32_gt.npz`: `sha256 = d0b92a12117164370ca2f180124acbb6a225181613bf09a9bbc7a5285a8b8433` (exact match; hashed only in Stage A).
  - `s26_stage_b_v1/final.pth`: `sha256 = 72e3803d345f4b5ecb192cbc1b7bdee41c58bdd7ae63bfaa9b3f24a0a99693b2` (exact match).
- **S26/S36/`img1` Integrity (`32` Seqs, `34,231` Frames):** Independently re-verified across all `32` `motion_train` sequences: `seqinfo.ini` `seqLength` sum `== 34,231`, `img1/*.jpg` count and deterministic listing SHA-256 match `stage_a_lock.json`, and all `32` sequences' S26 (`summary.json`, `index.npz`, `boxes.bin`) and S36 (`cache/train40/<seq>.npz`) SHA-256 values match `s44_stage_a_lock["sequences_40"]`.
- **Stage A Offline Fixtures & Pre-Stage-B Blind Lock:** Re-ran `s46_events.run_stage_a_fixtures()` on CPU (`6/6` checks `passed: True`). Blind event bundle `/media/imc/data/mot-data/runs/s46_memory_interaction_v1_20261216/stage_a/train32_blind_events.pkl` (`5,901` distinct `(seq, t)` events across `32/32` videos, `11,802` queries, `5,700` `diff_candidate_events`, min fold events `1,265 >= 64`) was locked in `stage_a_lock.json` (`blind_bundle_sha256 = 0815a1a83dab17c5c9828c067ebee4e309f4a142b773b2e4b6959a7004ede31d`) at `2026-12-16T12:49:33.756937+08:00`, strictly preceding Stage B (`12:50:13+08:00`).

---

## 2. Stage B Allowed-UUID GPU Safety, No-Reuse Audit & Blind Feature Lock (`PASS`)

- **Targeted Allowed-UUID Preflight (`evidence/hardware_preflight.json`):** Executed at `2026-12-16T12:50:13.182175+08:00` via `nvidia-smi -i <uuid>`. `allowed_order` is `[1, 2, 3, 4, 6, 7]` and `forbidden_never_probed` is `[0, 5]`; `probed_by_uuid` contains only physical GPUs `1, 2, 3, 4, 6, 7`. Selected GPU `1` (`0000:35:00.0`, `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`, `memory_used_mib = 18`, `utilization_gpu = 0`, `compute_apps = []`) matches `attempt_stage_b.json` (`CUDA_VISIBLE_DEVICES = GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`) and `stage_b_blind_feature_lock.json` (`physical_gpu_index = 1`, `cuda_device_order = "PCI_BUS_ID"`, `logical_device = "cuda:0"`, `logical_cuda0_uuid = "GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e"`).
- **Zero `CHAIN` Memory Reuse in `GRID` & Zero `S0` Mutation (`scripts/s46_stage_b.py`, `scripts/s46_sam.py`, `evidence/first_event_audit.json`):**
  - Inspected `scripts/s46_stage_b.py` (lines 271–333) and `scripts/s46_sam.py` (lines 185–267): `CHAIN` calls `get_chain_mem` -> `chain_encode_at_r` (propagating `P(a_i)` from `s` to `r` without prompt and encoding at `r` with `is_mask_from_pts=False`), whereas `GRID` calls `get_grid_read(a_idx, pa_mem, b_idx, pb_mem, tag)` passing `fifo_slots={r: pb_mem}` where `pb_mem` comes exclusively from independent `prompt_box_birth(..., is_init_cond_frame=True, is_mask_from_pts=True)` at `r`. `read_memory_at_frame` constructs a fresh `TrackObj` per read and never mutates `S0`.
  - `evidence/first_event_audit.json` (`dancetrack0001`, `t=31`, `s=1`, `r=30`) records `verified_clean_s0_unmodified: true`, `verified_grid_no_chain_reuse: true`, `verified_bit_exact_prompt_parity: true`, and `16` trace steps (`4` `prompt_birth`, `4` `read_single_{s,r}`, `2` `chain_propagate_and_encode_at_r`, `2` `read_chain`, `4` `read_grid_{11,12,21,22}`).
- **Stage B Offline Fixtures & Blind Feature Lock:** Re-ran `s46_sam.run_stage_b_offline_fixtures()` on CPU (`passed: True`, `matrix_8743_I = 0.0`, `matrix_8347_I = 8.0`, `max_add_marginal_err = 1.776e-15`, `max_full_recon_err = 7.105e-15`, `small_box_fallback_verified: True`, `empty_mask_verified: True`). `stage_b_summary.json` records `wall_seconds: 1750.6813` (`0.4863 GPUh <= 3.0`), `peak_vram_gib: 2.1421` (`<= 18.0 GiB`), `12,403` backbone frames, `25,716` prompts, `13,376` chain propagations, `66,635` reads, `0` small-box fallbacks, `502` absent-object reads (`ell <= 0`). `stage_b_blind_feature_lock.json` locked `train32_blind_features.csv.gz` (`11,802` rows × `120` columns, `8,016,570` bytes, `sha256 = c079a1f914c531529704d8c90d9fc77779454d460c2a6542756da7ea37bb2211`, `gt_read: false`) at `2026-12-16T13:19:25.491099+08:00`, strictly before Stage C (`13:19:38.131396+08:00`).

---

## 3. Stage C GT Labeling, Fits, Table Recompute & Gate C (`PASS`)

- **GT Schema & Independent Label Recomputation (`train32_gt.npz`):** Verified `train32_gt.npz` contains `96` arrays (`32` seqs × `{__frames, __ids, __boxes}` with `float64` pixel `xyxy` coordinates). Re-ran `s46_fit.label_queries_from_gt` (framewise Hungarian `IoU >= 0.50` after solve) on `train32_blind_events.pkl` + `train32_gt.npz`: exact `11,802 / 11,802` query match on `y`, `gt_d`, `gt_a1`, `gt_a2`, `d_gt_unmatched`, and `d_gt_matched_outside_pair` vs `evidence/train32_queries_predictions.csv.gz` (`n_cls0 = 2,845`, `n_cls1 = 6,439`, `n_cls2 = 2,518`, `n_pos12 = 8,957`).
- **28 Fold Evaluations, 24 L-BFGS-B Fits & OOF Lock:** Re-ran `s46_fit.run_stage_c_fixtures()` on CPU (`passed: True`, `max_grad_fd_err = 1.208e-09`). Inspected `evidence/fold_fits_and_scalers.json.gz`: `28` fold evaluations across `7` arms (`PRIOR`, `BASE`, `DIRECT`, `ADD`, `PRODUCT`, `SHAM`, `FULL`) × `4` folds, and `24` learned L-BFGS-B fits (`6` arms × `4` folds), all with `success = True` and `final_grad_inf_norm <= 6.616426e-07 <= 1e-5`. `oof_predictions_lock.json` (`2026-12-16T13:19:52.249577+08:00`) froze `oof_predictions.npz` (`93fbf32b...`) and `fold_fits_and_scalers.json.gz` (`6371018c...`) strictly before `stage_c_summary.json` (`2026-12-16T13:19:54.455101+08:00`).
- **Independent Table Recomputation (`s46_recompute_from_table.py` & CSV Parity):**
  - Executed `CUDA_VISIBLE_DEVICES="" /media/imc/data/mot-data/envs/s01-motip/bin/python /home/imc/yzy/MOT/scripts/s46_recompute_from_table.py`: output `{"status": "PASS", "checked_queries": 11802, "max_prob_diff": 0.0, "max_nll_diff": 0.0}`.
  - Independently recomputed `aggregate_metrics.csv` (`7` rows), `per_fold_metrics.csv` (`28` rows), and `per_sequence_metrics.csv` (`224` rows = `7 × 32`) directly from `train32_queries_predictions.csv.gz`: `max_abs_diff = 0.000e+00`.
  - Verified `learning_curves.csv` (`3,073` rows covering all `24` fits with `nit + 1` points matching `final_objective` and `final_grad_inf_norm`), `cases.jsonl` (`33` lines = `3` true classes × `[3 corrected, 3 broken, 3 unchanged, 2 worst_loss_diff]` with partner records), and `run_manifest.json` scope/conditions/planned runs/omissions completeness.
- **Gate C Direct Recomputation (`4/6` -> `STOP_CURRENT_METHOD`):**
  - Best non-FULL arm `B* = DIRECT` (`mean_nll = 0.210544255964`; vs `ADD = 0.210867031865`, `SHAM = 0.210987803778`, `PRODUCT = 0.211189192089`, `BASE = 0.227536344497`, `PRIOR = 1.007017583147`). `FULL mean_nll = 0.207708539487`.
  - `G1` (`fold_support_ge_25_each_class`, min held-out count `= 550 >= 25` in fold 3 class 2): **PASS**
  - `G2` (`pooled_nll_reduction >= 0.010`): `0.210544255964 - 0.207708539487 = +0.002835716477` -> **FAIL**
  - `G3` (`fold_wins >= 3/4`): `4/4` folds strictly lower NLL -> **PASS**
  - `G4` (`video_wins > 50% nonempty`): `21/32` videos strictly lower NLL (`0` ties, `11` worse) -> **PASS**
  - `G5` (`pos12_top1_acc_gain >= 0.02`): `0.946857206654 - 0.945629116892 = +0.001228089762` -> **FAIL**
  - `G6` (`cls0_false_owner_rate_delta <= 0.005`): `0.105448154657 - 0.103690685413 = +0.001757469244` -> **PASS**
  - Result: **`4/6` -> `STOP_CURRENT_METHOD`**.

---

## 4. Artifact Manifest, Source Hashes & Scope Isolation (`PASS`)

- **`artifacts.json` (`28/28`):** Independently verified all `28` listed files under `reports/diagnostics/s46_memory_interaction_v1_20261216/` match exact byte sizes and SHA-256 digests (`0` missing, `0` unlisted).
- **`evidence/source_hashes.json` (`9/9`):** All `9` `scripts/s46_*.py` files on disk match `evidence/source_hashes.json` SHA-256 digests.
- **Zero `dev8` / `val25` / `test35` Evaluation:** Inspected `/media/imc/data/mot-data/runs/s46_memory_interaction_v1_20261216/` (`21` files across `attempts/`, `stage_a/`, `stage_b/`, `stage_c/`), `run_manifest.json`, and `omissions.json`; confirmed zero `dev8`/`val25`/`test35` frames, predictions, GT reads, or TrackEval HOTA runs occurred.

---

## 5. Caveats & Disclosures

1. **`independent_reproduction: NOT_RUN`:** Audit verified persisted outputs, locks, offline fixtures, GT label derivation, `s46_recompute_from_table.py`, and CSV/JSON metric/gate recomputations, without re-running Stage A/B GPU SAM 2.1 reads or re-fitting Stage C from raw images.
2. **Failed Initial Stage B Attempt (`attempt_stage_b_failed_r0`) & Inter-Stage Script Fix:** The first Stage B invocation (`stage_b_sam_reads`, `12:49:51`–`12:49:53+08:00`, `2.092s`, `exit_code=1`) failed on `scripts/s46_sam.py:113` (`run_stage_b_offline_fixtures` assertion typo expecting `c1 == 0.0` instead of `c1 == 1.0` for `[[8,3],[4,7]]`) and is preserved on the server in `stage_b/attempt_stage_b_failed_r0.json` and `attempts/stage_b_sam_reads.log`. After fixing `scripts/s46_sam.py` (`899fea09...` -> `5261ebd7...`) and `scripts/s46_stage_b.py` (`7b5891d4...` -> `216e0c45...`), `stage_b_sam_reads_r1` succeeded (`12:50:13`–`13:19:26+08:00`). Stage A was not re-run (so `stage_a_lock.json["source_hashes"]` retains the pre-fix hashes for those 2 scripts while the other 7 match), `run_manifest.json["attempts"]` omits `stage_b_sam_reads` (`r1` leaves `supersedes: ""` while `stage_c` references `parent_attempt_id: "stage_b_sam_reads"`), and the failed r0 JSON/log were not copied into `evidence/`.
3. **Untracked S46 Code & Protocol `base_commit`:** All `9` `scripts/s46_*.py` files and `reports/diagnostics/s46_memory_interaction_v1_20261216/` are untracked (`??`) relative to `HEAD` (`99eeb690d48e54d5e06908cd70e42b32ced63120`), making `evidence/git_dirty.diff` `0` bytes (exact script bytes are locked by `evidence/source_hashes.json`). Protocol YAML `manifests/protocols/s46_memory_interaction_v1_20261216.yaml` still lists `base_commit: e2e91de` and `status: PROPOSED_NOT_DISPATCHED_NOT_RUN` from before commit `99eeb69`.
4. **Compact `README.md` & Pending Global Index Updates:** `README.md` is a 7-line summary rather than a full reporting table (all full-precision arm/fold/video tables reside in `aggregate_metrics.csv`, `per_fold_metrics.csv`, `per_sequence_metrics.csv`, `diagnostics.json`, and `findings.json`). Global tracking files (`docs/a2a/LATEST.md`, `reports/README.md`, `docs/progress_log.md`) have not yet been updated to reflect S46 Round 1 completion (`STOP_CURRENT_METHOD`).
