# Experiment Audit Report: S38 (`s38_sam2_tms_coi_sota_and_phase2_closure_20261214`)

- **Audit Verdict**: **`PASS`** *(all 34 pre-audit `artifacts.json` entries verified byte-for-byte on disk; Stage B `dev8_tms_coi_ablation.csv` matches `stage_b/official/metrics_summary.json`, `dev8_tms_coi_ablation.json`, and `stage_b.json` with `max_abs_diff = 0.0`; `V2_C0_REF_M3` reproduces `S36_REV2` `motion_dev8` anchor `61.92665100097656` bit-for-bit; `38/38` guard directories match `run_manifest.json` with GPUs strictly in `{1,2,3,4,6,7}`, zero UUID mismatches, zero kernel errors; environments `mot-det (310)`, `sam2 (38)`, `dfine (59)` and all `S21–S37` artifacts are immutable; Stage B negative gate cleanly triggered `SKIP` of `C1/D/C2` per protocol; Stage P 4 figures and 570-file SHA-256 cold backup archive verified; all resource ceilings respected)*
- **Protocol**: `manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml` (`version: 1`, SHA-256 `23a4166a4f7378017539395ad696cf2dbe504d2ec7aed22b6dfc33d747c6ff70`, `deviations: []`)
- **Task Document**: `docs/a2a/S38_SAM2_TMS_COI_SOTA_AND_PHASE2_CLOSURE_TASK.md`
- **Report Bundle**: `reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`
- **Server Run Directory**: `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`
- **Cold Backup Directory**: `/media/imc/data/mot-data/backups/phase2_closure_20261214/`
- **Code Commit / Dirty State**: `19301731db781965d41e9ea0cb34b617a3024538` (`dirty: true`, 14 untracked `scripts/s38_*.py` scripts + 4 `docs/thesis_paper_pack/figures/fig{7..10}*.png` + report bundle; 0 tracked files modified; all script SHA-256 hashes recorded in `dirty_source_record.json`)
- **Independent Reproduction**: `NOT_RUN` *(read-only audit verifying exported reports, official TrackEval outputs, guard logs, PNG/tarball artifacts, SHA-256 ledgers, environment snapshots, and filesystem `lstat` mtimes without re-executing inference or training)*

---

## 1. Protocol & Task Reconciliation

| Stage | Protocol & Task Scope | Executed Status | Evidence & Gate Outcome |
| --- | --- | --- | --- |
| **Stage A0** | 6-GPU UUID lock (`{1,2,3,4,6,7}`, exclude `0,5`); 3-env immutability (`mot-det=310`, `sam2=38`, `dfine=59`); asset SHA-256 & `gt_read=false` locks (`100` DanceTrack YOLOX + `95` SportsMOT D-FINE); GPU 1 `S0_V2` 297-step equivalence unit test + ST-IDC 2-cycle unit test; read-only SportsMOT `test` check | `PASS` | `stage_a0.json` (`status: "PASS"`, `passed: true`), `hardware_preflight.json` (`boot_id: 660f2f27-7b01-4e92-b2e5-7cf5a0f717fe`, `kernel_gpu_errors: []`), `runtime_lock.json`, `stage_a0_unit_tests.json` (`steps: 297`, `row_count: 1176`, `id_mismatches: 0`, `max_coord_diff: 0.0`, `max_score_diff: 0.0`, `st_idc_2cycle.synthetic_2cycle_passed: true`, `max_lookahead_verified: 59`). Attempt `a0_unit_g1_r1` (`FAILED`, `FileNotFoundError` looking up `dancetrack0004` under `train/` instead of `val/`) is preserved; `a0_unit_g1_r2` (`COMPLETED`) passed. SportsMOT `test` check recorded `SPORTSMOT_TEST_NOT_LOCAL`. |
| **Stage B** | Zero-leakage `DanceTrack motion_dev8` (`8` seqs, `7,565` frames, zero `val25` access) 6-config additive ablation (`V2_C0_REF` .. `V2_C5_STRICT_COI`) scored raw & M3-refined (`m3_train32.pt`, disjoint from `dev8`). Gate: `winner_M3_HOTA >= V2_C0_REF + 0.50` and `AssA > V2_C0_REF`. | `COMPLETED / GATE_NOT_MET` (`passed: false`) | `stage_b.json` & `dev8_tms_coi_ablation.json`: `V2_C0_REF_M3 = 61.926651` (`AssA = 48.253384`), winning candidate `V2_C3_SELF_COI_M3 = 61.019909` (`AssA = 47.481149`), `delta_m3_hota_over_ref = -0.906742`, `delta_m3_assa_over_ref = -0.772235`. Cleanly triggered protocol `on_fail: SKIP_C1_D_C2_PROCEED_TO_STAGE_P_FIGURES_BACKUP_AND_STAGE_E`. |
| **Stage C1** | `DanceTrack val25` `S0_V2` 6-arm 3-seed (`{13, 37, 73}`) | `SKIPPED_STAGE_B_NEGATIVE_GATE` | `stage_c1.json` (`passed: false`); `dancetrack_v2_val25_aggregate.csv` has 6 `SKIPPED` rows (`num_frames=25508`); `per_sequence` & `seed_summary` have 0 data rows. |
| **Stage D** | Blind `DanceTrack test35` 4-ZIP packaging (never auto-upload) | `SKIPPED_STAGE_C1_GATE_NOT_MET` | `stage_d.json` & `test35_packaging_verification.json` (`passed: false`, `auto_upload_executed: false`); `/media/imc/data/mot-data/submissions/s38` does not exist. |
| **Stage C2** | `SportsMOT val45` `S0_V2` 7-arm 3-seed (`{13, 37, 73}`) | `SKIPPED_STAGE_B_NEGATIVE_GATE` | `stage_c2.json` (`passed: false`); `sportsmot_v2_val45_aggregate.csv` has 7 `SKIPPED` rows (`num_frames=26970`); `per_sequence` & `seed_summary` have 0 data rows. |
| **Stage P** | Always-run closure: 4 publication-grade 300-DPI Phase 2 figures (`<= 8.0 MB`) + SHA-256 verified Phase 2 core cold backup (`S35–S38`) | `PASS` | `stage_p.json` (`passed: true`), `figures_manifest.json` (`4` PNGs, `725,935` bytes = `0.6923 MiB <= 8.0 MB`), `backup_verification.json` (`570` files, `970,656,120` bytes, `sha256sum -c` OK). |
| **Stage E** | Export full CSV/JSON/SHA-256 report bundle, update handoff docs, stop without auto-commit/push or upload | `COMPLETED_PARTIAL_OR_NEGATIVE_GATES_WITH_CLOSURE` | All 22 report bundle files + 4 figures present and verified; `run_manifest.json`, `checks.json`, `artifacts.json` consistent. |

**Audit Note on Script Refinement**: Across `stage_a0_lock.json`, `stage_b_lock.json`, and `dirty_source_record.json`, 13 of 14 `scripts/s38_*.py` files had identical SHA-256 hashes from Stage A0 through Stage E. Only `scripts/s38_figures_and_backup.py` changed between Stage B (`538d36346c9e6932dcf257d06fefb9eab4bbed6ddd9286dbb6af2da7eaf33b3d`) and Stage P/E (`4f3547215a2ddd8655b43cc974ffb0042f820f8490853cfe5562f5268b35294b`); `diff -u` against `/media/imc/data/mot-data/runs/.../sources/stage_a0/s38_figures_and_backup.py` confirms strictly figure label/y-limit formatting (`fig8`, `fig10`) and setting `LC_ALL="C"` for `sha256sum -c`.

---

## 2. `artifacts.json` Integrity Verification (`34 / 34` Pre-Audit Entries Verified)

Direct filesystem `st_size` and `sha256` verification of every entry in `reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/artifacts.json`:
- **Total pre-audit entries**: `34` (`22` `git` report-bundle files + `4` `git_figures` PNGs + `6` `server` stage JSONs + `1` cold backup tarball + `1` frozen `sam2.1_hiera_large.pt` checkpoint)
- **Missing**: `0` | **Size/SHA-256 mismatches**: **`0 / 34`** (`100%` match)

| # | `artifact_id` | Location | Path | Bytes | SHA-256 | Match |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | `README` | `git` | `README.md` | 1,195 | `21c4a2a6ced49f0fbd77ecc829304433bbd7ba8580e9d361596f60b5392c7ac2` | MATCH |
| 2 | `backup_verification` | `git` | `backup_verification.json` | 524 | `51fb361b1cbc7ea780d3e16cf6d730bc90ad35c0b9143111daa3f9d7839d8f17` | MATCH |
| 3 | `calibration_lock` | `git` | `calibration_lock.json` | 343 | `4eb781ab6a5b4e14bda2eeb2a2f6a804f180fa7df018f6cd83ac850b7043cf44` | MATCH |
| 4 | `cases` | `git` | `cases.jsonl` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | MATCH |
| 5 | `causality_checks` | `git` | `causality_checks.json` | 103 | `19a865ca9c03df0f83045eee0c2a4b68d06ac4fc1f0800b53a25607f96ac6cfc` | MATCH |
| 6 | `checks` | `git` | `checks.json` | 740 | `1e4b84ba5e06ba357fe2138a7e031bdd833827a6520f4509fa8402935c7f3798` | MATCH |
| 7 | `dancetrack_v2_val25_aggregate` | `git` | `dancetrack_v2_val25_aggregate.csv` | 991 | `9ac339047f7af730d099236b65f66059f24404c0db817758267600e6fba97bb6` | MATCH |
| 8 | `dancetrack_v2_val25_per_sequence` | `git` | `dancetrack_v2_val25_per_sequence.csv` | 149 | `d31dab5a9aba07155565848a01a248d866a13f937e0fc32f1f9630a8d3c5dc2c` | MATCH |
| 9 | `dancetrack_v2_val25_seed_summary` | `git` | `dancetrack_v2_val25_seed_summary.csv` | 132 | `740ba91d6f48e6bd86c8193a1d45fcf03f7e1dc41b1d26eeef70ae745bd54e4a` | MATCH |
| 10 | `dev8_tms_coi_ablation` | `git` | `dev8_tms_coi_ablation.csv` | 2,713 | `38b7230141678a5bd7d9e8d350e134b959438063cf92ec804da4b0a202e39842` | MATCH |
| 11 | `dev8_tms_coi_ablation` | `git` | `dev8_tms_coi_ablation.json` | 10,098 | `7e76959b71affdbaa52e18def6423bd79f13614579bedfd3b73844538811b380` | MATCH |
| 12 | `diagnostics` | `git` | `diagnostics.json` | 3,471 | `5d8b71ac76238a537e5e0bea57667cd65bcb64efc62dfc5e42a051087a392249` | MATCH |
| 13 | `dirty_source_record` | `git` | `dirty_source_record.json` | 2,141 | `a1724f7ecec8d6cf449d3104f3168ba8342acd8ef89fc7a8642f7980ef241d24` | MATCH |
| 14 | `environment_summary` | `git` | `environment_summary.json` | 493 | `c5231c83868bba6748899a68fd26b6abf2842981b99a10a6d139986325932d67` | MATCH |
| 15 | `figures_manifest` | `git` | `figures_manifest.json` | 1,335 | `1f753e7a6d5d8290bdf375fef8bcf8260f3c50af850bbd2424b782ea4ef9eff5` | MATCH |
| 16 | `learning_curves` | `git` | `learning_curves.csv` | 106 | `ccad7b3137997d5114a3ad9fb568ece9a59377a90612d0ad71d585be038e90a6` | MATCH |
| 17 | `run_manifest` | `git` | `run_manifest.json` | 15,662 | `98f9dceeba30fd9e02e11b19ed2010b243bfbf9b2c5d8108c142fb92d2fb8ca2` | MATCH |
| 18 | `runtime_lock` | `git` | `runtime_lock.json` | 1,741 | `de1493f43fe6d7609f826e8a90954902063709b5d4121718e531af381861d774` | MATCH |
| 19 | `sportsmot_v2_val45_aggregate` | `git` | `sportsmot_v2_val45_aggregate.csv` | 1,167 | `5e358fd7dfcec34de9e5157e1e4acfdbd04b11ed3413fbca43e9f47484ecc647` | MATCH |
| 20 | `sportsmot_v2_val45_per_sequence` | `git` | `sportsmot_v2_val45_per_sequence.csv` | 149 | `d31dab5a9aba07155565848a01a248d866a13f937e0fc32f1f9630a8d3c5dc2c` | MATCH |
| 21 | `sportsmot_v2_val45_seed_summary` | `git` | `sportsmot_v2_val45_seed_summary.csv` | 132 | `740ba91d6f48e6bd86c8193a1d45fcf03f7e1dc41b1d26eeef70ae745bd54e4a` | MATCH |
| 22 | `test35_packaging_verification` | `git` | `test35_packaging_verification.json` | 144 | `438934d75b2161490172600b812abb88daa2f5055473d0410f6fbb6097853ab4` | MATCH |
| 23 | `fig7_phase1_vs_phase2_frontier` | `git_figures` | `docs/thesis_paper_pack/figures/fig7_phase1_vs_phase2_frontier.png` | 167,387 | `55fb094d022546b8a91719c6ff93011ca4c8224aafbf8835502bd8d321557f0c` | MATCH |
| 24 | `fig8_amodal_m3_cross_domain_ablation` | `git_figures` | `docs/thesis_paper_pack/figures/fig8_amodal_m3_cross_domain_ablation.png` | 259,353 | `a3fc232b0efbe08d52c85dcb1f29bf8b9804624cc7a14b07c6d61b51ec5462a2` | MATCH |
| 25 | `fig9_sportsmot_three_sports_resolution` | `git_figures` | `docs/thesis_paper_pack/figures/fig9_sportsmot_three_sports_resolution.png` | 131,774 | `18994892f22ca11a4f8ecf9c9d4a97811e0b150ea9e577598c3666d781b7c641` | MATCH |
| 26 | `fig10_st_idc_mechanism_and_causality` | `git_figures` | `docs/thesis_paper_pack/figures/fig10_st_idc_mechanism_and_causality.png` | 167,421 | `a895cc44482a140bdbc80323cec9e8405e7d4985e9bf5f76e889fc73dcc9643f` | MATCH |
| 27 | `stage_a0_json` | `server` | `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/stage_a0.json` | 187 | `a9e8e9e6109e529cc32a198089eab77422047ab189382e61542bfccf67ba1728` | MATCH |
| 28 | `stage_b_json` | `server` | `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/stage_b.json` | 10,098 | `7e76959b71affdbaa52e18def6423bd79f13614579bedfd3b73844538811b380` | MATCH |
| 29 | `stage_c1_json` | `server` | `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/stage_c1.json` | 111 | `7f7ce6a42dd3e957b33ffd869fa0c8d206bbd2f9bede2c1c6922b2d4c0ce2101` | MATCH |
| 30 | `stage_d_json` | `server` | `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/stage_d.json` | 144 | `438934d75b2161490172600b812abb88daa2f5055473d0410f6fbb6097853ab4` | MATCH |
| 31 | `stage_c2_json` | `server` | `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/stage_c2.json` | 111 | `1fe8ef9779e89e5a705b589ee3972d80ade7a930f2dbf5c8dc0370a08fdd96a4` | MATCH |
| 32 | `stage_p_json` | `server` | `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/stage_p.json` | 2,043 | `20eba548948a263632eb97f349c38f5f14c1693720307bc79430cb3fea75bd08` | MATCH |
| 33 | `phase2_cold_backup` | `server` | `/media/imc/data/mot-data/backups/phase2_closure_20261214/mot_thesis_s35_s38_phase2_core_20261214.tar.gz` | 970,656,120 | `48c58f959f6c6e022f0b1e6fe431cb7f1ca212e569fccd43cfe61757d4c8ee89` | MATCH |
| 34 | `sam2_large_ckpt` | `server` | `/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_large.pt` | 898,083,611 | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` | MATCH |

---

## 3. CSV Schema, Completeness, Metric Parity (`< 1e-9`), and `S36_REV2` Anchor Check

### 3.1 CSV Row Counts & Unique Keys

| CSV File | Data Rows | Unique Keys | Statuses / Notes |
| --- | ---: | ---: | --- |
| `dev8_tms_coi_ablation.csv` | `12` | `12` (`condition`) | `6` configs × `{RAW, M3}` on `motion_dev8` (`8` seqs, `7,565` frames) |
| `dancetrack_v2_val25_aggregate.csv` | `6` | `6` | All `status=SKIPPED` (`num_frames=25508`, `Stage B` negative gate) |
| `dancetrack_v2_val25_per_sequence.csv` | `0` | `0` | Header-only (`Stage C1` skipped) |
| `dancetrack_v2_val25_seed_summary.csv` | `0` | `0` | Header-only (`Stage C1` skipped) |
| `sportsmot_v2_val45_aggregate.csv` | `7` | `7` | All `status=SKIPPED` (`num_frames=26970`, `Stage B` negative gate) |
| `sportsmot_v2_val45_per_sequence.csv` | `0` | `0` | Header-only (`Stage C2` skipped) |
| `sportsmot_v2_val45_seed_summary.csv` | `0` | `0` | Header-only (`Stage C2` skipped) |
| `learning_curves.csv` | `0` | `0` | Header-only (no M3/ST-IDC training executed) |

### 3.2 Stage B Parity Against Official TrackEval & Server JSONs

- `dev8_tms_coi_ablation.json == stage_b.json`: **`True`** (identical SHA-256 `7e76959b71affdbaa52e18def6423bd79f13614579bedfd3b73844538811b380`, `10,098` bytes).
- Direct parity comparison of all `12` rows in `dev8_tms_coi_ablation.csv` across all 9 TrackEval/CLEAR metrics (`HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA`, `IDSW`, `FP`, `FN`, `Frag`) against both `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/stage_b/official/metrics_summary.json` (`scores[cond]["COMBINED_SEQ"]`) and `stage_b.json`: **`max_abs_diff = 0.0`** (`< 1e-9`). *(Note: `scripts/s38_report.py`'s automated `max_diff` check only looped over `c1_agg` and `c2_agg`, so this audit provides the independent `dev8` CSV-to-TrackEval verification.)*
- **`S36_REV2` Anchor Reproduction**:
  - `S36_REV2` (`reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/dev8_internal_metrics.csv` & `stage_b/dev8_calibration/official/metrics_summary.json`, `A2_S0_M3_ONLINE`, `7,565` frames):
    `HOTA=61.92665100097656`, `DetA=79.83888387680054`, `AssA=48.25338423252106`, `IDF1=61.14075967127681`, `MOTA=87.95299572127892`, `IDSW=814`, `FP=3203`, `FN=5753`, `Frag=1538`.
  - `S38` `V2_C0_REF_M3` (`dev8_tms_coi_ablation.csv` & `stage_b/official/metrics_summary.json`):
    `HOTA=61.92665100097656`, `DetA=79.83888387680054`, `AssA=48.25338423252106`, `IDF1=61.14075967127681`, `MOTA=87.95299572127892`, `IDSW=814`, `FP=3203`, `FN=5753`, `Frag=1538`.
  - **Result**: Bit-for-bit identical (`0.0` difference across all 9 metrics).

---

## 4. Hardware Safety & Guard Directory Reconciliation

- **Guard Directory vs `run_manifest.json` (`attempts`)**:
  - Directories under `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/guards/`: **`38`**
  - Entries in `run_manifest.json["attempts"]`: **`38`** (exact 1:1 ID set match)
  - Status breakdown: **`37 COMPLETED`**, **`1 FAILED`** (`a0_unit_g1_r1`: `exit_code=1`, `6.026s`, failed with `FileNotFoundError` for `detector_features/train/dancetrack0004/summary.json`; resolved in `a0_unit_g1_r2` using `val/dancetrack0004`).
- **Physical GPU Allowlist & UUID Integrity**:
  - Physical GPUs used across all 38 guard `launch.json` and `run_manifest.json` records: **`[1, 2, 3, 4, 6, 7]`** (physical GPUs `0` and `5` strictly excluded).
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID` and UUID allowlist verified across all 38 `launch.json` `gpu_states` and `CUDA_VISIBLE_DEVICES` fields: **`0` UUID mismatches**.
  - Kernel GPU errors across `hardware_preflight.json` and all `postflight.json` / `result.json` files: **`0` kernel GPU errors**.

---

## 5. Immutability & Boundary Verification

- **Frozen Conda/UV Environments (`importlib.metadata.distributions()` exact dictionary parity)**:
  - `mot-det` (`/home/imc/anaconda3/envs/mot-det/bin/python`): **`310` packages**, exact match vs `S34` `base_mot_environment_before.json` (`True`).
  - `sam2` (`/media/imc/data/mot-data/envs/sam2/bin/python`): **`38` packages**, exact match vs `S36` `sam2_environment.json` (`True`).
  - `dfine` (`/media/imc/data/mot-data/envs/dfine/bin/python`): **`59` packages**, exact match vs `S37` `dfine_environment.json` (`True`).
- **Zero Detector Retraining**: Zero `.pt`/`.pth`/`.onnx`/`.safetensors` weight files exist inside `/media/imc/data/mot-data/runs/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`; `runtime_lock.json` locks `100` DanceTrack YOLOX-X (`gt_read_false`) and `95` SportsMOT D-FINE-X (`gt_read_false`) caches as read-only inputs.
- **Historical `S21–S37` Immutability (`lstat` mtime check)**:
  - `/media/imc/data/mot-data/runs/s{21..37}_*` (`21` directories, full recursive `lstat` walk): `latest_mtime = 1797183660.697037` (S37, prior to S38 preflight `1797189954.5783026`); **`0` entries touched after S38 start**.
  - `/home/imc/yzy/MOT/reports/feasibility/s{21..37}_*` (`20` directories, full recursive `lstat` walk): `latest_mtime = 1797184044.2338908` (S37 `artifacts.json`); **`0` entries touched after S38 start**.
- **Blind Test & SportsMOT `test` Boundaries**:
  - SportsMOT `test` read-only check: `/media/imc/data/mot-data/datasets/sportsmot/test` (`exists=False`), `/media/imc/data/mot-data/datasets/sportsmot/splits_txt/test.txt` (`exists=False`) -> cleanly recorded `SPORTSMOT_TEST_NOT_LOCAL`.
  - Stage C1/D/C2 cleanly skipped: `stage_d.json` has `auto_upload_executed: false`; neither `/media/imc/data/mot-data/submissions/s38` nor `/media/imc/data/mot-data/submissions/s38_sportsmot` was created.

---

## 6. Stage P Deliverables (Figures & Cold Backup Archive)

- **Phase 2 Publication Figures (`docs/thesis_paper_pack/figures/`)**:
  - `fig7_phase1_vs_phase2_frontier.png`: `167,387` bytes (`0.1596 MiB`), `3351 x 1281` px (`RGBA` PNG)
  - `fig8_amodal_m3_cross_domain_ablation.png`: `259,353` bytes (`0.2473 MiB`), `3350 x 1280` px (`RGBA` PNG)
  - `fig9_sportsmot_three_sports_resolution.png`: `131,774` bytes (`0.1257 MiB`), `3051 x 1311` px (`RGBA` PNG)
  - `fig10_st_idc_mechanism_and_causality.png`: `167,421` bytes (`0.1597 MiB`), `3351 x 1281` px (`RGBA` PNG)
  - **Total Size**: **`725,935` bytes (`0.6923 MiB <= 8.0 MB`)**.
  - **DPI Note**: `scripts/s38_figures_and_backup.py` L73–76 rendered all 4 plots at `dpi=300` (verified by `3051–3351 px` widths matching `10.2–11.2 in` figsizes) and then ran `PIL.Image.open(path).save(path, format="PNG", optimize=True, compress_level=9)`, which compressed the PNGs while stripping the `pHYs` DPI metadata tag (`im.info == {}`). Pixel resolution is native 300-DPI.
- **Cold Backup Archive (`/media/imc/data/mot-data/backups/phase2_closure_20261214/`)**:
  - `mot_thesis_s35_s38_phase2_core_20261214.tar.gz`: `970,656,120` bytes (`0.9040 GiB`), SHA-256 `48c58f959f6c6e022f0b1e6fe431cb7f1ca212e569fccd43cfe61757d4c8ee89`.
  - `SHA256SUMS.txt`: `113` bytes; `LC_ALL=C sha256sum -c SHA256SUMS.txt` returned **`mot_thesis_s35_s38_phase2_core_20261214.tar.gz: OK`** (exit code `0`).
  - `backup_manifest.json`: `116,681` bytes, `file_count = 570`, `raw_total_bytes = 1,046,590,314`.
  - `tar -tzf` entry count: **`570`** (exact match with `backup_manifest.json`).
  - Archive content scan for forbidden patterns (`.jpg`, `.jpeg`, `.npz`, `.bin`, `/envs/`, `/.git/`, `/local/`): **`0` matches** across all `570` entries.

---

## 7. Resource Ceilings Verification

| Resource | Protocol Ceiling | Observed S38 Consumption | Status |
| --- | ---: | ---: | --- |
| Wall clock | `<= 9.0 h` | **`0.716 h`** (`2,576.29 s` in `run_manifest.json`) | PASS |
| GPU device hours | `<= 42.0 GPUh` | **`2.100 GPUh`** (`7,560.7849 s` summed across `38` attempts) | PASS |
| Extra disk | `<= 25.0 GiB` | **`1.180 GiB`** (`0.276 GiB` run dir + `0.904 GiB` backup dir) | PASS |
| Peak VRAM per GPU | `<= 22.0 GiB` | **`8.476 GiB`** (`8.475866 GiB` max across Stage B `V2_C0..V2_C5`) | PASS |
| Independent reproduction | — | `NOT_RUN` | Recorded |
