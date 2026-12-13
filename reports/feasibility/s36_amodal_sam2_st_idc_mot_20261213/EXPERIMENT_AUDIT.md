# EXPERIMENT AUDIT: `s36_amodal_sam2_st_idc_mot_20261213`

- **Audit Verdict:** `PASS`
- **independent_reproduction:** `NOT_RUN` (read-only verification against disk artifacts, official TrackEval outputs, guard logs, and source scripts; no GPU jobs or re-evaluations were executed)
- **Audited Experiment Status / Decision:** `STOPPED_AT_STAGE_A1_GATE` / `NEGATIVE_STAGE_A1_VAL25_ONLINE_GATE_NOT_MET`
- **Protocol & Task Reference:**
  - `manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml` (SHA-256 `44653141c2df31e4b3c089d129bd5477941284503be6d00375c3f8f396b3783c`, exact match with `/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/protocol_snapshot.yaml`)
  - `docs/a2a/S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md`
  - `docs/experiment_reporting.md`

---

## 1. Artifacts Integrity (`artifacts.json`)

All **16/16** entries in `reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/artifacts.json` (11 `git` report files + 5 `server` files) exist on disk and match exact byte counts and SHA-256 digests:

| `artifact_id` | Location | Bytes (Actual == Expected) | SHA-256 (Verified) | Status |
| :--- | :--- | ---: | :--- | :--- |
| `README` | `git` | `3294 == 3294` | `95a533573d00665f4dda5e28bf3c5c84d7cdd74024cd22edb204cd687d4b2543` | PASS |
| `aggregate_metrics` | `git` | `1546 == 1546` | `68ed904eb861695910b991bb9984e0b916683a47d5767fb9ff9498a7ce15a4a7` | PASS |
| `cases` | `git` | `1001 == 1001` | `d9eb3c5437c7fd9a16e32b8107e8942ed515bf532c0a8e0a8657b5ec32a8ef61` | PASS |
| `checks` | `git` | `1331 == 1331` | `c294059ea513e3f143dcb77dc49989e7176a024c1ca8a0534cb9bf562f6c1bf4` | PASS |
| `diagnostics` | `git` | `11127 == 11127` | `9a186dd079dc9a8ae4b2107f7c5f2fb0f75c3fe6487624c9ae96b991e94fe465` | PASS |
| `dirty_source_record` | `git` | `1993 == 1993` | `16e6e1f74c264c9205a6ce921ec50dfebbaac46d0e92c54967c7b81909a5530e` | PASS |
| `environment_summary` | `git` | `769 == 769` | `f4e38f79ff7efec119f38ec4a7a38f4e02a65f49c2c6fd5bdf50099356cc9420` | PASS |
| `learning_curves` | `git` | `12541 == 12541` | `f04b0629351f3acb24a1ceac096b996e660c8a0f12d633dd9b62169ef6acb593` | PASS |
| `per_sequence_metrics` | `git` | `21673 == 21673` | `b5f6010facb2e5accf78e1d48472d668f083e1cd3be001ec8708fd92c8750722` | PASS |
| `run_manifest` | `git` | `18860 == 18860` | `0a0ca6a1a77459f2755d6f3e4670daa555016628272a2ed81c07a9a82eb055f1` | PASS |
| `runtime_lock` | `git` | `1548 == 1548` | `a2475a2dac92ab3754d072c343c75f1a1a319e0e041991564b42a8e62b7e36d8` | PASS |
| `stage_a0_json` | `server` | `196 == 196` | `fcc1ac157fceebe4d6f362b832847081d20820875ca337248fb44c629f5ca0db` | PASS |
| `stage_a0_parity_json` | `server` | `489 == 489` | `741cd053699c03b05887abcfb3171d481a974d206e3264243d8c3cc3bb10ceb5` | PASS |
| `stage_a1_json` | `server` | `14845 == 14845` | `da4da5380307718addfb4758032d0bf6a253fbeeabd10c32e2c7282f3c0e02e0` | PASS |
| `stage_a1_val25_scores` | `server` | `41302 == 41302` | `978b05d0027379727884c58e47c67e6dc7336db9178ea3277da48ce3c131f1fa` | PASS |
| `sam2_large_ckpt` | `server` | `898083611 == 898083611` | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` | PASS |

All **13/13** source files (`scripts/s36_*.py`) in `dirty_source_record.json` match exact disk byte sizes and SHA-256 digests (`HEAD = 0c8294a5e4f571620a671864d1d24b8a1a208446`).

---

## 2. Full-Precision Metric Agreement & Key Uniqueness

Verified directly against `/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/stage_a1.json`, `stage_a1/official/metrics_summary.json`, `stage_a1/official/official/*/pedestrian_summary.txt`, `models/m3/m3_train32_curve.csv`, and `models/m3/m3_train40_curve.csv`:

- **Key uniqueness `(run_id, condition, seed, scope_id, sequence)`:**
  - `aggregate_metrics.csv`: `6` rows, `6` unique keys (`PASS`).
  - `per_sequence_metrics.csv`: `75` rows, `75` unique keys (`PASS`).
  - `learning_curves.csv`: `96` rows, `96` unique `(run_id, seed, epoch, step, split, metric)` keys (`PASS`).
- **Full-precision numeric agreement:**
  - `aggregate_metrics.csv` (3 `COMPLETED` rows) vs `stage_a1/official/metrics_summary.json` and `stage_a1.json["combined"]`: `max_abs_diff = 0.000e+00 < 1e-9`.
  - `per_sequence_metrics.csv` (`75` rows) vs `stage_a1/official/metrics_summary.json`: `max_abs_diff = 0.000e+00 < 1e-9`.
  - Official TrackEval `stage_a1/official/official/{A0,A1,A2}/pedestrian_summary.txt` matches `metrics_summary.json` exactly.
  - `learning_curves.csv` (`96` rows) vs `models/m3/m3_train32_curve.csv` + `models/m3/m3_train40_curve.csv`: `max_abs_diff = 0.000e+00 < 1e-9`.

---

## 3. Completeness & Clean-Stop Verification

- **Stage A1 completed arms (`val25_unseen`, 25 sequences, `25,508` frames per arm):** `A0_S0_PERSISTENT_SAM2`, `A1_S0_RULE_CTRL`, `A2_S0_M3_ONLINE` (`1` aggregate + `25` per-sequence rows each).
- **Stage C near-online arms:** `A3_KIN_LINK_CTRL`, `A4_ST_IDC_LINK`, `A5_ST_IDC_SPLIT_LINK` marked `SKIPPED` with empty metric cells.
- **Stage B / C / D non-execution:** `stage_b.json`, `stage_c.json`, `stage_d.json`, and `/media/imc/data/mot-data/submissions/s36` do **not** exist (`False`).
- **Preserved caches for potential Stage B/C follow-up:** `cache/train40/` (`40` `.npz`), `cache/val25/` (`25` `.npz`), `models/m3/m3_train32.pt` (`53,538` B), `models/m3/m3_train40.pt` (`53,666` B).

---

## 4. GPU Safety, Immutability, & Causality Verification

- **GPU safety:** Inspected all **27/27** `guards/*/result.json` files (`19` `COMPLETED`, `8` `FAILED` initial retries before S26 `SeqDetections` format alignment) plus `hardware_preflight.json`: physical GPUs `0` and `5` NEVER appear; only `{1, 2, 3, 4, 6, 7}` appear (`kernel_gpu_errors = []`). Total compute: `2,468.85s` (`0.686h <= 8.0h`), `2.429 GPUh <= 36.0 GPUh`, `0.281 GiB <= 25.0 GiB`.
- **`mot-det` environment intact:** `310` packages matching `S34` `base_mot_environment_before.json`.
- **`S21–S35` immutability:** Recursive scan across `reports/` and `/media/imc/data/mot-data/runs` for `S21–S35` found `0` modified files after S36 start.
- **Zero heuristic DINOv2 / Meta-gated weights:** Confirmed across all 13 `scripts/s36_*.py` modules.
- **`gt_read == False` at inference:** Verified across all `71/71` inference metadata JSONs.
- **`val25` causality checks (`dancetrack0004`):** Comparing live GPU 1 full-video (`gpu1_profile_0004`, 1203 frames) vs live GPU 1 physically truncated 200-frame run (`causality_0004`, `792` rows): **`exact_diffs = 0`** for `A0`, `A1`, and `A2`. *(Note: `stage_a1/tracks/A2` CPU-decoded from float16/32 cache on GPU 4 differs on 6/792 rows by `0.01 px` vs GPU 1 live run; same-device `gpu1_profile_0004` vs `causality_0004` verifies exact prefix truncation parity.)*

---

## 5. Line-by-Line Numeric Verification of `README.md`

All resource metrics, table cells, CLEAR counts, `25/25` sequence win counts, full-precision deltas (`+2.914`, `+4.125`, `+1.922`, `+3.859`, `+2.661`, `+2.053`, `1.028`, `58.1%`), GPU 1 FPS/VRAM (`12.14 / 12.12 / 11.93`, `2.170 GiB`), and causality `0` diffs match source artifacts cleanly.
*(Non-blocking format notes: `diagnostics.json` stores structured summary dicts; `cases.jsonl` contains 2 `A2 vs A0` extreme cases since Stage C was skipped and `A2 > A0` on `25/25` sequences.)*
