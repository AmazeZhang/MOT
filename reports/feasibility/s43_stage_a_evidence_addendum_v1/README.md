# s43_stage_a_evidence_addendum_v1

> **Type:** Read-Only Evidence Addendum (`generated_post_hoc: true`) · **Source Run:** `s43_shared_view_cycles_v1_20261215` · **Source Attempt:** `attempt_003_stage_a_pass_eng_stop_support` · **Verdict Unchanged:** `STOP_SUPPORT` (`CPU 0.0 GPUh`).

Post-hoc read-only verification completed at `2026-12-15T14:40:19+00:00` without recomputing predictions, re-running TrackEval, reading `dev8` GT, modifying `s43_shared_view_cycles_v1_20261215`, or accessing any GPU (`CUDA_VISIBLE_DEVICES=""`).

## 1. Score JSON vs. Disk CSV & Repair Logs

- **Score parity (`PASS`):** Read back all `2 + 64` rows (`594` metric cells) from `stage_a/train32_{base,witness}_scores.json` and compared directly against on-disk `aggregate_metrics.csv` and `per_sequence_metrics.csv`: **`max_abs_float_diff = 0.000e+00`**, **`0` float mismatches**, **`0` int mismatches**, `14/14` `motion_dev8` placeholder rows cleanly empty (`NOT_RUN_STAGE_A_STOP_SUPPORT`).
- **Repair records archived:** Preserved verbatim traceback/log contents, SHA-256 hashes, and byte sizes for `attempt_001_failed_stage_a/task-2979.log` (`AssertionError` in `synth_big`) and `attempt_002_failed_stage_a/task-2986.log` (`NameError: DATA`) in [repair_records.json](repair_records.json) (`compatibility_repairs_used = 2`).

## 2. Locked Candidate Graphs & Cut-by-Cut WITNESS Cycle Reconstruction

- **Per-sequence graph census (`40` seqs):** Extracted from `candidate_graphs.pt` into [per_sequence_graph_stats.csv](per_sequence_graph_stats.csv) (`32` `motion_train32` + `8` `motion_dev8`); aggregate sums match `train32_graph_stats.json` (`True`) and `dev8_graph_stats.json` (`True`).
- **Prediction alignment & uniqueness (`True`):** Across all `32` `train32_predictions/{BASE,WITNESS}/*.txt` pairs: only ID column differs (`True`), block mappings are 100% unique & bijective (`True`), Block 0 is exact identity (`True`), zero orphan/unclosed transitions (`True`), `100%` of reconstructed cycles exist in `candidate_graphs.pt` (`True`), and forward replay via `propagate_ids_from_cut_cycles` reproduces every row of `WITNESS` identically (`True`).
- **Exact action totals:** **`46` cycles** across **`44` cuts** (`k=2: 43, k=3: 3, k=4: 0`), **`95` moved vertex-occurrences**, all exported in [selected_cycles_witness_train32.csv](selected_cycles_witness_train32.csv) and [per_sequence_witness_actions.csv](per_sequence_witness_actions.csv).

## 3. Missing / Unavailable Disclosure

- `missing_or_unavailable`: None within the Stage A scope (`[]`). Stage B/C/D artifacts and `dev8` GT remain cleanly unexecuted (`NOT_RUN`). All SHA-256 hashes in [source_hashes_post_hoc.json](source_hashes_post_hoc.json) and [artifacts.json](artifacts.json) carry explicit `generated_post_hoc: true` timestamps.
