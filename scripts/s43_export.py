#!/usr/bin/env python3
"""Export Stage A STOP_SUPPORT S43 report bundle strictly matching docs/templates/report_bundle schema."""

import csv
import json
from pathlib import Path
import shutil

from s43_common import (
    DEV_ARMS_14,
    ID,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    SPLIT_MANIFEST,
    TASK_DOC,
    dir_size_bytes,
    enforce_cpu_only,
    now,
    read_json,
    seq_length_ini,
    sha256_file,
    splits,
    write_json,
)

METRICS_COLS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")


def main():
    enforce_cpu_only()
    st_a = read_json(RUN / "stage_a/stage_a_summary.json")
    st_lock = read_json(RUN / "stage_a/stage_a_lock.json")
    sp = splits()
    train32 = sp["train32"]
    dev8 = sp["dev8"]

    t32_frames = sum(st_lock["frame_index"][s]["seq_len"] for s in train32)
    dev8_frames = sum(st_lock["frame_index"][s]["seq_len"] for s in dev8)

    REPORT.mkdir(parents=True, exist_ok=True)
    ev = REPORT / "evidence"
    ev.mkdir(parents=True, exist_ok=True)

    shutil.copy2(RUN / "stage_a/mot_dirty.diff", ev / "git_dirty.diff")
    shutil.copy2(RUN / "stage_a/stage_a_lock.json", ev / "stage_a_lock.json")
    shutil.copy2(RUN / "stage_a/train32_graph_stats.json", ev / "train32_graph_stats.json")
    shutil.copy2(RUN / "stage_a/dev8_graph_stats.json", ev / "dev8_graph_stats.json")

    compact_a = {k: v for k, v in st_a.items() if k not in ("base_scores_full", "witness_scores_full")}
    write_json(ev / "stage_a_summary.json", compact_a)

    all_attempts = [
        {
            "attempt_id": "attempt_001_failed_stage_a",
            "stage": "A",
            "status": "FAILED",
            "reason": "Synthetic test bug in synth_big (s43_stage_a.py:115): left empty [16,30] between [1,15] and [31,45] so no adjacent >8-vertex cut existed.",
            "log_path": str(RUN / "attempts/attempt_001_failed_stage_a/task-2979.log"),
        },
        {
            "attempt_id": "attempt_002_failed_stage_a",
            "stage": "A",
            "status": "FAILED",
            "reason": "NameError: DATA not imported in s43_stage_a.py:406 (replaced with TRACKEVAL_ROOT.parent).",
            "log_path": str(RUN / "attempts/attempt_002_failed_stage_a/task-2986.log"),
        },
        {
            "attempt_id": "attempt_003_stage_a_pass_eng_stop_support",
            "stage": "A",
            "status": "STOP_SUPPORT",
            "elapsed_seconds": st_a["elapsed_seconds"],
            "subprocesses": st_a["attempts"],
        },
    ]
    write_json(ev / "attempts.json", all_attempts)
    write_json(
        ev / "source_hashes.json",
        {
            "at": now(),
            "files": {f"scripts/{p.name}": {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted((ROOT / "scripts").glob("s43_*.py"))},
        },
    )

    # 1. aggregate_metrics.csv & per_sequence_metrics.csv
    agg_cols = [
        "run_id", "scope", "condition", "frames",
        "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag",
        "source_artifact_id", "source_locator", "missing_reason",
    ]
    seq_cols = [
        "run_id", "scope", "condition", "sequence", "frames",
        "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag",
        "source_artifact_id", "source_locator", "missing_reason",
    ]

    agg_rows = []
    seq_rows = []
    base_sc = st_a["base_scores_full"]
    wit_sc = st_a["witness_scores_full"]

    for cond, src_obj, src_id in (
        ("BASE", base_sc, "train32_base_scores"),
        ("WITNESS", wit_sc, "train32_witness_scores"),
    ):
        c = src_obj["COMBINED_SEQ"]
        agg_rows.append({
            "run_id": ID, "scope": "motion_train32", "condition": cond, "frames": t32_frames,
            **{k: c[k] for k in METRICS_COLS},
            "source_artifact_id": src_id, "source_locator": f"scores.{cond}.COMBINED_SEQ", "missing_reason": "",
        })
        for seq in train32:
            ms = src_obj["per_sequence"][seq]
            seq_rows.append({
                "run_id": ID, "scope": "motion_train32", "condition": cond, "sequence": seq,
                "frames": st_lock["frame_index"][seq]["seq_len"],
                **{k: ms[k] for k in METRICS_COLS},
                "source_artifact_id": src_id, "source_locator": f"scores.{cond}.per_sequence.{seq}", "missing_reason": "",
            })

    # Explicit empty rows for planned dev8 arms not run due to Stage A STOP_SUPPORT
    for arm in DEV_ARMS_14:
        agg_rows.append({
            "run_id": ID, "scope": "motion_dev8", "condition": arm, "frames": dev8_frames,
            **{k: "" for k in METRICS_COLS},
            "source_artifact_id": "", "source_locator": "", "missing_reason": "NOT_RUN_STAGE_A_STOP_SUPPORT",
        })

    with (REPORT / "aggregate_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        w.writerows(agg_rows)

    with (REPORT / "per_sequence_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=seq_cols)
        w.writeheader()
        w.writerows(seq_rows)

    # Verify exact CSV export vs source JSON on completed rows
    max_diff = 0.0
    for r in agg_rows[:2]:
        src = base_sc["COMBINED_SEQ"] if r["condition"] == "BASE" else wit_sc["COMBINED_SEQ"]
        for k in METRICS_COLS:
            max_diff = max(max_diff, abs(float(r[k]) - float(src[k])))
    for r in seq_rows:
        src = base_sc["per_sequence"][r["sequence"]] if r["condition"] == "BASE" else wit_sc["per_sequence"][r["sequence"]]
        for k in METRICS_COLS:
            max_diff = max(max_diff, abs(float(r[k]) - float(src[k])))
    assert max_diff < 1e-9

    # Verify additive counts across train32 BASE and WITNESS
    for cond_s in (base_sc, wit_sc):
        for k in ("IDSW", "FP", "FN", "Frag"):
            assert int(cond_s["COMBINED_SEQ"][k]) == sum(int(cond_s["per_sequence"][s][k]) for s in train32)

    # 2. diagnostics.json & cases.json & omissions.json
    per_seq_deltas = []
    for seq in train32:
        b_s = base_sc["per_sequence"][seq]
        w_s = wit_sc["per_sequence"][seq]
        per_seq_deltas.append({
            "sequence": seq,
            "frames": st_lock["frame_index"][seq]["seq_len"],
            "BASE_HOTA": b_s["HOTA"],
            "WITNESS_HOTA": w_s["HOTA"],
            "delta_HOTA": float(w_s["HOTA"]) - float(b_s["HOTA"]),
            "BASE_AssA": b_s["AssA"],
            "WITNESS_AssA": w_s["AssA"],
            "delta_AssA": float(w_s["AssA"]) - float(b_s["AssA"]),
            "BASE_IDF1": b_s["IDF1"],
            "WITNESS_IDF1": w_s["IDF1"],
            "delta_IDF1": float(w_s["IDF1"]) - float(b_s["IDF1"]),
            "delta_IDSW": int(w_s["IDSW"]) - int(b_s["IDSW"]),
        })
    per_seq_deltas_sorted_hota = sorted(per_seq_deltas, key=lambda d: -d["delta_HOTA"])

    diagnostics = {
        "schema_version": "mot-report-v1",
        "status": "STOP_SUPPORT",
        "comparison_type": "train32_blind_graph_and_gt_witness_opportunity_check",
        "unit_of_analysis": "sequence_and_15f_cut_component",
        "definitions": {
            "eligible_vertex": "MK3 ID with >=3 rows in both adjacent 15f blocks",
            "undirected_edge": "Common frame half-open box IoU >= 0.10 in either block",
            "skipped_component": "Connected component with >8 eligible vertices skipped in all arms",
            "WITNESS": "train32 diagnostic only; node matched-GT count dot / (rows_i * rows_j) ticks, tau=0",
        },
        "sampling_rule": "Deterministic full 32-sequence train32 and 8-sequence dev8 candidate graph census",
        "selection_seed": 73,
        "statistics": [
            {"scope": "motion_train32", **st_a["train32_graph_stats"], "witness_actions": st_a["witness_actions"]},
            {"scope": "motion_dev8", **st_a["dev8_graph_stats"]},
        ],
        "per_sequence_statistics": per_seq_deltas,
        "overlap_accounting": "Not applicable at Stage A (visual crop extraction NOT_RUN due to STOP_SUPPORT)",
        "unlabeled_or_excluded": ["components_gt8_skipped_train32_250_comps_3252_verts", "components_gt8_skipped_dev8_188_comps_2206_verts"],
        "case_sampling": {
            "rule": "train32_witness_vs_base_extremes_only",
            "maximum_per_stratum": 3,
            "actual_counts": {"improved": sum(1 for d in per_seq_deltas if d["delta_HOTA"] > 0), "worsened": sum(1 for d in per_seq_deltas if d["delta_HOTA"] < 0), "unchanged": sum(1 for d in per_seq_deltas if d["delta_HOTA"] == 0)},
            "source_artifact_id": "stage_a_summary",
            "worst_case_additions_separately_labeled": True,
        },
        "limitations": [
            "Stages B, C, and D were NOT_RUN after Stage A opportunity gate stopped at STOP_SUPPORT.",
            "WITNESS uses train32 GT to bound what persistent-ID permutations on <=8 components can achieve at tau=0; it is not an impossibility proof for other repair mechanisms.",
        ],
    }
    write_json(REPORT / "diagnostics.json", diagnostics)

    cases_doc = {
        "schema_version": "mot-report-v1",
        "status": "STAGE_A_ONLY_STOP_SUPPORT",
        "top3_witness_improved_train32_sequences": per_seq_deltas_sorted_hota[:3],
        "top3_witness_worsened_or_lowest_train32_sequences": list(reversed(per_seq_deltas_sorted_hota[-3:])),
        "dev8_same_graph_cases": [],
        "note": "Stages B, C, and D were skipped cleanly upon Stage A STOP_SUPPORT; zero dev8 predictions or GT comparisons were executed.",
    }
    write_json(REPORT / "cases.json", cases_doc)

    omissions_doc = {
        "schema_version": "mot-report-v1",
        "status": "STOP_SUPPORT",
        "no_new_training": {"learned_network_parameters": 0, "optimizer_steps": 0, "training_exposures": 0, "learning_curves_omitted_reason": "Zero trainable parameters in S43 protocol; frozen DINOv2 never invoked because Stage A stopped before Stage B."},
        "not_run_stages": [
            {"stage": "B", "reason": "Skipped by frozen Stage A gate: WITNESS-BASE HOTA=+1.210666 (<+2.0) and AssA=+2.300173 (<+3.0) -> STOP_SUPPORT.", "gpu_hours": 0.0},
            {"stage": "C", "planned_conditions": "BASE + 48 calibration arms (12 rules x 4 thresholds) on train32 (1,568 per-video rows)", "reason": "Skipped after Stage A STOP_SUPPORT."},
            {"stage": "D", "planned_conditions": "14 dev8 arms (BASE, 12 calibrated rules, COUNT) x 8 seqs (112 per-video rows)", "reason": "Skipped after Stage A STOP_SUPPORT; dev8 GT never read."},
        ],
        "zero_gpu_verification": "CUDA_VISIBLE_DEVICES='' enforced throughout Stage A; nvidia-smi never called; GPU 0/5 untouched.",
    }
    write_json(REPORT / "omissions.json", omissions_doc)

    # 3. checks.json & run_manifest.json & findings.json
    checks_doc = {
        "schema_version": "1.0",
        "experiment_id": ID,
        "status": "STOPPED_AT_STAGE_A_STOP_SUPPORT",
        "checks": [
            {"name": "provenance_and_asset_locks", "status": "PASS", "command": "Verified SHA-256 of split, fixture, S42 locks, S40 fit, DINOv2 weight (73182a08...) & CPU hub load, TrackEval repo lock", "evidence": ["evidence/stage_a_lock.json"], "scope": "train40+assets"},
            {"name": "dev8_mk3_byte_parity", "status": "PASS", "command": "Replayed MK3 on dev8 and verified 8/8 txt SHA-256 identical to S42-004 locked MK3 (78,531 rows)", "evidence": ["evidence/stage_a_lock.json"], "scope": "motion_dev8"},
            {"name": "solver_7fixtures_300random_bf", "status": "PASS", "command": "7 fixtures + 300 random k=2,3,4 (seed 73) vs exhaustive 3^(2k), tie-breaking & COUNT knapsack DP", "evidence": ["evidence/stage_a_summary.json"], "scope": "unit_tests"},
            {"name": "render_mask_shift_and_graph_tests", "status": "PASS", "command": "224x112 grid_sample, MASK protection, SHIFT equal erasure, swap+restore bijection, >8 skip, 0012 81-block MOTION truncation", "evidence": ["evidence/stage_a_summary.json"], "scope": "unit+dt0012"},
            {"name": "train32_csv_export_matches_source", "status": "PASS", "command": f"train32 BASE (1+32) & WITNESS (1+32) exported full precision, max_abs_diff={max_diff:.3e} < 1e-9", "evidence": ["aggregate_metrics.csv", "per_sequence_metrics.csv"], "scope": "motion_train32"},
            {"name": "stage_a_opportunity_gate", "status": "FAIL", "command": f"WITNESS-BASE HOTA={st_a['opportunity_deltas']['HOTA']:.6f} (<2.0), AssA={st_a['opportunity_deltas']['AssA']:.6f} (<3.0), wins={st_a['opportunity_deltas']['strict_HOTA_wins_of_32']}/32 (>=8) -> STOP_SUPPORT", "evidence": ["aggregate_metrics.csv", "diagnostics.json"], "scope": "motion_train32"},
        ],
    }
    write_json(REPORT / "checks.json", checks_doc)

    run_manifest = {
        "schema_version": "mot-report-v1",
        "experiment_id": ID,
        "status": "STOPPED",
        "stage": "STAGE_A_ONLY",
        "created_at": st_a["at"],
        "decision": "STOP_SUPPORT",
        "decision_reason": (
            f"Stage A WITNESS-BASE achieved HOTA +{st_a['opportunity_deltas']['HOTA']:.6f} (< +2.00) and "
            f"AssA +{st_a['opportunity_deltas']['AssA']:.6f} (< +3.00) with {st_a['opportunity_deltas']['strict_HOTA_wins_of_32']}/32 strict video wins."
        ),
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": sha256_file(PROTOCOL), "frozen_at": "2026-12-15", "deviations": []},
        "code": {
            "commit": st_lock["mot_repo"]["commit"],
            "dirty": st_lock["mot_repo"]["dirty"],
            "source_index_artifact_id": "source_hashes",
            "dirty_patch_artifact_id": "git_dirty_diff",
            "third_party_locks": [f"MOTIP_TrackEval:{st_lock['trackeval_repo']['commit']}"],
            "evaluator": "scripts/s42_score_helper.py (MOTIP/TrackEval)",
            "exporter": "scripts/s43_export.py",
        },
        "inputs": {
            "dataset": "DanceTrack",
            "split_manifest": str(SPLIT_MANIFEST.relative_to(ROOT)),
            "split_sha256": sha256_file(SPLIT_MANIFEST),
            "gt_usage": "train32 GT exported inside isolated Stage A process ONLY after blind graph lock; dev8 GT NEVER accessed.",
        },
        "attempts": all_attempts,
        "training": omissions_doc["no_new_training"],
        "resources": {
            "cpu_only": True,
            "gpu_hours": 0.0,
            "gpu_probed": False,
            "stage_a_elapsed_seconds": st_a["elapsed_seconds"],
            "run_disk_bytes": dir_size_bytes(RUN),
            "max_rss_mib": st_a["max_rss_mib"],
        },
        "omissions": omissions_doc["not_run_stages"],
        "next_action": "STOP_SUPPORT: report Stage A opportunity findings cleanly, preserve artifacts, do NOT launch GPU Stages B/C/D or retune cuts/thresholds.",
    }
    write_json(REPORT / "run_manifest.json", run_manifest)

    findings = {
        "schema_version": "1.0",
        "experiment_id": ID,
        "decision": "STOP_SUPPORT",
        "stage_a_engineering_passed": True,
        "stage_a_opportunity_gate_passed": False,
        "train32_BASE": st_a["train32_BASE"],
        "train32_WITNESS": st_a["train32_WITNESS"],
        "opportunity_deltas": st_a["opportunity_deltas"],
        "opportunity_checks": st_a["opportunity_checks"],
        "headline": (
            f"Stage A engineering checks PASS (CPU-only, 111.2s, 0.0 GPUh); blind MK3 15f graph on train32 gives 24,025 candidate cycles across 2,025 cuts "
            f"(250 >8-vertex components skipped), but GT WITNESS improves BASE (81.272388 HOTA / 73.091614 AssA) by only +1.210666 HOTA and +2.300173 AssA "
            f"(46 chosen cycles, 95 moved vertices, 12/32 sequence wins), failing >= +2.0 HOTA and >= +3.0 AssA -> STOP_SUPPORT without GPU Stage B/C/D."
        ),
    }
    write_json(REPORT / "findings.json", findings)

    # 4. Human-readable README.md
    b_m = st_a["train32_BASE"]
    w_m = st_a["train32_WITNESS"]
    d_o = st_a["opportunity_deltas"]
    tg = st_a["train32_graph_stats"]
    dg = st_a["dev8_graph_stats"]
    lines = [
        f"# {ID}",
        "",
        f"> **Status:** `STOPPED` · **Decision:** `STOP_SUPPORT` · **Stage Executed:** Stage A only (CPU `0.0 GPUh`, `0` GPU probes, `{st_a['elapsed_seconds']:.1f}s` wall, `max RSS {st_a['max_rss_mib']:.1f} MiB`).",
        "",
        "## 1. Stage A Engineering Verification (`PASS`)",
        "",
        f"- **Provenance & Locks:** Split (`dd0b7fef...`), fixture (`20b6740f...`), S42 locks (`b0c3b4a2...`, `9a3d884e...`), S40 `clamped_alpha = 0.9076528040395438`, and local `dinov2_vitb14_reg` (`346,393,545` B, `sha256: 73182a08...`) verified cleanly on CPU.",
        f"- **Exact `dev8` MK3 Byte Parity:** Replayed MK3 matches S42-004 locked MK3 `8/8` files bit-for-bit (`78,531` rows).",
        f"- **Unit & Contract Verification:** All `7` fixtures (`s43_cycle_contract_v1.json`) + `300` random brute-force DP checks (`k=2,3,4 x 100`, `seed 73`), `224x112` `RAW/BOX/MASK/SHIFT` rendering checks, swap+restore bijection, `>8` skip, and `dancetrack0012` `81`-block `MOTION` prefix-truncation parity passed.",
        "",
        "## 2. Blind Candidate Graph Census (Prior to Any GT)",
        "",
        f"- **`motion_train32` (`32` seqs, `{t32_frames}` frames):** `2,271` cuts, `2,025` cuts with candidates, `3,444` eligible `<=8`-vertex components (`250` components / `3,252` vertices `>8` skipped), `{tg['cycles_by_k']['2']}` 2-cycles / `{tg['cycles_by_k']['3']}` 3-cycles / `{tg['cycles_by_k']['4']}` 4-cycles, `{tg['unique_participating_nodes']}` participating nodes (`{tg['unique_crop_rows']}` crop rows).",
        f"- **`motion_dev8` (`8` seqs, `{dev8_frames}` frames):** `501` cuts, `347` cuts with candidates, `629` eligible `<=8`-vertex components (`188` components / `2,206` vertices `>8` skipped), `{dg['cycles_by_k']['2']}` 2-cycles / `{dg['cycles_by_k']['3']}` 3-cycles / `{dg['cycles_by_k']['4']}` 4-cycles, `{dg['unique_participating_nodes']}` participating nodes (`{dg['unique_crop_rows']}` crop rows).",
        "",
        "## 3. Stage A Opportunity Gate (`motion_train32`, TrackEval `COMBINED_SEQ`)",
        "",
        "| Condition | Scope | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `BASE` | `motion_train32` | {t32_frames} | {b_m['HOTA']:.6f} | {b_m['DetA']:.6f} | {b_m['AssA']:.6f} | {b_m['IDF1']:.6f} | {b_m['MOTA']:.6f} | {int(b_m['IDSW'])} | {int(b_m['FP'])} | {int(b_m['FN'])} | {int(b_m['Frag'])} |",
        f"| `WITNESS` (GT diag, 46 cycles / 95 moved) | `motion_train32` | {t32_frames} | {w_m['HOTA']:.6f} | {w_m['DetA']:.6f} | {w_m['AssA']:.6f} | {w_m['IDF1']:.6f} | {w_m['MOTA']:.6f} | {int(w_m['IDSW'])} | {int(w_m['FP'])} | {int(w_m['FN'])} | {int(w_m['Frag'])} |",
        "",
        "| Opportunity Gate Criterion | Required | Observed | Pass |",
        "|---|---|---|---|",
        f"| `WITNESS - BASE HOTA` | `>= +2.00` | `{d_o['HOTA']:+.6f}` | `FAIL` |",
        f"| `WITNESS - BASE AssA` | `>= +3.00` | `{d_o['AssA']:+.6f}` | `FAIL` |",
        f"| `Strict video HOTA wins (train32)` | `>= 8/32` | `{d_o['strict_HOTA_wins_of_32']}/32` | `PASS` |",
        "",
        "- **Decision: `STOP_SUPPORT`** — Stages B (`GPU`), C (`train32 cal`), and D (`dev8 14 arms`) were cleanly skipped (`0.0 GPUh`, zero `dev8` GT access, zero `dev8` inference).",
    ]
    (REPORT / "README.md").write_text("\n".join(lines) + "\n")

    art_entries = []
    for p in sorted(REPORT.rglob("*")):
        if p.is_file() and p.name != "artifacts.json":
            art_entries.append({"path": str(p.relative_to(REPORT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_json(REPORT / "artifacts.json", {"schema_version": "1.0", "experiment_id": ID, "files": art_entries})
    print(f"Exported S43 STOP_SUPPORT bundle with {len(art_entries)} files; max_csv_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
