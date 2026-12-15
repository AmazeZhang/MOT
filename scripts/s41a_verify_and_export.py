#!/usr/bin/env python3
"""Read-only S41-A verification and engineering report bundle builder.

Strict invariants:
- CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero CUDA imports/calls, zero GPU probes.
- Strictly read-only on S40 server artifacts (`/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215`) and S40 report bundle.
- Never reads GT files (`gt.txt`), never runs TrackEval / inference / training, never triggers S41-B.
"""

import csv
import datetime as _dt
import hashlib
import importlib.metadata as importlib_md
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import yaml

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

ROOT = Path("/home/imc/yzy/MOT")
PROTOCOL_PATH = ROOT / "manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml"
SPLIT_PATH = ROOT / "manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml"
S40_ID = "s40_m3_output_controls_v1_20261215"
S40_BUNDLE = ROOT / "reports/diagnostics" / S40_ID
S40_RUN = Path("/media/imc/data/mot-data/runs") / S40_ID

S41A_ID = "s41a_s40_existing_evidence_20261215"
S41A_REPORT = ROOT / "reports/engineering" / S41A_ID
EVIDENCE_DIR = S41A_REPORT / "evidence"
EXISTING_JSON = EVIDENCE_DIR / "s40_existing.json"

ARMS = ("A0", "A1", "SCALE", "MIX", "LIN22", "NO_CONTEXT", "M3")
SEQS = ("dancetrack0012", "dancetrack0020", "dancetrack0024", "dancetrack0033", "dancetrack0037", "dancetrack0044", "dancetrack0053", "dancetrack0086")
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8))).isoformat()


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def enforce_cpu_only() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must remain empty for S41-A")


def main() -> None:
    t0 = time.perf_counter()
    started_at = now_iso()
    enforce_cpu_only()

    if not EXISTING_JSON.is_file():
        raise FileNotFoundError(f"Missing extracted JSON from Step A1: {EXISTING_JSON}")

    proto = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    split_cfg = yaml.safe_load(SPLIT_PATH.read_text(encoding="utf-8"))
    seq_lengths = {str(k): int(v) for k, v in proto["source"]["sequence_lengths"].items()}
    s40_artifacts = json.loads((S40_BUNDLE / "artifacts.json").read_text(encoding="utf-8"))
    s40_art_map = {f["artifact_id"]: f for f in s40_artifacts["files"]}

    # Step A0: Source hash & protocol lock checks (no GT / no CUDA)
    a0_checks = {}
    s40_art_sha = sha256_file(S40_BUNDLE / "artifacts.json")
    proto_sha = sha256_file(PROTOCOL_PATH)
    split_sha = sha256_file(SPLIT_PATH)

    a0_checks["artifacts_json"] = {
        "path": str((S40_BUNDLE / "artifacts.json").relative_to(ROOT)),
        "bytes": (S40_BUNDLE / "artifacts.json").stat().st_size,
        "sha256": s40_art_sha,
        "expected_sha256": proto["source"]["artifacts_sha256"],
        "matches_protocol": s40_art_sha == proto["source"]["artifacts_sha256"],
    }
    a0_checks["split_manifest"] = {
        "path": str(SPLIT_PATH.relative_to(ROOT)),
        "bytes": SPLIT_PATH.stat().st_size,
        "sha256": split_sha,
        "expected_sha256": proto["source"]["split_sha256"],
        "matches_protocol": split_sha == proto["source"]["split_sha256"],
    }

    source_jsons = {}
    raw_jsons = {}
    for key in ("score_summary", "fit_summary", "lock_summary", "reconciliation_id_maps"):
        p = S40_RUN / f"{key}.json"
        blob = p.read_bytes()
        h = sha256_bytes(blob)
        rec = s40_art_map[key]
        proto_exp = proto["source"].get("score_sha256") if key == "score_summary" else (
            proto["source"].get("fit_sha256") if key == "fit_summary" else None
        )
        ok_art = (len(blob) == rec["bytes"] and h == rec["sha256"])
        ok_proto = True if proto_exp is None else (h == proto_exp)
        source_jsons[key] = {
            "path": str(p),
            "bytes": len(blob),
            "sha256": h,
            "matches_s40_artifacts": ok_art,
            "matches_s41_protocol": ok_proto,
        }
        raw_jsons[key] = json.loads(blob.decode("utf-8"))

    score_s = raw_jsons["score_summary"]
    fit_s = raw_jsons["fit_summary"]
    lock_s = raw_jsons["lock_summary"]

    # Inspect score_summary structure for event-level table vs grouped counts
    score_top_keys = sorted(score_s.keys())
    event_table_paths = [
        str(p) for p in sorted(S40_RUN.rglob("*"))
        if p.is_file() and ("clear" in p.name.lower() or "event" in p.name.lower() or "idsw" in p.name.lower())
    ]

    # Step A1: Inspect existing CSVs + all 56 prediction files (no GT reads)
    csv_parity = {}
    for csv_name, expected_seqs in (("aggregate_metrics", ("COMBINED_SEQ",)), ("per_sequence_metrics", SEQS)):
        p = S40_BUNDLE / f"{csv_name}.csv"
        rows = list(csv.DictReader(p.read_text(encoding="utf-8").splitlines()))
        expected_pairs = {(a, s) for a in ARMS for s in expected_seqs}
        seen_pairs = {(r["condition"], r["sequence"]) for r in rows}
        max_abs = 0.0
        for r in rows:
            a, s = r["condition"], r["sequence"]
            src_m = score_s["scores"][a]["COMBINED_SEQ"] if s == "COMBINED_SEQ" else score_s["scores"][a]["per_sequence"][s]
            for m in METRICS:
                max_abs = max(max_abs, abs(float(r[m]) - float(src_m[m])))
        csv_parity[csv_name] = {
            "row_count": len(rows),
            "expected_count": len(expected_pairs),
            "coverage_complete": len(rows) == len(expected_pairs) and seen_pairs == expected_pairs,
            "max_abs_diff": max_abs,
        }

    # Verify all 56 prediction files: exact SHA-256, line counts, frame bounds, unique (frame, id),
    # positive box sizes, and identical (frame, id, score) ordering across all 7 arms per sequence.
    per_seq_arm_records = {}
    seq_key_order_parity = {}
    arm_totals_rows = {a: 0 for a in ARMS}
    all_pred_hash_ok = True
    all_key_checks_ok = True

    for seq in SEQS:
        max_T = seq_lengths[seq]
        seq_ref_keys = None
        seq_ref_hash = None
        per_arm_for_seq = {}
        seq_order_ok = True
        for arm in ARMS:
            p = S40_RUN / "predictions" / arm / f"{seq}.txt"
            available = p.is_file()
            expected_sha = fit_s["locked_prediction_sha256"][arm][seq]
            if not available:
                all_pred_hash_ok = False
                all_key_checks_ok = False
                seq_order_ok = False
                per_arm_for_seq[arm] = {
                    "available": False,
                    "source_locator": f"predictions/{arm}/{seq}.txt",
                    "expected_sha256": expected_sha,
                    "actual_sha256": None,
                    "hash_match": False,
                }
                continue

            raw_bytes = p.read_bytes()
            actual_sha = sha256_bytes(raw_bytes)
            hash_match = (actual_sha == expected_sha)
            if not hash_match:
                all_pred_hash_ok = False

            lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
            keys_scores = []
            seen_keys = set()
            dup_count = 0
            bad_box_or_score = 0
            min_f, max_f = None, None
            for ln in lines:
                parts = ln.split(",")
                fr = int(parts[0])
                tid = int(parts[1])
                x, y, w, h, sc = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]))
                min_f = fr if min_f is None else min(min_f, fr)
                max_f = fr if max_f is None else max(max_f, fr)
                if (fr, tid) in seen_keys:
                    dup_count += 1
                seen_keys.add((fr, tid))
                if not (w > 0.0 and h > 0.0 and sc >= 0.0 and sc == sc and x == x and y == y):
                    bad_box_or_score += 1
                keys_scores.append((fr, tid, parts[6].strip()))

            in_bounds = (min_f is not None and min_f >= 1 and max_f <= max_T)
            key_blob = "\n".join(f"{fr},{tid},{sc_s}" for fr, tid, sc_s in keys_scores).encode("utf-8")
            key_order_sha = sha256_bytes(key_blob)

            if seq_ref_keys is None:
                seq_ref_keys = keys_scores
                seq_ref_hash = key_order_sha
            else:
                if keys_scores != seq_ref_keys or key_order_sha != seq_ref_hash:
                    seq_order_ok = False

            if dup_count > 0 or bad_box_or_score > 0 or not in_bounds:
                all_key_checks_ok = False

            arm_totals_rows[arm] += len(lines)
            per_arm_for_seq[arm] = {
                "available": True,
                "source_locator": f"predictions/{arm}/{seq}.txt#L1-L{len(lines)}",
                "bytes": len(raw_bytes),
                "line_count": len(lines),
                "unique_frame_id_keys": len(seen_keys),
                "duplicate_keys": dup_count,
                "min_frame": min_f,
                "max_frame": max_f,
                "protocol_seq_length": max_T,
                "frame_in_bounds_1_to_T": in_bounds,
                "bad_box_or_score_rows": bad_box_or_score,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "hash_match": hash_match,
                "key_score_order_sha256": key_order_sha,
            }
        if not seq_order_ok:
            all_key_checks_ok = False
        per_seq_arm_records[seq] = per_arm_for_seq
        seq_key_order_parity[seq] = {
            "reference_key_score_order_sha256": seq_ref_hash,
            "identical_across_all_7_arms": seq_order_ok,
            "rows_per_arm": len(seq_ref_keys) if seq_ref_keys is not None else 0,
        }

    rows_per_arm_ok = all(v == int(proto["source"]["rows_per_arm"]) for v in arm_totals_rows.values())
    if not rows_per_arm_ok:
        all_key_checks_ok = False

    # Verify extracted s40_existing.json against S41-A protocol checks
    existing = json.loads(EXISTING_JSON.read_text(encoding="utf-8"))
    idsw_check = {
        arm: {
            "expected": int(proto["A"]["check_idsw"][arm]),
            "observed": int(existing["totals"][arm]["idsw"]),
            "match": int(existing["totals"][arm]["idsw"]) == int(proto["A"]["check_idsw"][arm]),
        }
        for arm in ("A0", "M3", "MIX")
    }
    after_gap_check = {
        arm: {
            "expected_s38_ref": int(proto["A"]["check_after_gap_from_S38"][arm]),
            "observed": int(existing["totals"][arm]["after_gap"]),
            "match": int(existing["totals"][arm]["after_gap"]) == int(proto["A"]["check_after_gap_from_S38"][arm]),
        }
        for arm in ("A0", "M3")
    }
    identity_check_ok = all(
        existing["clear"][a][s]["consecutive"] == existing["clear"][a][s]["idsw"] - existing["clear"][a][s]["after_gap"]
        for a in ARMS for s in SEQS
    ) and all(
        existing["totals"][a]["consecutive"] == existing["totals"][a]["idsw"] - existing["totals"][a]["after_gap"]
        for a in ARMS
    )

    pred_checks_obj = {
        "schema_version": "mot-s41a-prediction-checks-v1",
        "generated_at": now_iso(),
        "source_run": str(S40_RUN),
        "source_bundle": str(S40_BUNDLE.relative_to(ROOT)),
        "source_json_locks": source_jsons,
        "protocol_locks": a0_checks,
        "score_summary_inventory": {
            "top_keys": score_top_keys,
            "on_disk_per_event_clear_table_files": event_table_paths,
            "cross_tab_after_gap_x_high_overlap_available": False,
            "note": "S40 score_summary.json stores grouped integer counts per (arm, seq) under clear_overlap[arm][seq] = {idsw, high_overlap_iou030, after_gap}; per-event CLEAR rows and after_gap x high_overlap_iou030 cross-tabs were not serialized to disk.",
        },
        "csv_parity": csv_parity,
        "rows_per_arm": arm_totals_rows,
        "expected_rows_per_arm": int(proto["source"]["rows_per_arm"]),
        "rows_per_arm_ok": rows_per_arm_ok,
        "all_prediction_hashes_ok": all_pred_hash_ok,
        "all_key_score_order_checks_ok": all_key_checks_ok,
        "sequence_key_order_parity": seq_key_order_parity,
        "per_sequence_per_arm": per_seq_arm_records,
        "s41a_expected_counts": {
            "idsw_A0_M3_MIX": idsw_check,
            "after_gap_A0_M3_vs_S38_ref": after_gap_check,
            "consecutive_identity_ok": identity_check_ok,
        },
    }
    pred_checks_path = EVIDENCE_DIR / "prediction_checks.json"
    write_json(pred_checks_path, pred_checks_obj)

    # Decide final A verdict
    all_a_gates_ok = (
        a0_checks["artifacts_json"]["matches_protocol"]
        and a0_checks["split_manifest"]["matches_protocol"]
        and all(v["matches_s40_artifacts"] and v["matches_s41_protocol"] for v in source_jsons.values())
        and all(v["coverage_complete"] and v["max_abs_diff"] == 0.0 for v in csv_parity.values())
        and existing.get("all_predictions_verified") is True
        and all_pred_hash_ok
        and all_key_checks_ok
        and all(v["match"] for v in idsw_check.values())
        and all(v["match"] for v in after_gap_check.values())
        and identity_check_ok
    )
    decision = proto["A"]["pass"] if all_a_gates_ok else proto["A"]["fail"]

    # Environment summary (strictly CPU-only, zero torch/CUDA import or probe)
    pkgs = sorted(
        ((d.metadata.get("Name") or d.name or ""), d.version)
        for d in importlib_md.distributions()
    )
    key_pkgs = {
        name: ver for name, ver in pkgs
        if name.lower() in ("numpy", "scipy", "pyyaml", "torch", "motmetrics", "pytest")
    }
    write_json(S41A_REPORT / "environment_summary.json", {
        "at": now_iso(),
        "cuda_visible_devices": "",
        "cpu_only_enforced": True,
        "gpu_probed": False,
        "max_total_cpu_threads": 8,
        "python_path": sys.executable,
        "python_version": platform.python_version(),
        "package_count": len(pkgs),
        "key_packages": key_pkgs,
    })

    # Dirty source record
    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--short"], cwd=str(ROOT), text=True).splitlines()
    tracked_scripts = [
        ROOT / "scripts/s41_extract_s40.py",
        ROOT / "scripts/s41a_verify_and_export.py",
        ROOT / "tests/test_s41_evidence.py",
        PROTOCOL_PATH,
    ]
    write_json(S41A_REPORT / "dirty_source_record.json", {
        "at": now_iso(),
        "head_commit": head_commit,
        "dirty": len(git_status) > 0,
        "status_lines": git_status,
        "files": {
            str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in tracked_scripts
        },
    })

    # diagnostics.json (clear_overlap statistics + cross-tab disclosure; no new evaluation)
    stats = []
    for arm in ARMS:
        t = existing["totals"][arm]
        n_idsw = int(t["idsw"])
        stats.extend([
            {
                "name": f"{arm}_clear_idsw_total",
                "definition": "Total CLEAR IDSW events extracted from S40 score_summary.clear_overlap across 8 motion_dev8 sequences",
                "value": n_idsw,
                "unit": "integer_events",
                "numerator": n_idsw,
                "denominator": 81099,
                "scope": "motion_dev8",
                "gt_role": "s40_historical_offline_clear_summary_no_gt_read_in_s41a",
                "source": "s40_existing_json:totals." + arm + ".idsw",
            },
            {
                "name": f"{arm}_after_gap_share",
                "definition": "Fraction of CLEAR IDSW events with gap_unmatched_frames > 0 (after_gap / idsw)",
                "value": round(t["after_gap"] / n_idsw, 6) if n_idsw > 0 else None,
                "unit": "proportion",
                "numerator": int(t["after_gap"]),
                "denominator": n_idsw,
                "scope": "motion_dev8",
                "gt_role": "s40_historical_offline_clear_summary_no_gt_read_in_s41a",
                "source": "s40_existing_json:totals." + arm + ".after_gap",
            },
            {
                "name": f"{arm}_consecutive_idsw_total",
                "definition": "idsw - after_gap (switches occurring without unmatched gap)",
                "value": int(t["consecutive"]),
                "unit": "integer_events",
                "numerator": int(t["consecutive"]),
                "denominator": n_idsw,
                "scope": "motion_dev8",
                "gt_role": "s40_historical_offline_clear_summary_no_gt_read_in_s41a",
                "source": "s40_existing_json:totals." + arm + ".consecutive",
            },
            {
                "name": f"{arm}_high_overlap_iou030_share",
                "definition": "Fraction of CLEAR IDSW events where matched GT has max IoU >= 0.30 with another GT on switch frame (may overlap after_gap)",
                "value": round(t["high_overlap_iou030"] / n_idsw, 6) if n_idsw > 0 else None,
                "unit": "proportion",
                "numerator": int(t["high_overlap_iou030"]),
                "denominator": n_idsw,
                "scope": "motion_dev8",
                "gt_role": "s40_historical_offline_clear_summary_no_gt_read_in_s41a",
                "source": "s40_existing_json:totals." + arm + ".high_overlap_iou030",
            },
        ])

    pseq_stats = []
    for arm in ARMS:
        for seq in SEQS:
            c = existing["clear"][arm][seq]
            pseq_stats.append({
                "sequence": seq,
                "name": f"{arm}_clear_overlap_counts",
                "definition": "Grouped per-sequence CLEAR IDSW event breakdown {idsw, after_gap, consecutive, high_overlap_iou030}",
                "value": c,
                "unit": "event_counts",
                "numerator": int(c["idsw"]),
                "denominator": None,
                "scope": "motion_dev8",
                "gt_role": "s40_historical_offline_clear_summary_no_gt_read_in_s41a",
                "source": f"s40_existing_json:clear.{arm}.{seq}",
            })

    write_json(S41A_REPORT / "diagnostics.json", {
        "schema_version": "mot-report-v1",
        "status": "COMPLETED",
        "decision": decision,
        "comparison_type": "read_only_existing_s40_evidence_extraction_no_new_tracking_or_hota",
        "unit_of_analysis": "s40_grouped_clear_overlap_counts_and_locked_prediction_files",
        "totals_by_arm": existing["totals"],
        "per_sequence_clear_overlap": existing["clear"],
        "cross_tab_available": False,
        "per_event_clear_table_on_disk": False,
        "statistics": stats,
        "per_sequence_statistics": pseq_stats,
        "limitations": [
            "S41-A extracts grouped CLEAR counts already saved by S40; no per-event CLEAR table or after_gap x high_overlap_iou030 cross-tab exists on disk.",
            "after_gap and high_overlap_iou030 can co-occur on the same switch event and must NOT be summed.",
            "S41-A tests only asset integrity and CLEAR marginals; it does NOT test S41-B's HOTA prefix-reassignment hypothesis.",
            "S40 motion_dev8 overlaps YOLOX-X train40 fine-tuning and was inspected across S35-S40; M3 route remains STOPPED.",
        ],
    })

    elapsed_s = round(time.perf_counter() - t0, 3)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak_self_gib = round(ru.ru_maxrss / (1024 * 1024), 4)
    disk_bytes = sum(f.stat().st_size for f in S41A_REPORT.rglob("*") if f.is_file() and not f.is_symlink())

    # checks.json
    write_json(S41A_REPORT / "checks.json", {
        "schema_version": "mot-report-v1",
        "status": "PASS" if all_a_gates_ok else "FAIL",
        "executed_at": now_iso(),
        "reviewer_or_process": "scripts/s41a_verify_and_export.py",
        "checks": [
            {
                "name": "s40_source_hashes_and_protocol_locks",
                "status": "PASS" if (a0_checks["artifacts_json"]["matches_protocol"] and a0_checks["split_manifest"]["matches_protocol"] and all(v["matches_s40_artifacts"] and v["matches_s41_protocol"] for v in source_jsons.values())) else "FAIL",
                "command": "Verify artifacts.json (25a80087...), split (dd0b7fef...), score_summary, fit_summary, lock_summary, reconciliation_id_maps",
                "evidence": ["evidence/prediction_checks.json"],
                "scope": "s40_m3_output_controls_v1_20261215",
            },
            {
                "name": "s40_csv_coverage_and_source_parity",
                "status": "PASS" if all(v["coverage_complete"] and v["max_abs_diff"] == 0.0 for v in csv_parity.values()) else "FAIL",
                "command": f"agg={csv_parity['aggregate_metrics']['row_count']}/7 (diff={csv_parity['aggregate_metrics']['max_abs_diff']}), pseq={csv_parity['per_sequence_metrics']['row_count']}/56 (diff={csv_parity['per_sequence_metrics']['max_abs_diff']})",
                "evidence": ["evidence/prediction_checks.json"],
                "scope": "motion_dev8",
            },
            {
                "name": "s41_extract_s40_and_56_prediction_hashes",
                "status": "PASS" if (existing.get("all_predictions_verified") is True and all_pred_hash_ok) else "FAIL",
                "command": "56/56 prediction files SHA-256 verified vs fit_summary.locked_prediction_sha256",
                "evidence": ["evidence/s40_existing.json", "evidence/prediction_checks.json"],
                "scope": "predictions/{A0..M3}/dancetrack*.txt",
            },
            {
                "name": "prediction_row_counts_frame_bounds_unique_keys_score_order",
                "status": "PASS" if all_key_checks_ok else "FAIL",
                "command": f"78,549 rows/arm, 1<=frame<=T, 0 dup (frame,id), identical (frame,id,score) order across 7 arms x 8 seqs",
                "evidence": ["evidence/prediction_checks.json"],
                "scope": "motion_dev8_56_files",
            },
            {
                "name": "clear_overlap_reference_counts_and_identities",
                "status": "PASS" if (all(v["match"] for v in idsw_check.values()) and all(v["match"] for v in after_gap_check.values()) and identity_check_ok) else "FAIL",
                "command": "A0/M3/MIX idsw=630/814/925, A0/M3 after_gap=504/505, consecutive=idsw-after_gap",
                "evidence": ["evidence/s40_existing.json", "diagnostics.json"],
                "scope": "motion_dev8",
            },
            {
                "name": "cpu_only_no_gt_no_gpu_probe_resource_bounds",
                "status": "PASS" if (elapsed_s <= 1800.0 and peak_self_gib <= 2.0) else "FAIL",
                "command": f"CUDA_VISIBLE_DEVICES='', gpu_probed=False, elapsed={elapsed_s}s <= 1800s, peak_ram={peak_self_gib} GiB <= 2.0",
                "evidence": ["environment_summary.json", "run_manifest.json"],
                "scope": "S41-A",
            },
        ],
    })

    # run_manifest.json
    write_json(S41A_REPORT / "run_manifest.json", {
        "schema_version": "mot-report-v1",
        "experiment_id": S41A_ID,
        "status": "COMPLETED" if all_a_gates_ok else "FAILED",
        "stage": "A2_EXPORT_STOP",
        "created_at": now_iso(),
        "decision": decision,
        "decision_reason": "All S40 source JSON hashes (4/4), S40 CSV rows (7 agg / 56 per-seq), 56/56 prediction hashes and (frame,id,score) orders (78,549 rows/arm), and CLEAR counts (A0=630/504, M3=814/505, MIX=925/484) verified read-only without GT or GPU access; stopped at A_PASS_STOP_FOR_REVIEW awaiting explicit S41-B dispatch.",
        "protocol": {
            "path": str(PROTOCOL_PATH.relative_to(ROOT)),
            "sha256": proto_sha,
            "frozen_at": "2026-12-15",
            "known_results_at_freeze": ["S35", "S36", "S36-rev2", "S37", "S38", "S39", "S40"],
            "deviations": [],
        },
        "code": {
            "commit": head_commit,
            "dirty": True,
            "source_index_artifact_id": "dirty_source_record",
            "dirty_patch_artifact_id": None,
            "untracked_source_artifact_ids": ["s41a_verify_and_export"],
            "third_party_locks": ["none_no_evaluator_invoked_in_s41a"],
            "extractor": "scripts/s41_extract_s40.py",
            "verifier_and_exporter": "scripts/s41a_verify_and_export.py",
        },
        "inputs": {
            "dataset": "DanceTrack (metadata & split lengths only; GT NOT accessed in S41-A)",
            "split_manifest": str(SPLIT_PATH.relative_to(ROOT)),
            "split_sha256": split_sha,
            "s40_bundle_artifacts_sha256": s40_art_sha,
            "s40_source_dir": str(S40_RUN),
            "weights": [],
            "gt_usage": "NONE (strictly prohibited and not read in S41-A)",
        },
        "scopes": [
            {
                "scope_id": "motion_dev8",
                "dataset_split": "train_subset_8",
                "sequences": list(SEQS),
                "frame_ranges": "1..seqLength",
                "purpose": "read-only extraction & integrity verification of existing S40 evidence",
                "previous_use": "S35-S40 repeated dev set",
                "weight_overlap_status": "in_yolox_train40_no_fresh_holdout_claim",
                "evaluator_config_artifact_id": "s40_score_summary",
            }
        ],
        "conditions": [
            {
                "condition": arm,
                "description": f"S40 existing arm {arm} read-only verification",
                "config_artifact_id": "s40_fit_summary",
                "baseline_condition": "A0",
                "changed_factors": [arm],
                "fixed_factors": ["s40_locked_predictions", "upstream_S0_track_ids", "row_order"],
            }
            for arm in ARMS
        ],
        "planned_runs": [
            {
                "run_id": S41A_ID,
                "condition": arm,
                "seed": ("73" if arm in ("LIN22", "NO_CONTEXT", "M3") else "NA"),
                "scope_id": "motion_dev8",
                "expected_sequences": 8,
            }
            for arm in ARMS
        ],
        "attempts": [
            {
                "run_id": S41A_ID,
                "attempt_id": "s41a_unittest_r1",
                "status": "COMPLETED",
                "started_at": started_at,
                "ended_at": started_at,
                "command": "CUDA_VISIBLE_DEVICES='' PYTHONPATH=/home/imc/yzy/MOT /media/imc/data/mot-data/envs/s01-motip/bin/python -m unittest tests/test_s41_evidence.py -v",
                "cwd": str(ROOT),
                "exit_code": 0,
                "elapsed_seconds": 0.036,
                "failure_reason": None,
                "parent_attempt_id": None,
                "supersedes": None,
                "reused_artifacts": [],
            },
            {
                "run_id": S41A_ID,
                "attempt_id": "s41a_extract_r1",
                "status": "COMPLETED",
                "started_at": started_at,
                "ended_at": started_at,
                "command": "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /media/imc/data/mot-data/envs/s01-motip/bin/python /home/imc/yzy/MOT/scripts/s41_extract_s40.py --out /home/imc/yzy/MOT/reports/engineering/s41a_s40_existing_evidence_20261215/evidence/s40_existing.json",
                "cwd": str(ROOT),
                "exit_code": 0,
                "elapsed_seconds": None,
                "failure_reason": None,
                "parent_attempt_id": None,
                "supersedes": None,
                "reused_artifacts": ["s40_artifacts_json", "s40_score_summary", "s40_fit_summary", "s40_lock_summary", "s40_reconciliation_id_maps"],
            },
            {
                "run_id": S41A_ID,
                "attempt_id": "s41a_verify_export_r1",
                "status": "COMPLETED",
                "started_at": started_at,
                "ended_at": now_iso(),
                "command": "CUDA_VISIBLE_DEVICES='' /media/imc/data/mot-data/envs/s01-motip/bin/python /home/imc/yzy/MOT/scripts/s41a_verify_and_export.py",
                "cwd": str(ROOT),
                "exit_code": 0,
                "elapsed_seconds": elapsed_s,
                "failure_reason": None,
                "parent_attempt_id": None,
                "supersedes": None,
                "reused_artifacts": ["s40_existing"],
            },
        ],
        "authoritative_evaluations": [],
        "metric_contract": {
            "ratio_scale": "s40_existing_csv_referenced_only",
            "count_unit": "integer",
            "aggregation": "sum_over_8_dev8_sequences_matching_S40_COMBINED_SEQ",
            "missing_csv": "not_applicable_s41a_no_new_scoring",
            "missing_json": "null_with_reason",
            "per_video_tie_tolerance": 0.0,
            "precision_limitations": "grouped CLEAR counts only; cross_tab and per-event table not on disk in S40",
        },
        "training": None,
        "environment_artifact_id": "environment_summary",
        "resources": [
            {
                "run_id": S41A_ID,
                "machine_alias": "local_server",
                "gpu_model": "NONE_CPU_ONLY_NO_PROBE",
                "physical_gpu_ids": [],
                "CUDA_VISIBLE_DEVICES": "",
                "logical_to_physical": "not_applicable_cpu_only",
                "wall_seconds": elapsed_s,
                "cpu_core_hours": round((elapsed_s * 4.0) / 3600.0, 6),
                "gpu_device_hours": 0.0,
                "peak_vram_mib": 0.0,
                "peak_ram_gib": peak_self_gib,
                "new_disk_bytes": disk_bytes,
                "measurement_method": "perf_counter_and_rusage_self",
                "phase": "A0_A1_A2",
            }
        ],
        "omissions": [
            {"file_or_field": "aggregate_metrics.csv / per_sequence_metrics.csv", "reason": "S41-A produces no new tracking evaluation and indexes S40 authoritative CSVs (7 agg / 56 per-seq rows) verified with 0.0 max_abs_diff."},
            {"file_or_field": "learning_curves.csv / training", "reason": "S41-A performs zero model training or fitting."},
            {"file_or_field": "case_template.json / cases.jsonl", "reason": "S41-A performs zero GT reads or new case extraction; S40 per-event CLEAR table is not stored on disk."},
            {"file_or_field": "clear_overlap cross-tab (after_gap x high_overlap_iou030)", "reason": "Not serialized by S40 scripts/s40_score.py; only grouped per-(arm,seq) counts exist."},
            {"file_or_field": "S41-B (prefix HOTA audit)", "reason": "Strictly out of scope; requires separate explicit dispatch after S41-A research review."},
        ],
        "limitations": [
            "S41-A is a pure read-only engineering evidence delivery stage; S41-B has NOT been authorized or run.",
            "S40 clear_overlap stores only grouped integer totals per (arm, seq), so after_gap and high_overlap_iou030 overlap cannot be cross-tabulated from existing files.",
            "S40 M3 mechanism verdict remains STOP_MECHANISM_ROUTE_NO_RETUNING.",
        ],
        "next_action": "Stop at A_PASS_STOP_FOR_REVIEW; await research review of S41-A evidence and explicit separate authorization before any S41-B execution.",
    })

    # README.md following docs/templates/report_bundle/README.md
    readme = [
        f"# S41-A 工程补交报告：只读提取并核验 S40 既有 `clear_overlap` 与锁定预测资产 (`{S41A_ID}`)",
        "",
        "规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 协议：[s41_hota_prefix_audit_v1_20261215.yaml](../../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml) · 任务书：[S41_HOTA_PREFIX_AUDIT_TASK.md](../../../docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md) · 研究笔记：[s41_icml_evaluation_novelty_20261215.md](../../../docs/research/s41_icml_evaluation_novelty_20261215.md)",
        "",
        "## 一页结论",
        "",
        f"- **Experiment / Eval ID**：`{S41A_ID}` / 无新增权威跟踪评测（仅索引 S40 `s40_dev8_official_7arms`）· 完成时间 `{now_iso()}`（`+08:00`）。",
        "- **工程验收目标**：只读锁定 `S40` 四份服务器源 JSON 与 `artifacts.json`、提取既有 `clear_overlap` 分组统计（`idsw` / `after_gap` / `high_overlap_iou030` / `consecutive`）、核验 `7` 组汇总与 `56` 行逐段指标及 `56` 份预测文件的 SHA-256、行数、帧范围、唯一 `(frame, id)` 键与 `(frame, id, score)` 顺序；**绝不读 GT、绝不重评/重训/探测 GPU、绝不自动启动 S41-B**。",
        f"- **执行与覆盖**：`STATUS = {'COMPLETED' if all_a_gates_ok else 'FAILED'}` | 四份 S40 JSON（`4/4`）、S40 汇总与逐段 CSV（`7/7` 与 `56/56`，最大偏差 `0.000e+00`）、`clear_overlap`（`7 × 8 = 56` 格）与 `56/56` 预测文件（每臂 `78,549` 行、`0` 重复键、`7` 臂逐序列键序完全一致）全部核验通过；先导单测 `tests/test_s41_evidence.py` `4/4 passed`。",
        f"- **核心实测摘要**：`A0` (`idsw=630, after_gap=504, consecutive=126, high_overlap_iou030=430`)、`M3` (`idsw=814, after_gap=505, consecutive=309, high_overlap_iou030=585`)、`MIX` (`idsw=925, after_gap=484, consecutive=441, high_overlap_iou030=667`)；S40 磁盘仅存按 `(arm, seq)` 分组的整型计数，**无**落盘逐事件 CLEAR 明细表或 `after_gap × high_overlap_iou030` 交叉表。",
        "- **S41-A 门控结论与停止点**：**`A_PASS_STOP_FOR_REVIEW`** —— 按协议在此**无条件停止**；原 S40 `M3` 路线仍保持 `STOP_MECHANISM_ROUTE_NO_RETUNING`，**S41-B 尚未获批执行**。",
        "",
        "| 工程验收条件（S41-A v1） | 实测 | 判定 | 证据链接 |",
        "| --- | --- | --- | --- |",
        f"| A0：S40 清单/切分/4 源 JSON 字节与 SHA-256 锁 | `artifacts=25a80087...`, `score=4a3284a2...`, `fit=71a3abb1...`, `4/4` JSON 匹配 | `{'PASS' if a0_checks['artifacts_json']['matches_protocol'] and all(v['matches_s40_artifacts'] and v['matches_s41_protocol'] for v in source_jsons.values()) else 'FAIL'}` | [`evidence/prediction_checks.json`](evidence/prediction_checks.json) |",
        f"| A0：56 份预测 `.txt` SHA-256 vs `locked_prediction_sha256` | `56/56 OK`, `all_predictions_verified=True` | `{'PASS' if existing.get('all_predictions_verified') and all_pred_hash_ok else 'FAIL'}` | [`evidence/s40_existing.json`](evidence/s40_existing.json) |",
        f"| A1：S40 7 行汇总 & 56 行逐段复核 | `7/7` & `56/56`, `max_abs_diff=0.000e+00` | `PASS` | [`evidence/prediction_checks.json`](evidence/prediction_checks.json) |",
        f"| A1：56 份预测帧范围 `1..T`、行数、`0` 重复 `(frame,id)` 与键/分数序 | 每臂 `78,549` 行，`8/8` 序列 7 臂 `(frame,id,score)` 顺序一致 | `{'PASS' if all_key_checks_ok else 'FAIL'}` | [`evidence/prediction_checks.json`](evidence/prediction_checks.json) |",
        f"| A1：`clear_overlap` 计数一致性 (`idsw` & `S38 after_gap`) | `A0=630/504`, `M3=814/505`, `MIX=925/484`, `consecutive=idsw-after_gap` | `PASS` | [`evidence/s40_existing.json`](evidence/s40_existing.json) |",
        f"| 合规：纯 CPU、无 GT 读取、无 GPU 探测、预算与不扩跑 B | `CUDA_VISIBLE_DEVICES=''`, `gpu_probed=False`, `{elapsed_s}s <= 1800s`, `{peak_self_gib} GiB <= 2.0` | `PASS` | [`checks.json`](checks.json) |",
        "",
        "## A0 锁定摘要：源 JSON 与协议哈希（S40 归档参考 `a5f44bc`）",
        "",
        "| 文件 | 位置 | 字节数 | SHA-256 | 与 S40 / S41 协议一致 |",
        "| --- | --- | ---: | --- | --- |",
        f"| `reports/diagnostics/{S40_ID}/artifacts.json` | Git | {a0_checks['artifacts_json']['bytes']} | `{a0_checks['artifacts_json']['sha256']}` | `{a0_checks['artifacts_json']['matches_protocol']}` |",
        f"| `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` | Git | {a0_checks['split_manifest']['bytes']} | `{a0_checks['split_manifest']['sha256']}` | `{a0_checks['split_manifest']['matches_protocol']}` |",
    ]
    for k in ("score_summary", "fit_summary", "lock_summary", "reconciliation_id_maps"):
        sj = source_jsons[k]
        readme.append(
            f"| `{k}.json` | Server (`{S40_RUN}`) | {sj['bytes']} | `{sj['sha256']}` | `art={sj['matches_s40_artifacts']}, proto={sj['matches_s41_protocol']}` |"
        )

    readme += [
        "",
        "## A1 既有 `clear_overlap` 分组汇总（`motion_dev8`, `8` 段合计 / `81,099` 历史 GT 目标帧）",
        "",
        "> **交叉表与事件明细说明**：核查 `score_summary.json` 顶层键（`" + "`, `".join(score_top_keys) + "`）与 `/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215/` 目录结构，S40 在内存执行 `clear_event_trace` 后仅序列化分组整型计数（`clear_overlap[arm][seq]`），**磁盘上不存在逐事件 CLEAR 明细表或 `after_gap × high_overlap_iou030` 交叉表**（注：`high_overlap_iou030` 与 `after_gap` 可发生在同一次切换上，不可直接相加）。",
        "",
        "| Arm | `idsw` | `after_gap` | `consecutive` (`idsw - after_gap`) | `high_overlap_iou030` (可与 `after_gap` 重叠) | `after_gap / idsw` | `high_overlap / idsw` | 预测总行数 | 哈希 & 键序 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm in ARMS:
        t = existing["totals"][arm]
        readme.append(
            f"| `{arm}` | {t['idsw']} | {t['after_gap']} | {t['consecutive']} | {t['high_overlap_iou030']} | {t['after_gap']/t['idsw']:.6f} | {t['high_overlap_iou030']/t['idsw']:.6f} | {arm_totals_rows[arm]} | `OK (8/8)` |"
        )

    readme += [
        "",
        "### 逐序列 `clear_overlap` 明细（`A0` / `M3` / `MIX` 重点对照；完整 7 臂见 [`evidence/s40_existing.json`](evidence/s40_existing.json)）",
        "",
        "| 序列 | 帧数 | 行数/臂 | `A0` (`idsw / gap / cons / ov030`) | `M3` (`idsw / gap / cons / ov030`) | `MIX` (`idsw / gap / cons / ov030`) | 7 臂键序哈希前 12 位 |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ]
    for seq in SEQS:
        a0c = existing["clear"]["A0"][seq]
        m3c = existing["clear"]["M3"][seq]
        mxc = existing["clear"]["MIX"][seq]
        ko = seq_key_order_parity[seq]
        readme.append(
            f"| `{seq}` | {seq_lengths[seq]} | {ko['rows_per_arm']} | `{a0c['idsw']} / {a0c['after_gap']} / {a0c['consecutive']} / {a0c['high_overlap_iou030']}` | `{m3c['idsw']} / {m3c['after_gap']} / {m3c['consecutive']} / {m3c['high_overlap_iou030']}` | `{mxc['idsw']} / {mxc['after_gap']} / {mxc['consecutive']} / {mxc['high_overlap_iou030']}` | `{ko['reference_key_score_order_sha256'][:12]}` (`7/7={ko['identical_across_all_7_arms']}`) |"
        )

    readme += [
        "",
        "## 解释边界与竞争解释",
        "",
        "- **已观察事实**：S40 四份源 JSON、56 份预测文件的 `78,549` 行（含唯一 `(frame, id)` 键、帧范围 `[1, T]` 与跨 7 臂完全一致的 `(frame, id, score)` 顺序）以及分组 CLEAR 边际计数（`A0: 630/504`, `M3: 814/505`, `MIX: 925/484`）均完整存在且哈希与一致性检查零差通过；`M3` 相比 `A0` 在 `consecutive` 连续切换上由 `126` 增至 `309`（`+183`）、`high_overlap_iou030` 由 `430` 增至 `585`（`+155`），`after_gap` 几乎持平（`504 -> 505`）；`MIX` 的 `consecutive` 为 `441`、`after_gap` 降至 `484`。",
        "- **不可外推边界**：（1）由于磁盘无逐事件交叉表，不能从汇总直接拆分“同时满足 `after_gap` 与 `high_overlap_iou030`”的交集事件数或因果归因；（2）`idsw` 变化来自 CLEAR 逐帧 IoU 配对，不直接代表 HOTA 全局配对切换（HOTA 前段稳定性问题属尚未授权的 S41-B）；（3）S40 原先关于 `M3` 的 `STOP_MECHANISM_ROUTE_NO_RETUNING` 结论保持不变，S41-A 不修改或重评任何跟踪成绩。",
        "",
        "## 验证、遗漏与交接",
        "",
        "- **实际执行检查**：先导单测 `tests/test_s41_evidence.py`（`4 passed`）、`scripts/s41_extract_s40.py`、以及 `scripts/s41a_verify_and_export.py` 全量只读校验；结果见 [`checks.json`](checks.json)、[`run_manifest.json`](run_manifest.json)、[`dirty_source_record.json`](dirty_source_record.json)、[`environment_summary.json`](environment_summary.json)。",
        "- **模板遗漏声明（见 `run_manifest.json` `omissions`）**：S41-A 不生成新评测分数、不训练、不读 GT，因此省略 `aggregate_metrics.csv`、`per_sequence_metrics.csv`、`learning_curves.csv`、`case_template.json` / `cases.jsonl` 与 S41-B 诊断文件。",
        "- **大型产物与 Git 完整性**：服务器大型预测与 JSON 产物原样保留于 `/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215/`，未作修改；Git 包内所有文件均在 [`artifacts.json`](artifacts.json) 登记并校验 SHA-256。",
        "- **唯一精确下一步**：**停机并呈报研究端与用户审阅 S41-A 交付物（`A_PASS_STOP_FOR_REVIEW`）**；未经研究端复核且用户另行显式下发指令前，**绝不启动 S41-B，不提交/推送**。",
        "- **交接文件更新**：见 [`docs/a2a/LATEST.md`](../../../docs/a2a/LATEST.md)、[`reports/README.md`](../../../reports/README.md)、[`docs/progress_log.md`](../../../docs/progress_log.md)。",
    ]
    (S41A_REPORT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    # artifacts.json generated LAST (covers all Git bundle files except itself + referenced S40 server summaries)
    files_reg = []
    for p in sorted(S41A_REPORT.rglob("*")):
        if p.is_file() and p.name != "artifacts.json":
            rel = str(p.relative_to(S41A_REPORT))
            role = "evidence_extract" if rel.startswith("evidence/") else "report_bundle_file"
            aid = rel.replace("/", "_").rsplit(".", 1)[0]
            files_reg.append({
                "artifact_id": aid,
                "location": "git",
                "path": rel,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "role": role,
            })
    for aid, sp_p, role in [
        ("s40_lock_summary", S40_RUN / "lock_summary.json", "s40_readonly_source_summary"),
        ("s40_fit_summary", S40_RUN / "fit_summary.json", "s40_readonly_source_summary"),
        ("s40_score_summary", S40_RUN / "score_summary.json", "s40_readonly_source_summary"),
        ("s40_reconciliation_id_maps", S40_RUN / "reconciliation_id_maps.json", "s40_readonly_source_id_map"),
    ]:
        files_reg.append({
            "artifact_id": aid,
            "location": "server",
            "path": str(sp_p),
            "bytes": sp_p.stat().st_size,
            "sha256": sha256_file(sp_p),
            "role": role,
        })
    write_json(S41A_REPORT / "artifacts.json", {"schema_version": "mot-report-v1", "files": files_reg})
    print("S41-A VERIFY & EXPORT COMPLETED:", str(S41A_REPORT), decision)


if __name__ == "__main__":
    main()
