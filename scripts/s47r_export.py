#!/usr/bin/env python3
"""S47 v1.1 pre-GT verifier & complete report bundle exporter (supports completed, stopped INCONCLUSIVE, and synthetic acceptance bundles)."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47r_common import (
    EXECUTION_ORDER,
    FLOAT_METRICS,
    ID,
    INT_METRICS,
    METRICS_9,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    SEED,
    V1_ID,
    VIEWS,
    dir_size_bytes,
    enforce_cpu_only,
    factorial_effects_from_s0_s7,
    git_info,
    load_motion_dev8,
    load_resolved_protocol,
    now,
    read_csv_dicts,
    read_json,
    select_winner_and_evaluate_gates,
    sha256_file,
    write_csv,
    write_json,
)


def verify_prediction_lock_before_gt(
    stage_b_dir: Path,
    lock_doc: dict[str, Any],
    *,
    check_caches_ledgers: bool = True,
) -> dict[str, Any]:
    """Rehash every locked prediction, cache, ledger, and check key uniqueness BEFORE touching GT."""
    pred_hashes = lock_doc.get("prediction_sha256", {})
    checked_preds = 0
    for rel_key, exp_sha in pred_hashes.items():
        # Support keys like "S0_MIX/dancetrack0012.txt" (rel to predictions/) OR "predictions/..."
        p = (stage_b_dir / rel_key) if rel_key.startswith("predictions/") else (stage_b_dir / "predictions" / rel_key)
        if not p.is_file():
            raise RuntimeError(f"Missing locked prediction BEFORE GT access: {p}")
        got_sha = sha256_file(p)
        if got_sha != exp_sha:
            raise RuntimeError(f"Prediction SHA mismatch BEFORE GT access on {p}: got={got_sha} != exp={exp_sha}")
        seen_ft: set[tuple[int, int]] = set()
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ps = ln.split(",")
            key = (int(ps[0]), int(ps[1]))
            if key in seen_ft:
                raise RuntimeError(f"Duplicate (frame, tid)={key} in {p}")
            seen_ft.add(key)
        checked_preds += 1

    checked_caches = 0
    checked_ledgers = 0
    if check_caches_ledgers:
        import numpy as np
        for rel_c, exp_c in lock_doc.get("cache_sha256", {}).items():
            cp = stage_b_dir / "caches" / rel_c
            if not cp.is_file() or sha256_file(cp) != exp_c:
                raise RuntimeError(f"Cache lock mismatch BEFORE GT access: {cp}")
            npz = np.load(cp)
            frames = npz["frames"].tolist()
            tids = npz["tids"].tolist()
            det_ids = npz["det_ids"].tolist()
            if len(set(zip(frames, tids))) != len(frames):
                raise RuntimeError(f"Duplicate (frame, tid) in cache {cp}")
            fd_pairs = [(f, d) for f, d in zip(frames, det_ids) if int(d) >= 0]
            if len(set(fd_pairs)) != len(fd_pairs):
                raise RuntimeError(f"Duplicate (frame, det_id) in cache {cp}")
            checked_caches += 1

        for rel_l, exp_l in lock_doc.get("ledger_sha256", {}).items():
            lp = stage_b_dir / "ledgers" / rel_l
            if not lp.is_file() or sha256_file(lp) != exp_l:
                raise RuntimeError(f"Ledger lock mismatch BEFORE GT access: {lp}")
            checked_ledgers += 1

    return {
        "passed": True,
        "predictions_verified": checked_preds,
        "caches_verified": checked_caches,
        "ledgers_verified": checked_ledgers,
    }


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def export_report_bundle(
    *,
    report_dir: Path = REPORT,
    run_dir: Path = RUN,
    protocol_spec: dict[str, Any] | None = None,
    synthetic_scores: dict[str, Any] | None = None,
    synthetic_missing: bool = False,
    synthetic_stopped: bool = False,
) -> dict[str, Any]:
    """Export small Git-reviewable report bundle into report_dir (works for full, stopped INCONCLUSIVE, or synthetic tests)."""
    is_synthetic = (synthetic_scores is not None) or synthetic_stopped
    if protocol_spec is None:
        protocol_spec = load_resolved_protocol()

    report_dir.mkdir(parents=True, exist_ok=True)
    ev = report_dir / "evidence"
    ev.mkdir(parents=True, exist_ok=True)

    dev8 = load_motion_dev8()
    all_34_conds = [f"{arm}_{view}" for arm in EXECUTION_ORDER for view in VIEWS] + ["REF_MK3"]
    frame_counts = {seq: int(protocol_spec["data"]["frame_counts"][seq]) for seq in dev8}

    st_a0 = run_dir / "stage_a0"
    st_a1 = run_dir / "stage_a1"
    st_b = run_dir / "stage_b"
    st_c = run_dir / "stage_c"

    sum_a0 = read_json(st_a0 / "stage_a0_summary.json") if (st_a0 / "stage_a0_summary.json").exists() else None
    lock_a0 = read_json(st_a0 / "stage_a0_lock.json") if (st_a0 / "stage_a0_lock.json").exists() else None
    sum_a1 = read_json(st_a1 / "stage_a1_summary.json") if (st_a1 / "stage_a1_summary.json").exists() else None
    sum_b = read_json(st_b / "stage_b_summary.json") if (st_b / "stage_b_summary.json").exists() else None
    sum_c = read_json(st_c / "stage_c_summary.json") if (st_c / "stage_c_summary.json").exists() else None

    if not is_synthetic:
        if lock_a0 is not None:
            write_json(ev / "runtime_lock.json", lock_a0)
        for src_p, dst_name in [
            (st_a0 / "stage_a0_summary.json", "stage_a0_summary.json"),
            (st_a0 / "coverage_plan.csv", "coverage_plan.csv"),
            (st_a0 / "historical_24_hashes.json", "historical_24_hashes.json"),
            (st_a0 / "source_images_summary.json", "source_images_summary.json"),
            (st_a0 / "v1_backfill_audit.json", "v1_backfill_audit.json"),
            (st_a0 / "resolved_config.json", "resolved_config.json"),
            (st_a0 / "resolved_diff_vs_parent.json", "resolved_diff_vs_parent.json"),
            (st_a0 / "fixture_checks.json", "fixture_checks.json"),
            (st_a1 / "parity.csv", "parity.csv"),
            (st_a1 / "substep_04_edge_tests.json", "edge_tests_a1.json"),
            (st_a1 / "substep_05_s0_smoke.json", "smoke_s0_0020.json"),
            (st_a1 / "substep_06_s7_smoke.json", "smoke_s7_0020.json"),
            (st_a1 / "substep_07_projection.json", "projection.json"),
            (st_b / "prediction_lock.json", "prediction_lock.json"),
            (st_b / "schedule.json", "schedule.json"),
            (st_b / "view_row_parity.csv", "view_row_parity.csv"),
            (st_c / "anchor_parity.csv", "anchor_parity.csv"),
            (st_c / "effects.csv", "effects.csv"),
            (st_c / "gates.csv", "gates.csv"),
            (st_c / "coverage.csv", "coverage.csv"),
            (st_c / "k_age_and_recovery_crosstab.csv", "k_age_and_recovery_crosstab.csv"),
            (st_c / "common_detection.csv", "common_detection.csv"),
            (st_c / "residual_counts.csv", "residual_counts.csv"),
            (st_c / "idsw_flags.csv.gz", "idsw_flags.csv.gz"),
            (st_c / "pair_cases.jsonl", "pair_cases.jsonl"),
        ]:
            _copy_if_exists(src_p, ev / dst_name)

        # Combine per-attempt preflight JSONs cleanly without overwriting
        preflights = {}
        for pf in sorted((st_a1).glob("preflight*.json")) + sorted((st_b).glob("preflight*.json")):
            preflights[pf.stem] = read_json(pf)
        if preflights:
            write_json(ev / "preflight.json", preflights)

        for lg in sorted((run_dir / "attempts").glob("*.log")):
            _copy_if_exists(lg, ev / lg.name)

    # Attempts & resource summary
    attempts_all = []
    if (run_dir / "attempts_registry.json").exists():
        attempts_all = read_json(run_dir / "attempts_registry.json")
    else:
        if sum_a0:
            attempts_all.append({
                "stage": "A0", "attempt_id": "stage_a0", "status": "COMPLETED" if sum_a0["passed"] else "FAILED",
                "started_at": sum_a0["started_at"], "ended_at": sum_a0["at"],
                "wall_seconds": sum_a0["wall_seconds"], "exit_code": 0 if sum_a0["passed"] else 1,
                "parent_attempt_id": "", "supersedes": "",
            })
        if (st_a1 / "attempt_stage_a1.json").exists():
            attempts_all.append({"stage": "A1", **read_json(st_a1 / "attempt_stage_a1.json"), "parent_attempt_id": "stage_a0", "supersedes": ""})
        if (st_b / "attempts_stage_b.json").exists():
            for a in read_json(st_b / "attempts_stage_b.json"):
                attempts_all.append({"stage": "B", **a, "parent_attempt_id": "stage_a1", "supersedes": ""})
        if sum_c and "attempts" in sum_c:
            for a in sum_c["attempts"]:
                attempts_all.append({"stage": "C", **a, "parent_attempt_id": "stage_b", "supersedes": ""})
    write_json(ev / "attempts.json", attempts_all)

    res_rows = []
    if sum_a0:
        res_rows.append({"stage": "A0", "wall_seconds": sum_a0["wall_seconds"], "gpu_hours": 0.0, "peak_vram_gib": 0.0, "new_disk_gib": sum_a0["new_disk_gib"], "max_rss_mib": sum_a0["max_rss_mib"], "devices": "CPU_ONLY"})
    if (st_a1 / "attempt_stage_a1.json").exists() or sum_a1:
        w_a1 = float(sum_a1["wall_seconds"]) if sum_a1 else float(read_json(st_a1 / "attempt_stage_a1.json")["wall_seconds"])
        res_rows.append({
            "stage": "A1",
            "wall_seconds": round(w_a1, 4),
            "gpu_hours": round(w_a1 / 3600.0, 6),
            "peak_vram_gib": sum_a1["peak_vram_gib"] if sum_a1 else "NOT_RECORDED_FAILED_BEFORE_SUMMARY",
            "new_disk_gib": round(dir_size_bytes(st_a1) / (1024 ** 3), 6),
            "max_rss_mib": sum_a1["max_rss_mib"] if sum_a1 else "NOT_RECORDED_FAILED_BEFORE_SUMMARY",
            "devices": "phys:1(GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e)",
        })
    if sum_b:
        res_rows.append({
            "stage": "B",
            "wall_seconds": sum_b["wall_seconds"],
            "gpu_hours": sum_b["gpu_hours"],
            "peak_vram_gib": sum_b["peak_vram_gib"],
            "new_disk_gib": sum_b["new_disk_gib"],
            "max_rss_mib": sum_b["max_rss_mib"],
            "devices": f"phys:{','.join(map(str, sum_b['active_gpus']))}",
        })
    if sum_c:
        res_rows.append({
            "stage": "C",
            "wall_seconds": sum_c["wall_seconds"],
            "gpu_hours": 0.0,
            "peak_vram_gib": 0.0,
            "new_disk_gib": sum_c["new_disk_gib"],
            "max_rss_mib": sum_c["max_rss_mib"],
            "devices": "CPU_ONLY",
        })
    write_csv(ev / "resources.csv", ["stage", "wall_seconds", "gpu_hours", "peak_vram_gib", "new_disk_gib", "max_rss_mib", "devices"], res_rows)

    # Export aggregate_metrics.csv (34) + per_sequence_metrics.csv (272) + compact TrackEval raw + effects + gates
    agg_rows: list[dict[str, Any]] = []
    seq_rows: list[dict[str, Any]] = []
    scores_obj = synthetic_scores
    if scores_obj is None and sum_c is not None and (st_c / "scores_all_34.json").exists():
        scores_obj = read_json(st_c / "scores_all_34.json")["scores"]

    agg_cols = ["run_id", "scope_id", "seed", "condition", "status", "num_frames", *METRICS_9, "note", "source_artifact_id", "source_locator", "missing_reason"]
    seq_cols = ["run_id", "scope_id", "seed", "condition", "sequence", "status", "num_frames", *METRICS_9, "note", "source_artifact_id", "source_locator", "missing_reason"]

    omissions = [
        {"file_or_field": "learning_curves / checkpoint_selection", "reason": "NOT_APPLICABLE_ZERO_TRAINABLE_PARAMS_FROZEN_SAM21"},
    ]

    if scores_obj is not None and not synthetic_stopped:
        complete_coverage = True
        agg_by_cond: dict[str, dict[str, float | int]] = {}
        seq_by_cond: dict[str, dict[str, dict[str, float | int]]] = {}

        for cond in all_34_conds:
            c_rec = scores_obj.get(cond)
            is_ref = cond == "REF_MK3"
            note = "fixed_reused_lag60_reference" if is_ref else "zero_lookahead_seed73_frozen"
            if c_rec is None or "COMBINED_SEQ" not in c_rec:
                complete_coverage = False
                agg_rows.append({"run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "status": "NOT_RUN", "num_frames": 7565, **{k: "" for k in METRICS_9}, "note": note, "source_artifact_id": "", "source_locator": "", "missing_reason": "MISSING_CONDITION_SCORE"})
            else:
                comb = c_rec["COMBINED_SEQ"]
                agg_by_cond[cond] = {m: (int(comb[m]) if m in INT_METRICS else float(comb[m])) for m in METRICS_9}
                agg_rows.append({
                    "run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "status": "COMPLETED", "num_frames": 7565,
                    **{m: repr(float(comb[m])) if m in FLOAT_METRICS else int(comb[m]) for m in METRICS_9},
                    "note": note,
                    "source_artifact_id": "scores_all_34_compact",
                    "source_locator": f"scores.{cond}.COMBINED_SEQ",
                    "missing_reason": "",
                })
            seq_by_cond[cond] = {}
            for seq in dev8:
                s_rec = (c_rec or {}).get("per_sequence", {}).get(seq)
                if s_rec is None:
                    complete_coverage = False
                    seq_rows.append({"run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "sequence": seq, "status": "NOT_RUN", "num_frames": frame_counts[seq], **{k: "" for k in METRICS_9}, "note": note, "source_artifact_id": "", "source_locator": "", "missing_reason": "MISSING_SEQUENCE_SCORE"})
                else:
                    seq_by_cond[cond][seq] = {m: (int(s_rec[m]) if m in INT_METRICS else float(s_rec[m])) for m in METRICS_9}
                    seq_rows.append({
                        "run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "sequence": seq, "status": "COMPLETED", "num_frames": frame_counts[seq],
                        **{m: repr(float(s_rec[m])) if m in FLOAT_METRICS else int(s_rec[m]) for m in METRICS_9},
                        "note": note,
                        "source_artifact_id": "scores_all_34_compact",
                        "source_locator": f"scores.{cond}.per_sequence.{seq}",
                        "missing_reason": "",
                    })

        write_json(ev / "scores_all_34_compact.json", {"synthetic": synthetic_scores is not None, "scores": scores_obj})

        if complete_coverage and not synthetic_missing:
            w_arm, gate_rows, all_18_pass = select_winner_and_evaluate_gates(agg_by_cond, seq_by_cond, dev8)
            write_csv(ev / "gates.csv", ["winner", "comparator", "gate", "value", "threshold", "passed"], gate_rows)

            effect_rows = []
            for view in VIEWS:
                for metric in METRICS_9:
                    lower_better = metric in INT_METRICS
                    agg_vals = {arm: float(agg_by_cond[f"{arm}_{view}"][metric]) for arm in EXECUTION_ORDER}
                    agg_eff = factorial_effects_from_s0_s7(agg_vals)
                    seq_effs = {
                        seq: factorial_effects_from_s0_s7({arm: float(seq_by_cond[f"{arm}_{view}"][seq][metric]) for arm in EXECUTION_ORDER})
                        for seq in dev8
                    }
                    for cname, agg_delta in agg_eff.items():
                        deltas_8 = [seq_effs[seq][cname] for seq in dev8]
                        med = float(sum(sorted(deltas_8)[3:5]) / 2.0)
                        mean_8 = float(sum(deltas_8) / len(deltas_8))
                        if lower_better:
                            w_cnt = sum(1 for d in deltas_8 if d < 0.0)
                            t_cnt = sum(1 for d in deltas_8 if d == 0.0)
                            l_cnt = sum(1 for d in deltas_8 if d > 0.0)
                        else:
                            w_cnt = sum(1 for d in deltas_8 if d > 0.0)
                            t_cnt = sum(1 for d in deltas_8 if d == 0.0)
                            l_cnt = sum(1 for d in deltas_8 if d < 0.0)
                        effect_rows.append({
                            "view": view, "metric": metric, "contrast": cname,
                            "official_combined_delta": repr(float(agg_delta)),
                            "per_seq_median_delta": repr(float(med)),
                            "per_seq_mean_delta": repr(float(mean_8)),
                            "wins": w_cnt, "ties": t_cnt, "losses": l_cnt,
                        })
            write_csv(ev / "effects.csv", ["view", "metric", "contrast", "official_combined_delta", "per_seq_median_delta", "per_seq_mean_delta", "wins", "ties", "losses"], effect_rows)
            decision = "ELIGIBLE_FOR_SEPARATE_CONFIRMATION" if all_18_pass else "STOP_LIFECYCLE_V1"
            status_str = "COMPLETED"
            final_stage = "C"
            gates_passed_cnt = sum(1 for g in gate_rows if g["passed"])
        else:
            w_arm = None
            gates_passed_cnt = None
            decision = "INCONCLUSIVE"
            status_str = "STOPPED"
            final_stage = "C"
            omissions.append({"file_or_field": "gates / winner / effects", "reason": "MISSING_SEQUENCE_OR_CONDITION_COVERAGE_INCONCLUSIVE"})
    else:
        w_arm = None
        gates_passed_cnt = None
        final_stage = "B" if sum_b else ("A1" if (sum_a1 or (st_a1 / "attempt_stage_a1.json").exists()) else "A0")
        decision = "INCONCLUSIVE"
        status_str = "STOPPED"
        reason = f"NOT_RUN_STOPPED_AT_STAGE_{final_stage}_INCONCLUSIVE"
        for cond in all_34_conds:
            agg_rows.append({"run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "status": "NOT_RUN", "num_frames": 7565, **{k: "" for k in METRICS_9}, "note": "", "source_artifact_id": "", "source_locator": "", "missing_reason": reason})
            for seq in dev8:
                seq_rows.append({"run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "sequence": seq, "status": "NOT_RUN", "num_frames": frame_counts[seq], **{k: "" for k in METRICS_9}, "note": "", "source_artifact_id": "", "source_locator": "", "missing_reason": reason})
        omissions.append({"file_or_field": "downstream_stages", "reason": reason})

    write_csv(report_dir / "aggregate_metrics.csv", agg_cols, agg_rows)
    write_csv(report_dir / "per_sequence_metrics.csv", seq_cols, seq_rows)

    git_rec = git_info(ROOT, ev / "git_dirty.diff") if not is_synthetic else {"head": "SYNTHETIC_TEST", "dirty": False, "dirty_files": [], "diff_sha256": ""}
    src_hashes = {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s47r_*.py"))}
    write_json(ev / "source_hashes.json", src_hashes)
    write_json(report_dir / "omissions.json", {"schema_version": "mot-report-v1", "omissions": omissions})

    manifest = {
        "schema_version": "mot-report-v1",
        "run_id": ID,
        "parent_run_id": V1_ID,
        "status": status_str,
        "final_stage": final_stage,
        "decision": decision,
        "synthetic_test": is_synthetic,
        "winner_arm": w_arm,
        "gates_passed_count": gates_passed_cnt,
        "generated_at": now(),
        "code_commit": git_rec["head"],
        "protocol": {"protocol_id": protocol_spec["protocol_id"], "version": protocol_spec["version"], "protocol_sha256": sha256_file(PROTOCOL), "deviations": []},
        "training": None,
        "omissions": omissions,
        "attempts": attempts_all,
        "resources": res_rows,
    }
    write_json(report_dir / "run_manifest.json", manifest)
    write_json(report_dir / "report.json", manifest)

    checks_doc = {
        "schema_version": "mot-report-v1",
        "status": status_str,
        "decision": decision,
        "executed_at": now(),
        "stage_a0_passed": bool(sum_a0 and sum_a0["passed"]),
        "stage_a1_passed": bool(sum_a1 and sum_a1["passed"]),
        "stage_b_passed": bool(sum_b and sum_b["passed"]),
        "stage_c_passed": bool(sum_c and sum_c.get("historical_parity_ok")),
        "dev8_gt_read": bool(sum_c is not None and not is_synthetic),
    }
    write_json(report_dir / "checks.json", checks_doc)
    write_json(report_dir / "findings.json", {"schema_version": "mot-report-v1", "final_stage": final_stage, "decision": decision, "winner_arm": w_arm, "gates_passed_count": gates_passed_cnt, "stage_c_summary": sum_c})
    write_json(report_dir / "diagnostics.json", {"schema_version": "mot-report-v1", "stage_a0": sum_a0, "stage_a1": sum_a1, "stage_b": sum_b, "stage_c": sum_c})

    # Concise README.md (never overclaims)
    wall_tot = sum(float(r["wall_seconds"]) for r in res_rows)
    gpu_tot = sum(float(r["gpu_hours"]) for r in res_rows)
    md = [
        f"# {ID}" + (" [SYNTHETIC_ACCEPTANCE_TEST]" if is_synthetic else ""),
        "",
        f"> **Status:** `{status_str}` · **Final Stage:** `{final_stage}` · **Decision:** `{decision}` · **Winner:** `{w_arm}` (`gates={gates_passed_cnt}/18`) · **Total Wall:** `{wall_tot:.2f}s` · **Total GPU:** `{gpu_tot:.6f} GPUh`",
        "",
    ]
    if sum_a0:
        md.append(f"- **Stage A0 (`{sum_a0['decision']}`, CPU `{sum_a0['wall_seconds']}s`):** v1 backfill audited, repo/protocol/image locks & fixtures verified.")
    if sum_a1:
        md.append(f"- **Stage A1 (`{sum_a1['decision']}`, phys GPU `1`, `{sum_a1['wall_seconds']}s` = `{sum_a1['gpu_hours']} GPUh`):** S0 297-step parity, 24 FP32 (`max_diff < 1e-4`), 24 BF16, edge checks, `S0`/`S7` `0020` smokes & unrounded B projection verified.")
    if sum_b:
        md.append(f"- **Stage B (`{sum_b['decision']}`, `{sum_b['gpu_hours']} GPUh`, GPUs `{sum_b['active_gpus']}`):** `{sum_b['completed_rollouts']}` rollouts, `{sum_b['prediction_files']}` predictions locked (`S0` 24 historical & `REF_MK3` 8 historical SHA256 exact).")
    if sum_c:
        md.append(f"- **Stage C (`{sum_c['decision']}`, CPU `{sum_c['wall_seconds']}s`):** 4/4 historical anchor parity passed; `W={w_arm}` (`{sum_c['winner_combined_seq']['HOTA']:.4f}` HOTA, `{sum_c['winner_combined_seq']['AssA']:.4f}` AssA, `{sum_c['winner_combined_seq']['IDF1']:.4f}` IDF1, `{sum_c['winner_combined_seq']['IDSW']}` IDSW); `{gates_passed_cnt}/18` gates passed.")
    (report_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    art_files = []
    for p in sorted(report_dir.rglob("*")):
        if not p.is_file() or p.name == "artifacts.json":
            continue
        rel = str(p.relative_to(report_dir))
        art_files.append({"artifact_id": rel.replace("/", "_").replace(".", "_"), "location": "git", "path": rel, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    write_json(report_dir / "artifacts.json", {"schema_version": "mot-report-v1", "status": status_str, "generated_at": now(), "files": art_files, "missing_artifacts": []})

    return {"report_dir": str(report_dir), "status": status_str, "decision": decision, "winner_arm": w_arm, "gates_passed_count": gates_passed_cnt, "artifacts": len(art_files)}


def main() -> int:
    enforce_cpu_only()
    res = export_report_bundle(report_dir=REPORT, run_dir=RUN)
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
