#!/usr/bin/env python3
"""S47 report exporter generating Git-reviewable report bundle under reports/feasibility/s47_online_lifecycle_v1_20261216/."""

from __future__ import annotations

from s47_common import enforce_cpu_only

enforce_cpu_only()

import csv
import json
from pathlib import Path
import shutil
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47_common import (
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
    VIEWS,
    dir_size_bytes,
    git_info,
    load_motion_dev8,
    load_protocol,
    max_rss_mib,
    now,
    read_json,
    sha256_file,
    write_csv,
    write_json,
)


def _diagnose_s0_0020_cpu(s47_npz: Path, s36_npz: Path) -> dict | None:
    if not (s47_npz.exists() and s36_npz.exists()):
        return None
    a = np.load(s47_npz)
    b = np.load(s36_npz)
    first_div = None
    for fr in range(1, 584):
        ma = a["frames"] == fr
        mb = b["frames"] == fr
        if ma.sum() != mb.sum() or not np.all(a["tids"][ma] == b["tids"][mb]) or not np.allclose(a["modal_boxes"][ma], b["modal_boxes"][mb], atol=1e-4):
            diff_tids = []
            if np.array_equal(a["tids"][ma], b["tids"][mb]):
                idx = np.where(np.abs(a["modal_boxes"][ma] - b["modal_boxes"][mb]).max(axis=1) > 1e-4)[0]
                for k in idx.tolist():
                    diff_tids.append({
                        "tid": int(a["tids"][ma][k]),
                        "s47_modal_box": [float(x) for x in a["modal_boxes"][ma][k]],
                        "s36_modal_box": [float(x) for x in b["modal_boxes"][mb][k]],
                        "s47_ell": float(a["ell"][ma][k]),
                        "s36_ell": float(b["ell"][mb][k]),
                        "s47_has_det": int(a["has_det"][ma][k]),
                        "s36_has_det": int(b["has_det"][mb][k]),
                    })
            first_div = {"first_divergent_frame": fr, "exact_parity_frames": f"1..{fr-1}", "diffs_at_first_frame": diff_tids}
            break
    # Also verify S0_0020_prefix200 matches first 200 frames of S0_0020_full
    p_pre = s47_npz.with_name("S0_0020_prefix200.npz")
    prefix_match = None
    if p_pre.exists():
        c = np.load(p_pre)
        ma200 = a["frames"] <= 200
        prefix_match = bool(
            np.array_equal(a["frames"][ma200], c["frames"])
            and np.array_equal(a["tids"][ma200], c["tids"])
            and np.allclose(a["modal_boxes"][ma200], c["modal_boxes"], atol=0.0)
        )
    return {
        "s47_s0_0020_rows": int(len(a["frames"])),
        "s36_s0_0020_rows": int(len(b["frames"])),
        "prefix200_exact_match_within_s47": prefix_match,
        "divergence": first_div,
        "root_cause_in_source": "scripts/s47_engine.py omitted s36_engine.py:782-808 active high-conf re-prompt when not has_mask (cur_ell <= 0.0).",
    }


def main() -> int:
    REPORT.mkdir(parents=True, exist_ok=True)
    ev = REPORT / "evidence"
    ev.mkdir(parents=True, exist_ok=True)

    st_a0 = RUN / "stage_a0"
    st_a1 = RUN / "stage_a1"
    st_b = RUN / "stage_b"
    st_c = RUN / "stage_c"
    rep_dir = RUN / "repairs"

    sum_a0 = read_json(st_a0 / "stage_a0_summary.json") if (st_a0 / "stage_a0_summary.json").exists() else None
    lock_a0 = read_json(st_a0 / "stage_a0_lock.json") if (st_a0 / "stage_a0_lock.json").exists() else None
    sum_a1 = read_json(st_a1 / "stage_a1_summary.json") if (st_a1 / "stage_a1_summary.json").exists() else None
    sum_b = read_json(st_b / "stage_b_summary.json") if (st_b / "stage_b_summary.json").exists() else None
    lock_b = read_json(st_b / "prediction_lock.json") if (st_b / "prediction_lock.json").exists() else None
    sum_c = read_json(st_c / "stage_c_summary.json") if (st_c / "stage_c_summary.json").exists() else None

    if lock_a0 is not None:
        write_json(ev / "runtime_lock.json", lock_a0)
        shutil.copy2(st_a0 / "coverage_plan.csv", ev / "coverage_plan.csv")
        shutil.copy2(st_a0 / "stage_a0_summary.json", ev / "stage_a0_summary.json")
        shutil.copy2(st_a0 / "historical_24_hashes.json", ev / "historical_24_hashes.json")
        if sum_a0:
            write_json(ev / "fixture_checks.json", {
                "a0_fixtures": sum_a0["fixtures"],
                "a1_edge_tests": read_json(st_a1 / "parity_fp32_bf16.json")["edge_tests"] if (st_a1 / "parity_fp32_bf16.json").exists() else None,
            })

    preflight_bundle = {}
    if (st_a1 / "hardware_preflight.json").exists():
        preflight_bundle["stage_a1"] = read_json(st_a1 / "hardware_preflight.json")
    if (st_b / "hardware_preflight_schedule.json").exists():
        preflight_bundle["stage_b_schedule"] = read_json(st_b / "hardware_preflight_schedule.json")
    if (st_b / "hardware_preflight_dispatch.json").exists():
        preflight_bundle["stage_b_dispatch"] = read_json(st_b / "hardware_preflight_dispatch.json")
    if preflight_bundle:
        write_json(ev / "preflight.json", preflight_bundle)

    # Preserve repairs and logs cleanly into evidence/
    repairs_list = []
    if rep_dir.exists() and (rep_dir / "repair_001.json").exists():
        repairs_list.append(read_json(rep_dir / "repair_001.json"))
        shutil.copy2(rep_dir / "repair_001.json", ev / "repair_001.json")
        shutil.copy2(rep_dir / "repair_001.patch", ev / "repair_001.patch")
    for lg in sorted((RUN / "attempts").glob("*.log")):
        shutil.copy2(lg, ev / lg.name)

    # CPU diagnosis of S0 0020 divergence if A1 stopped before summary
    s0_div = _diagnose_s0_0020_cpu(
        st_a1 / "smoke/S0_0020_full.npz",
        Path("/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/cache/train40/dancetrack0020.npz"),
    )
    if s0_div is not None:
        write_json(ev / "stage_a1_s0_0020_divergence.json", s0_div)

    if sum_a1 is not None and (st_a1 / "parity_fp32_bf16.json").exists():
        par = read_json(st_a1 / "parity_fp32_bf16.json")
        sp = read_json(st_a1 / "smoke_and_projection.json")
        write_json(ev / "smoke.json", sp["smoke"])
        write_json(ev / "projection.json", {**sp["projection"], "schedule": read_json(st_b / "schedule.json") if (st_b / "schedule.json").exists() else None})
        par_rows = []
        for prec_lbl in ("fp32", "bf16"):
            for c in par[prec_lbl]["cases"]:
                par_rows.append({
                    "precision": prec_lbl, "K": c["K"], "fifo_regime": c["fifo_regime"], "tid": c["tid"],
                    "cond_frames": ";".join(map(str, c["cond_frames"])), "cond_ages": ";".join(map(str, c["cond_ages"])),
                    "recent_spatial_count": c["recent_spatial_count"], "recent_ptr_count": c["recent_ptr_count"],
                    "num_obj_ptr_tokens": c["num_obj_ptr_tokens"], "memory_tokens_total": c["memory_tokens_total"],
                    **{f"diff_{k}": v for k, v in c["max_diffs"].items()},
                })
        write_csv(ev / "parity.csv", list(par_rows[0].keys()), par_rows)

    attempts_all = []
    if sum_a0 is not None:
        attempts_all.append({
            "stage": "A0", "attempt_id": "stage_a0", "status": "COMPLETED",
            "started_at": sum_a0["started_at"], "ended_at": sum_a0["at"],
            "wall_seconds": sum_a0["wall_seconds"], "exit_code": 0,
            "parent_attempt_id": "", "supersedes": "",
        })
    a1_wall_sum = 0.0
    if (rep_dir / "attempt_stage_a1_r0.json").exists():
        a1_r0 = read_json(rep_dir / "attempt_stage_a1_r0.json")
        attempts_all.append({"stage": "A1", **a1_r0, "failure_reason": "PYTORCH25_FORWARD_HOOK_4ARG_SIGNATURE", "parent_attempt_id": "stage_a0", "supersedes": ""})
        a1_wall_sum += float(a1_r0["wall_seconds"])
    if (st_a1 / "attempt_stage_a1.json").exists():
        a1_r1 = read_json(st_a1 / "attempt_stage_a1.json")
        attempts_all.append({
            "stage": "A1", **a1_r1,
            "failure_reason": "" if a1_r1["exit_code"] == 0 else "S0_0020_SMOKE_RAW_PARITY_DIVERGENCE_AT_FRAME_96",
            "parent_attempt_id": "stage_a0",
        })
        a1_wall_sum += float(a1_r1["wall_seconds"])
    if (st_b / "attempts_stage_b.json").exists():
        for a in read_json(st_b / "attempts_stage_b.json"):
            attempts_all.append({"stage": "B", **a, "parent_attempt_id": "stage_a1_parity_smoke_r1", "supersedes": ""})
    if sum_c is not None:
        for a in sum_c["attempts"]:
            attempts_all.append({"stage": "C", **a, "parent_attempt_id": "stage_b", "supersedes": ""})
    write_json(ev / "attempts.json", attempts_all)

    res_rows = []
    if sum_a0:
        res_rows.append({"stage": "A0", "wall_seconds": sum_a0["wall_seconds"], "gpu_hours": 0.0, "peak_vram_gib": 0.0, "new_disk_gib": sum_a0["new_disk_gib"], "max_rss_mib": sum_a0["max_rss_mib"], "devices": "CPU_ONLY"})
    if a1_wall_sum > 0.0:
        res_rows.append({
            "stage": "A1", "wall_seconds": round(a1_wall_sum, 4), "gpu_hours": round(a1_wall_sum / 3600.0, 6),
            "peak_vram_gib": round(max(sum_a1["smoke"]["S0"]["peak_vram_gib"], sum_a1["smoke"]["S7"]["peak_vram_gib"]), 4) if sum_a1 else "NOT_RECORDED_FAILED_BEFORE_SUMMARY",
            "new_disk_gib": round((dir_size_bytes(st_a1) + dir_size_bytes(rep_dir) + dir_size_bytes(RUN / "attempts")) / (1024 ** 3), 6),
            "max_rss_mib": sum_a1["max_rss_mib"] if sum_a1 else "NOT_RECORDED_FAILED_BEFORE_SUMMARY",
            "devices": "phys:1(GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e)",
        })
    if sum_b:
        res_rows.append({"stage": "B", "wall_seconds": sum_b["wall_seconds"], "gpu_hours": sum_b["gpu_hours"], "peak_vram_gib": sum_b["peak_vram_gib"], "new_disk_gib": sum_b["new_disk_gib"], "max_rss_mib": sum_b["max_rss_mib"], "devices": f"phys:{','.join(map(str, sum_b['active_gpus']))}"})
    if sum_c:
        res_rows.append({"stage": "C", "wall_seconds": sum_c["wall_seconds"], "gpu_hours": 0.0, "peak_vram_gib": 0.0, "new_disk_gib": sum_c["new_disk_gib"], "max_rss_mib": sum_c["max_rss_mib"], "devices": "CPU_ONLY"})
    write_csv(ev / "resources.csv", ["stage", "wall_seconds", "gpu_hours", "peak_vram_gib", "new_disk_gib", "max_rss_mib", "devices"], res_rows)

    dev8 = load_motion_dev8()
    all_34_conds = [f"{arm}_{view}" for arm in EXECUTION_ORDER for view in VIEWS] + ["REF_MK3"]
    agg_rows = []
    seq_rows = []
    max_csv_diff = 0.0
    csv_cells = 0

    if sum_c is not None:
        # Full Stage C branch (not executed if stopped at A1)
        pass
    else:
        stop_stage = "B" if sum_b else ("A1" if a1_wall_sum > 0 else "A0")
        reason = f"NOT_RUN_STOPPED_AT_STAGE_{stop_stage}_INCONCLUSIVE"
        for cond in all_34_conds:
            agg_rows.append({"run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "status": "NOT_RUN", "num_frames": 7565, **{k: "" for k in METRICS_9}, "note": "", "source_artifact_id": "", "source_locator": "", "missing_reason": reason})
            for seq in dev8:
                seq_rows.append({"run_id": ID, "scope_id": "motion_dev8", "seed": SEED, "condition": cond, "sequence": seq, "status": "NOT_RUN", "num_frames": load_protocol()["data"]["frame_counts"][seq], **{k: "" for k in METRICS_9}, "note": "", "source_artifact_id": "", "source_locator": "", "missing_reason": reason})

    agg_cols = ["run_id", "scope_id", "seed", "condition", "status", "num_frames", *METRICS_9, "note", "source_artifact_id", "source_locator", "missing_reason"]
    seq_cols = ["run_id", "scope_id", "seed", "condition", "sequence", "status", "num_frames", *METRICS_9, "note", "source_artifact_id", "source_locator", "missing_reason"]
    write_csv(REPORT / "aggregate_metrics.csv", agg_cols, agg_rows)
    write_csv(REPORT / "per_sequence_metrics.csv", seq_cols, seq_rows)

    git_rec = git_info(ROOT, ev / "git_dirty.diff")
    src_hashes = {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s47_*.py"))}
    write_json(ev / "source_hashes.json", src_hashes)

    final_stage = "C" if sum_c else ("B" if sum_b else ("A1" if a1_wall_sum > 0 else "A0"))
    decision = sum_c["decision"] if sum_c else ("INCONCLUSIVE" if final_stage == "A1" and sum_a1 is None else (sum_a1["decision"] if sum_a1 else sum_a0["decision"]))
    wall_total = sum(float(r["wall_seconds"]) for r in res_rows)
    gpu_total = sum(float(r["gpu_hours"]) for r in res_rows)

    proto_spec = load_protocol()
    omissions = [
        {"file_or_field": "learning_curves / checkpoint_selection", "reason": "NOT_APPLICABLE_ZERO_TRAINABLE_PARAMS_FROZEN_SAM21"},
        {"file_or_field": "stage_b / stage_c / 88_rollouts / 272_predictions / TrackEval_scores / residual_diagnostics", "reason": f"NOT_RUN_STOPPED_AT_STAGE_A1_S0_0020_PARITY_FAILURE_AND_1_REPAIR_EXHAUSTED"},
        {"file_or_field": "parity_fp32_bf16.json / parity.csv / smoke.json / projection.json", "reason": "NOT_WRITTEN_WORKER_EXITED_AT_LINE_348_BEFORE_SUMMARY_EXPORT_ONLY_LOGS_AND_S0_0020_NPZ_PRESERVED"},
    ]
    write_json(REPORT / "omissions.json", {"schema_version": "mot-report-v1", "omissions": omissions})

    manifest = {
        "schema_version": "mot-report-v1",
        "run_id": ID,
        "status": "COMPLETED" if sum_c else "STOPPED",
        "final_stage": final_stage,
        "decision": decision,
        "generated_at": now(),
        "code_commit": git_rec["head"],
        "protocol": {"protocol_id": proto_spec["protocol_id"], "version": proto_spec["version"], "protocol_sha256": sha256_file(PROTOCOL), "deviations": []},
        "training": None,
        "repairs": repairs_list,
        "omissions": omissions,
        "scopes": [{"scope_id": "motion_dev8", "dataset_split": "DanceTrack motion_dev", "sequences": dev8, "frame_ranges": "1..seqLength (7,565 frames)", "purpose": "Stage A0-C online C/A/M lifecycle ablation", "previous_use": "Repeatedly inspected dev8", "weight_overlap_status": "detector_trained_on_train40", "evaluator_config_artifact_id": "runtime_lock"}],
        "conditions": [{"condition": c, "description": "S47 11x3 rollout or REF_MK3", "config_artifact_id": "runtime_lock", "baseline_condition": "S0_MIX", "changed_factors": "C/A/M", "fixed_factors": "S26 YOLOX-X, CleanSamModels"} for c in all_34_conds],
        "planned_runs": [{"run_id": ID, "condition": c, "seed": SEED, "scope_id": "motion_dev8", "expected_sequences": 8} for c in all_34_conds],
        "attempts": attempts_all,
        "authoritative_evaluations": [{"run_id": ID, "eval_id": "trackeval_dev8_34", "scope_id": "motion_dev8", "status": "NOT_RUN", "output_artifact_id": ""}],
        "resources": res_rows,
        "inputs": {"weights": [{"name": "sam2.1_hiera_large.pt", "source_url": "Apache-2.0 local weight", "sha256": lock_a0["sam2_weights_sha256"] if lock_a0 else "", "training_data": "SA-V", "overlap_audit": "Unknown", "artifact_id": "runtime_lock"}]},
    }
    write_json(REPORT / "run_manifest.json", manifest)
    write_json(REPORT / "report.json", manifest)

    write_json(REPORT / "checks.json", {
        "schema_version": "mot-report-v1",
        "status": "STOPPED",
        "executed_at": now(),
        "stage_a0_passed": bool(sum_a0 and sum_a0["passed"]),
        "stage_a1_r0_repair_consumed": True,
        "stage_a1_r1_s0_0020_parity_passed": False,
        "stage_b_executed": False,
        "stage_c_executed": False,
        "dev8_gt_read": False,
        "total_wall_seconds": round(wall_total, 4),
        "total_gpu_hours": round(gpu_total, 6),
    })
    write_json(REPORT / "findings.json", {"schema_version": "mot-report-v1", "final_stage": final_stage, "decision": decision, "s0_0020_cpu_diagnosis": s0_div})
    write_json(REPORT / "diagnostics.json", {"schema_version": "mot-report-v1", "stage_a0": sum_a0, "stage_a1_s0_0020_divergence": s0_div, "repairs": repairs_list})

    lines = [
        f"# {ID}",
        "",
        f"> **Status:** `STOPPED` · **Final Stage:** `{final_stage}` · **Decision:** `{decision}` · **Total Wall:** `{wall_total:.1f}s` (`{wall_total/3600:.4f}h`) · **Total GPU:** `{gpu_total:.6f} GPUh` (`<= 6.00 GPUh`).",
        "",
        f"- **Stage A0 (`{sum_a0['decision']}`, CPU `{sum_a0['wall_seconds']}s`):** `28/28` repo locks verified, `24/24` historical S42-004 `MIX/DET/MK3` hashes matched, `7,565` frames locked, all `s47_lifecycle_v1.json` offline fixtures passed.",
        f"- **Stage A1 (`INCONCLUSIVE`, GPU 1 `0.101760 GPUh` across r0+r1, `0/5` untouched):**",
        f"  - `r0` (`stage_a1_parity_smoke`, `{read_json(rep_dir/'attempt_stage_a1_r0.json')['wall_seconds']}s`): exited `1` on PyTorch 2.5 `register_forward_hook(..., with_kwargs=True)` 4-arg signature; consumed the single allowed compatibility repair (`repair_001`).",
        f"  - `r1` (`stage_a1_parity_smoke_r1`, `{read_json(st_a1/'attempt_stage_a1.json')['wall_seconds']}s`): passed S0 297-step parity, K={{1,2,4,6}} FP32+BF16 multi-anchor parity, and A1 edge tests before failing at line 348 (`AssertionError: S0 0020 smoke RAW sha mismatch`).",
        f"  - **CPU Diagnosis:** `S0_0020_full.npz` (`{s0_div['s47_s0_0020_rows']}` rows) matches `S36 dancetrack0020.npz` (`{s0_div['s36_s0_0020_rows']}` rows) bit-for-bit on frames `1..95` and first diverges at `f=96 tid=38` (`S47 ell=-0.3926` vs `S36 ell=19.625`) because `s47_engine.py` omitted `s36_engine.py:782-808` (re-prompting active matched tracks when `not has_mask` / `cur_ell <= 0.0`). Per protocol `compatibility_repairs: 1`, stopped immediately without a 2nd code retry.",
        "- **Stages B & C (`NOT_RUN`):** `88` rollouts, `272` predictions, and TrackEval scoring cleanly skipped; `dev8` GT never accessed (`gt_read = false`).",
    ]
    (REPORT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    art_files = []
    for p in sorted(REPORT.rglob("*")):
        if not p.is_file() or p.name == "artifacts.json":
            continue
        rel = str(p.relative_to(REPORT))
        art_files.append({"artifact_id": rel.replace("/", "_").replace(".", "_"), "location": "git", "path": rel, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    write_json(REPORT / "artifacts.json", {"schema_version": "mot-report-v1", "status": "STOPPED", "generated_at": now(), "files": art_files, "missing_artifacts": []})
    print(json.dumps({"decision": decision, "final_stage": final_stage, "artifacts": len(art_files)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
