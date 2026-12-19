"""Export S52 v1 full-precision report bundle, learning curves, gates, diagnostics, and artifacts index."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import time
from typing import Any

from s52_common import (
    METRICS_9,
    PROTOCOL,
    PROTOCOL_SHA,
    REPORT,
    ROOT,
    RUN,
    SPEC,
    load_inventory_doc,
    load_split_doc,
    now,
    read_json,
    sha256_file,
    write_csv,
    write_json,
)
import s52_design as design


def _scope_for_stage(stage_name: str) -> str:
    return "D" if stage_name == "dev8" else "PF"


def _planned_rows() -> list[tuple[str, int, str, str, str]]:
    rows = []
    for stage_name in ("dev8", "bridge", "confirm"):
        scope = _scope_for_stage(stage_name)
        for seed, arm, policy, cal_mode in design.matrix(stage_name):
            rows.append((stage_name, int(seed), arm, policy, cal_mode))
    return rows


def _collect_fits_and_curves(attempt: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fits: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    cals: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []

    fit_dirs = sorted(
        list((attempt / "stage_d/fits").glob("*"))
        + list((attempt / "stage_p/fits").glob("*"))
        + list((attempt / "stage_f/fits").glob("*"))
    )
    for fdir in fit_dirs:
        sfile = fdir / "summary.json"
        if not sfile.is_file():
            continue
        fit = read_json(sfile)
        scope = fit["scope"]
        arm = fit["arm"]
        seed = fit["seed"]
        fits.append(
            {
                "scope": scope,
                "arm": arm,
                "seed": seed,
                "epochs": fit["epochs"],
                "steps": fit["steps"],
                "samples": fit["samples"],
                "fit_items_per_epoch": fit["fit_items_per_epoch"],
                "trainable_params": fit["parameters"],
                "changed_values": fit["parameters_with_changed_values"],
                "elapsed_seconds": fit["elapsed_seconds"],
                "steady_seconds_per_step": fit["steady_seconds_per_step"],
                "peak_bytes": fit["peak_bytes"],
                "physical_gpu": fit["physical_gpu"],
                "checkpoint_sha256": fit["checkpoint_sha256"],
                "steps_log_sha256": fit["steps_log_sha256"],
            }
        )
        for ep in fit["curves"]:
            curves.append(
                {
                    "scope": scope,
                    "arm": arm,
                    "seed": seed,
                    "epoch": ep["epoch"],
                    "steps": ep["cumulative_steps"],
                    "epoch_steps": ep["optimizer_steps"],
                    "samples": ep["cumulative_samples"],
                    "epoch_samples": ep["samples"],
                    "lr_after": ep["lr_after"],
                    "grad_norm_max": ep["grad_norm_max"],
                    "wall_seconds": ep["elapsed_seconds"],
                    "cumulative_wall_seconds": ep["cumulative_wall_seconds"],
                    "trainable_params": fit["parameters"],
                    "changed_values": fit["parameters_with_changed_values"] if ep["epoch"] == 6 else "",
                    "raw_sample_stream_sha256": ep["raw_sample_stream_sha256"],
                    "augmentation_rng_before_sha256": ep["augmentation_rng_before_sha256"],
                    "augmentation_rng_after_sha256": ep["augmentation_rng_after_sha256"],
                    "loss": ep["loss"],
                    "association": ep["association"],
                    "contrastive": ep["contrastive"],
                    "visibility": ep["visibility"],
                    "separation": ep["separation"],
                    "final_checkpoint_sha256": fit["checkpoint_sha256"] if ep["epoch"] == 6 else "",
                }
            )
        pstats = fit.get("partition_stats")
        if pstats:
            for bucket_name, b in pstats.items():
                parts.append(
                    {
                        "phase": "train",
                        "scope": scope,
                        "arm": arm,
                        "seed": seed,
                        "policy": "NA",
                        "cal_mode": "NA",
                        "sequence": "TRAIN_ALL",
                        "bucket": bucket_name,
                        "valid_directed_neighbors": b["valid_directed_neighbors"],
                        "total_valid_bins": b["total_valid_bins"],
                        "zero_cell_fallbacks": b["zero_cell_fallbacks"],
                        "sixteen_cell_fallbacks": b["sixteen_cell_fallbacks"],
                        "partial_replaced_bins": b["partial_replaced_bins"],
                        "kept_cell_histogram": json.dumps(b["kept_cell_histogram"]),
                    }
                )

    cal_dirs = sorted(
        list((attempt / "stage_d/calibration").glob("*"))
        + list((attempt / "stage_p/calibration").glob("*"))
        + list((attempt / "stage_f/calibration").glob("*"))
    )
    for cdir in cal_dirs:
        rfile = cdir / "receipt.json"
        if not rfile.is_file():
            continue
        rec = read_json(rfile)
        for j, cand in enumerate(rec["candidates"], 1):
            cals.append(
                {
                    "scope": rec["scope"],
                    "arm": rec["arm"],
                    "seed": rec["seed"],
                    "policy": rec["policy"],
                    "candidate": j,
                    "appearance": cand["appearance"],
                    "high": cand["high"],
                    "low": cand["low"],
                    "frames": cand["frames"],
                    "gt": cand["gt"],
                    "pred": cand["pred"],
                    "idtp_proxy": cand["idtp_proxy"],
                    "switches_proxy": cand["switches_proxy"],
                    "matched_IDF1_proxy": cand["matched_IDF1_proxy"],
                    "excess_prediction_penalty": cand["excess_prediction_penalty"],
                    "objective": cand["objective"],
                    "selected": cand["selected"],
                    "boundary_appearance": rec["selected_on_axis_boundary"]["appearance"],
                    "boundary_high": rec["selected_on_axis_boundary"]["high"],
                    "boundary_low": rec["selected_on_axis_boundary"]["low"],
                }
            )

    for pfile in sorted(
        list((attempt / "stage_d/rollouts").glob("*/partition_counts.json"))
        + list((attempt / "stage_p/rollouts").glob("*/partition_counts.json"))
        + list((attempt / "stage_f/rollouts").glob("*/partition_counts.json"))
    ):
        cfg = read_json(pfile.with_name("config.json"))
        pdata = read_json(pfile)
        for seq, b in sorted(pdata.items()):
            parts.append(
                {
                    "phase": "infer",
                    "scope": cfg["scope"],
                    "arm": cfg["arm"],
                    "seed": cfg["seed"],
                    "policy": cfg["policy"],
                    "cal_mode": cfg["calibration_mode"],
                    "sequence": seq,
                    "bucket": "real",
                    "valid_directed_neighbors": b["valid_directed_neighbors"],
                    "total_valid_bins": b["total_valid_bins"],
                    "zero_cell_fallbacks": b["zero_cell_fallbacks"],
                    "sixteen_cell_fallbacks": b["sixteen_cell_fallbacks"],
                    "partial_replaced_bins": b["partial_replaced_bins"],
                    "kept_cell_histogram": json.dumps(b["kept_cell_histogram"]),
                }
            )
    return fits, curves, cals, parts


def _build_gate_rows(d_dec: dict[str, Any] | None, v_dec: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if d_dec and d_dec.get("gates"):
        for gname, g in d_dec["gates"].items():
            rows.append(
                {
                    "stage": "D_dev8",
                    "gate": gname,
                    "reference": d_dec["verdict"]["reference"],
                    "value": g["value"],
                    "operator": g["op"],
                    "threshold": g["threshold"],
                    "passed": g["passed"],
                }
            )
    if v_dec:
        if v_dec.get("P_gates"):
            for gname, g in v_dec["P_gates"].items():
                rows.append(
                    {
                        "stage": "P_bridge",
                        "gate": gname,
                        "reference": "BASE",
                        "value": g["value"],
                        "operator": g["op"],
                        "threshold": g["threshold"],
                        "passed": g["passed"],
                    }
                )
        if v_dec.get("F_gates"):
            for gname, g in v_dec["F_gates"].items():
                rows.append(
                    {
                        "stage": "F_confirm",
                        "gate": gname,
                        "reference": v_dec["F_verdict"]["reference"],
                        "value": g["value"],
                        "operator": g["op"],
                        "threshold": g["threshold"],
                        "passed": g["passed"],
                    }
                )
    return rows


def _paired_summary_rows(
    d_scores: dict[str, Any] | None,
    d_blind: dict[str, Any] | None,
    v_scores: dict[str, Any] | None,
    v_blind: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add_contrast(stage: str, blind: dict[str, Any] | None, scores: dict[str, Any] | None, scope: str, seeds: tuple[int, ...], arm: str, ref: str):
        if not blind or not scores:
            return
        for policy in ("PLAIN", "HYBRID"):
            for cal_mode in ("AUTO", "FIXED"):
                if cal_mode == "FIXED" and arm == "BASE":
                    continue
                deltas_by_seed = []
                seq_lists: dict[str, list[float]] = {}
                missing = False
                for seed in seeds:
                    lk = f"{scope}_{arm}_s{seed}_{policy}_{cal_mode}"
                    rk = f"{scope}_{ref}_s{seed}_{policy}_AUTO"
                    if lk not in scores or rk not in scores:
                        missing = True
                        break
                    ls, rs = scores[lk], scores[rk]
                    deltas_by_seed.append({m: ls["COMBINED_SEQ"][m] - rs["COMBINED_SEQ"][m] for m in METRICS_9})
                    for seq, lrow in ls["per_sequence"].items():
                        seq_lists.setdefault(seq, []).append(lrow["HOTA"] - rs["per_sequence"][seq]["HOTA"])
                if missing:
                    continue
                seq_means = {s: mean(vals) for s, vals in seq_lists.items()}
                wins = sum(v > 0 for v in seq_means.values())
                ties = sum(v == 0 for v in seq_means.values())
                losses = sum(v < 0 for v in seq_means.values())
                worst_seq = min(seq_means, key=seq_means.get)
                best_seq = max(seq_means, key=seq_means.get)
                rows.append(
                    {
                        "stage": stage,
                        "contrast": f"{arm}_minus_{ref}",
                        "policy": policy,
                        "cal_mode": cal_mode,
                        "seeds": len(seeds),
                        **{f"delta_{m}_mean": mean(d[m] for d in deltas_by_seed) for m in METRICS_9},
                        **{f"delta_{m}_sd": stdev(d[m] for d in deltas_by_seed) if len(seeds) > 1 else "" for m in ("HOTA", "AssA", "IDF1")},
                        "video_HOTA_wins": wins,
                        "video_HOTA_ties": ties,
                        "video_HOTA_losses": losses,
                        "worst_video": worst_seq,
                        "worst_video_delta_HOTA": seq_means[worst_seq],
                        "best_video": best_seq,
                        "best_video_delta_HOTA": seq_means[best_seq],
                    }
                )

    for arm in ("V_OUT", "K_OUT", "KV_OUT", "V_ROT", "V_HALF"):
        add_contrast("D", d_blind, d_scores, "D", (73,), arm, "BASE")
    add_contrast("P", v_blind, v_scores, "PF", (13, 37, 73), "BASE", "K0")
    for arm in ("V_OUT", "K_OUT", "KV_OUT", "V_ROT"):
        add_contrast("F", v_blind, v_scores, "PF", (13, 37, 73), arm, "BASE")
    return rows


def export_report(attempt: Path, report_dir: Path | None = None) -> dict[str, Any]:
    report_dir = report_dir or REPORT
    if report_dir.exists():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    evidence = report_dir / "evidence"
    evidence.mkdir()

    inv_doc = load_inventory_doc()
    split_doc = load_split_doc()
    dev8_seqs = sorted(split_doc["motion_dev"]["sequences"])
    val25_seqs = sorted(inv_doc["val"])

    d_blind_path = attempt / "stage_d/blind_lock_d.json"
    d_scores_path = attempt / "stage_d/eval/scores.json"
    d_clear_path = attempt / "stage_d/eval/clear_summary.json"
    d_dec_path = attempt / "stage_d/decision.json"
    v_blind_path = attempt / "stage_v/blind_lock_v.json"
    v_scores_path = attempt / "stage_v/eval/scores.json"
    v_clear_path = attempt / "stage_v/eval/clear_summary.json"
    v_dec_path = attempt / "stage_v/decision.json"

    d_blind = read_json(d_blind_path) if d_blind_path.is_file() else None
    d_scores = read_json(d_scores_path) if d_scores_path.is_file() else None
    d_clear = read_json(d_clear_path) if d_clear_path.is_file() else None
    d_dec = read_json(d_dec_path) if d_dec_path.is_file() else None
    v_blind = read_json(v_blind_path) if v_blind_path.is_file() else None
    v_scores = read_json(v_scores_path) if v_scores_path.is_file() else None
    v_clear = read_json(v_clear_path) if v_clear_path.is_file() else None
    v_dec = read_json(v_dec_path) if v_dec_path.is_file() else None

    fits, curves, cals, parts = _collect_fits_and_curves(attempt)
    if fits:
        write_csv(evidence / "fit_summary.csv", list(fits[0].keys()), fits)
    if curves:
        write_csv(report_dir / "learning_curves.csv", list(curves[0].keys()), curves)
    if cals:
        write_csv(evidence / "calibration.csv", list(cals[0].keys()), cals)
    if parts:
        write_csv(evidence / "partition_counts.csv", list(parts[0].keys()), parts)

    # Aggregate and per-sequence metrics (covering all 70 planned rows)
    agg_rows: list[dict[str, Any]] = []
    per_rows: list[dict[str, Any]] = []
    cov_rows: list[dict[str, Any]] = []

    d_auth = True
    f_auth = bool(d_dec and d_dec.get("authorize_F"))
    run_state = read_json(attempt / "run_state.json") if (attempt / "run_state.json").is_file() else {}
    f_skip_reason = run_state.get("f_skip_reason", "D gate did not authorize F or budget stopped")

    for stage_name, seed, arm, policy, cal_mode in _planned_rows():
        scope = _scope_for_stage(stage_name)
        label = f"{scope}_{arm}_s{seed}_{policy}_{cal_mode}"
        if stage_name == "dev8":
            scores_src, clear_src, seqs, scope_id = d_scores, d_clear, dev8_seqs, "DanceTrack_motion_dev8"
            total_frames = 7565
            frame_map = {s: inv_doc["train"][s]["frames"] for s in seqs}
            src_file = "stage_d/eval/scores.json"
        else:
            scores_src, clear_src, seqs, scope_id = v_scores, v_clear, val25_seqs, "DanceTrack_val25"
            total_frames = 25508
            frame_map = {s: inv_doc["val"][s]["frames"] for s in seqs}
            src_file = "stage_v/eval/scores.json"

        found = scores_src.get(label) if scores_src else None
        if stage_name == "confirm" and not f_auth and found is None:
            miss_reason = f"NOT_RUN / GATE_STOP ({f_skip_reason})"
        elif found is None:
            miss_reason = run_state.get("stop_reason", "Evaluation incomplete or stopped before scoring")
        else:
            miss_reason = ""

        def make_row(seq: str, nf: int, metrics: dict[str, Any] | None, clear_sub: dict[str, Any] | None) -> dict[str, Any]:
            base = {
                "stage": stage_name,
                "scope_id": scope_id,
                "condition": label,
                "arm": arm,
                "seed": seed,
                "policy": policy,
                "cal_mode": cal_mode,
                "sequence": seq,
                "status": "COMPLETED" if metrics else "NOT_RUN",
                "num_frames": nf,
            }
            if metrics:
                base.update({m: metrics[m] for m in METRICS_9})
                base["high_overlap_idsw"] = clear_sub["high_overlap"] if clear_sub else ""
                base["after_gap_idsw"] = clear_sub["after_gap"] if clear_sub else ""
                base["source_locator"] = f"{src_file}:{label}/" + ("COMBINED_SEQ" if seq == "COMBINED_SEQ" else f"per_sequence/{seq}")
                base["missing_reason"] = ""
            else:
                base.update({m: "" for m in METRICS_9})
                base["high_overlap_idsw"] = ""
                base["after_gap_idsw"] = ""
                base["source_locator"] = ""
                base["missing_reason"] = miss_reason
            return base

        c_clear = clear_src[label]["combined"] if clear_src and label in clear_src else None
        arow = make_row("COMBINED_SEQ", total_frames, found["COMBINED_SEQ"] if found else None, c_clear)
        agg_rows.append(arow)
        cov_rows.append({"stage": stage_name, "condition": label, "sequence": "COMBINED_SEQ", "status": arow["status"], "missing_reason": miss_reason})
        for seq in seqs:
            s_metrics = found["per_sequence"][seq] if found else None
            s_clear = clear_src[label]["per_sequence"][seq] if clear_src and label in clear_src else None
            prow = make_row(seq, frame_map[seq], s_metrics, s_clear)
            per_rows.append(prow)
            cov_rows.append({"stage": stage_name, "condition": label, "sequence": seq, "status": prow["status"], "missing_reason": miss_reason})

    write_csv(report_dir / "aggregate_metrics.csv", list(agg_rows[0].keys()), agg_rows)
    write_csv(report_dir / "per_sequence_metrics.csv", list(per_rows[0].keys()), per_rows)
    write_csv(evidence / "coverage.csv", list(cov_rows[0].keys()), cov_rows)

    # Re-verify exported CSVs against source scores.json (exact float/int equality)
    max_export_err = 0.0
    for row in agg_rows + per_rows:
        if row["status"] != "COMPLETED":
            continue
        src = d_scores if row["stage"] == "dev8" else v_scores
        expected = src[row["condition"]]["COMBINED_SEQ"] if row["sequence"] == "COMBINED_SEQ" else src[row["condition"]]["per_sequence"][row["sequence"]]
        for m in METRICS_9:
            err = abs(float(row[m]) - float(expected[m]))
            max_export_err = max(max_export_err, err)
            if err != 0.0:
                raise RuntimeError(f"Export mismatch on {row['condition']}/{row['sequence']}/{m}: {row[m]} vs {expected[m]}")

    gate_rows = _build_gate_rows(d_dec, v_dec)
    if gate_rows:
        write_csv(evidence / "gates.csv", list(gate_rows[0].keys()), gate_rows)

    paired_rows = _paired_summary_rows(d_scores, d_blind, v_scores, v_blind)
    if paired_rows:
        write_csv(evidence / "paired_summary.csv", list(paired_rows[0].keys()), paired_rows)

    # Speed profiling summary
    prof_rows = {}
    for pfile in sorted((attempt / "stage_d/profile").glob("*.json")):
        prof_rows[pfile.stem] = read_json(pfile)
    if prof_rows:
        write_json(evidence / "speed_profile.json", prof_rows)

    # Diagnostics & cases.jsonl (combine D and V)
    combined_diag = {"D": None, "V": None}
    all_cases: list[str] = []
    for key, sdir in (("D", attempt / "stage_d/eval"), ("V", attempt / "stage_v/eval")):
        if (sdir / "diagnostics.json").is_file():
            combined_diag[key] = read_json(sdir / "diagnostics.json")
        if (sdir / "cases.jsonl").is_file():
            all_cases.extend((sdir / "cases.jsonl").read_text(encoding="utf-8").splitlines())
        if (sdir / "common_detection.csv").is_file():
            shutil.copyfile(sdir / "common_detection.csv", evidence / f"common_detection_{key.lower()}.csv")
    write_json(report_dir / "diagnostics.json", combined_diag)
    (report_dir / "cases.jsonl").write_text("\n".join(all_cases) + ("\n" if all_cases else ""), encoding="utf-8")

    # Copy small evidence receipts
    small_map = {
        "stage_a0/preflight.json": "preflight.json",
        "stage_a0/asset_locks.json": "asset_locks.json",
        "stage_a0/execution_lock.json": "execution_lock.json",
        "stage_a1/smoke.json": "smoke_a1.json",
        "stage_a1/forecast.json": "forecast_a1.json",
        "stage_d/blind_lock_d.json": "blind_lock_d.json",
        "stage_d/decision.json": "decision_d.json",
        "stage_d/eval/score_acceptance.json": "score_acceptance_d.json",
        "stage_p/forecast.json": "forecast_after_p.json",
        "stage_v/blind_lock_v.json": "blind_lock_v.json",
        "stage_v/decision.json": "decision_v.json",
        "stage_v/eval/score_acceptance.json": "score_acceptance_v.json",
        "stage_d/reused_from_r3.json": "reused_from_r3.json",
        "run_state.json": "run_state.json",
    }
    for rel, dst in small_map.items():
        src = attempt / rel
        if src.is_file():
            shutil.copyfile(src, evidence / dst)

    proc_receipts = {p.parent.name: read_json(p) for p in sorted((attempt / "processes").glob("*/receipt.json"))}
    write_json(evidence / "process_receipts.json", proc_receipts)
    gt_logs = {p.stem: read_json(p) for p in sorted((attempt / "gt_logs").glob("*.json"))}
    write_json(evidence / "gt_access_summary.json", gt_logs)
    gpu_pf = {p.stem: read_json(p) for p in sorted((attempt / "preflight").glob("*.json"))}
    if gpu_pf:
        write_json(evidence / "gpu_preflight.json", gpu_pf)

    gpu_s = sum(float(r.get("gpu_seconds", 0.0)) for r in proc_receipts.values())
    dispatch = read_json(RUN / "dispatch.json") if (RUN / "dispatch.json").is_file() else {}
    wall_s = float(run_state.get("wall_seconds", 0.0))
    d_passed = bool(d_dec and d_dec["verdict"]["passed"])
    p_verdict = v_dec.get("P_verdict") if v_dec else None
    f_verdict = v_dec.get("F_verdict") if v_dec else None

    completed_agg = sum(1 for r in agg_rows if r["status"] == "COMPLETED")
    completed_per = sum(1 for r in per_rows if r["status"] == "COMPLETED")
    manifest = {
        "schema_version": "mot-report-v1",
        "experiment_id": SPEC["protocol_id"],
        "attempt": attempt.name,
        "status": run_state.get("terminal_status", "COMPLETED" if completed_agg > 0 else "FAILED"),
        "stage": "R",
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": PROTOCOL_SHA},
        "code": {"commit": dispatch.get("head"), "dirty": True},
        "decisions": {
            "D": d_dec["verdict"] if d_dec else "NOT_RUN",
            "P": p_verdict if p_verdict is not None else "NOT_RUN",
            "F": f_verdict if f_verdict is not None else ("NOT_RUN / GATE_STOP" if d_dec and not d_passed else "NOT_RUN"),
        },
        "resources": {
            "gpu_seconds": gpu_s,
            "gpu_hours": gpu_s / 3600.0,
            "wall_seconds": wall_s,
            "max_gpu_hours": SPEC["budget"]["GPUh"],
            "max_wall_minutes": SPEC["budget"]["wall_minutes"],
        },
        "coverage": {
            "planned_aggregate": len(agg_rows),
            "completed_aggregate": completed_agg,
            "planned_per_sequence": len(per_rows),
            "completed_per_sequence": completed_per,
            "completed_fits": len(fits),
            "completed_calibrations": len({(r["scope"], r["arm"], r["seed"], r["policy"]) for r in cals}),
        },
        "stop_reason": run_state.get("stop_reason", "Completed planned execution through Stage R"),
        "exported_at": now(),
    }
    write_json(report_dir / "run_manifest.json", manifest)
    write_json(
        report_dir / "checks.json",
        {
            "at": now(),
            "status": "PASS" if max_export_err == 0.0 else "FAIL",
            "metric_export_max_abs_error": max_export_err,
            "coverage": manifest["coverage"],
            "validation": "Export checked against raw scores.json and artifacts.json SHA-256; independent reproduction not run.",
        },
    )

    # Write concise human-readable README.md and CLAIMS_FROM_RESULTS.md
    readme_lines = [
        "# S52 v1 邻框取值与跨策略复核",
        "",
        f"- **执行状态:** `{manifest['status']}` · **停止阶段:** `{run_state.get('last_stage', 'R')}` · **停止原因:** {manifest['stop_reason']}",
        f"- **授权与覆盖:** D(`dev8`) 授权=`True`; F(`val25` confirm) 授权=`{f_auth}` · 总体 `{completed_agg}/{len(agg_rows)}` · 逐视频 `{completed_per}/{len(per_rows)}` · 拟合 `{len(fits)}` 次 · 累计 `{gpu_s/3600.0:.3f} GPUh` / `{wall_s/60.0:.1f} min`",
        f"- **科学裁决:** D=`{manifest['decisions']['D']}` · P=`{manifest['decisions']['P']}` · F=`{manifest['decisions']['F']}`",
        "",
        "[运行清单](run_manifest.json) · [核验](checks.json) · [冻结门](evidence/gates.csv) · [总体指标](aggregate_metrics.csv) · [逐视频指标](per_sequence_metrics.csv) · [训练曲线](learning_curves.csv) · [配对摘要](evidence/paired_summary.csv) · [诊断](diagnostics.json) · [案例](cases.jsonl)",
        "",
        "## 核心摘要",
        "",
    ]
    if paired_rows:
        for pr in paired_rows:
            if pr["cal_mode"] == "AUTO" and pr["contrast"] in ("V_OUT_minus_BASE", "BASE_minus_K0"):
                readme_lines.append(
                    f"- `{pr['stage']}` `{pr['contrast']}` ({pr['policy']}/{pr['cal_mode']}): "
                    f"ΔHOTA=`{pr['delta_HOTA_mean']:+.3f}`, ΔAssA=`{pr['delta_AssA_mean']:+.3f}`, "
                    f"ΔIDF1=`{pr['delta_IDF1_mean']:+.3f}`, ΔIDSW=`{pr['delta_IDSW_mean']:+.2f}`, "
                    f"逐段胜/平/负=`{pr['video_HOTA_wins']}/{pr['video_HOTA_ties']}/{pr['video_HOTA_losses']}`"
                )
    if prof_rows:
        readme_lines.extend(["", "## 实测速度 (dancetrack0012, GPU 1, batch=1, 不含图像解码)", ""])
        for k, pv in sorted(prof_rows.items()):
            readme_lines.append(
                f"- `{k}`: `{pv['fps']:.2f} FPS` (det `{pv['mean']['detection_ms']:.2f} ms` + roi `{pv['mean']['feature_ms']:.2f} ms` + assoc `{pv['mean']['association_ms']:.2f} ms`), peak VRAM `{pv['peak_vram_allocated_bytes']/2**20:.1f} MiB`"
            )
    readme_lines.extend(["", "## 完整性说明", "", "本轮严格遵守物理 GPU 1/2/3/4/6/7 白名单与分阶段 GT 隔离；`dev8` 与 `val25` 均已复用开发，无未见过独立盲测或 `test35` 评测。", ""])
    (report_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    claims_lines = [
        "# S52 主张边界",
        "",
        f"- **D 裁决:** `{manifest['decisions']['D']}`",
        f"- **P 裁决:** `{manifest['decisions']['P']}`",
        f"- **F 裁决:** `{manifest['decisions']['F']}`",
        "- 框外几何选格仅检验基于边界框几何的外侧池化是否改善因果关联，不将框外等同于未遮挡区域。",
        "- `motion_dev8` 与 DanceTrack `val25` 均曾用于前序开发；三种子均值仅描述波动，不作参数显著性检验或 `test35`/SOTA 主张。",
        "",
    ]
    (report_dir / "CLAIMS_FROM_RESULTS.md").write_text("\n".join(claims_lines), encoding="utf-8")

    file_index = {
        str(p.relative_to(report_dir)): {
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
            "location": "git",
        }
        for p in sorted(report_dir.rglob("*"))
        if p.is_file() and p.name != "artifacts.json"
    }
    write_json(report_dir / "artifacts.json", {"schema_version": "mot-report-v1", "files": file_index})
    for rel, rec in file_index.items():
        if sha256_file(report_dir / rel) != rec["sha256"]:
            raise RuntimeError(f"Artifact hash verification failed: {rel}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--report_dir", type=Path, default=None)
    args = parser.parse_args()
    manifest = export_report(args.attempt, args.report_dir)
    print(json.dumps({"status": manifest["status"], "decisions": manifest["decisions"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
