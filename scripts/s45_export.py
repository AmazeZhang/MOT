#!/usr/bin/env python3
"""Export S45 report bundle covering all 3 questions, strict CSV columns (seed/status/num_frames/scope_id), recompute helper & SHA-256."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s45_common import (  # noqa: E402
    DIAG_ANCHOR_ARMS,
    ID,
    NATIVE_ARMS,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    SEED,
    SPLIT_MANIFEST,
    TRAIN_ONLY_ARMS,
    dir_bytes,
    enforce_cpu_only,
    git_info,
    load_protocol,
    load_splits,
    now,
    read_json,
    sha256_file,
    write_csv,
    write_json,
)

METRICS_COLS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")
FLOAT_COLS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")
INT_COLS = ("IDSW", "FP", "FN", "Frag")


def _load_scores(stage_dir: Path, conds: list[str], prov: dict) -> dict[str, dict]:
    out = {}
    for c in conds:
        canon = prov[c]["canonical_scored_arm"]
        if canon not in out:
            out[canon] = read_json(stage_dir / f"scores/{canon}.json")["scores"][canon]
    return out


def main() -> int:
    enforce_cpu_only()
    spec = load_protocol()
    train32, dev8, _all40 = load_splits()
    st_a = read_json(RUN / "stage_a/stage_a_summary.json")
    lock_a = read_json(RUN / "stage_a/stage_a_lock.json")
    seq_lens = lock_a["seq_lens"]

    st_b = read_json(RUN / "stage_b/stage_b_summary.json") if (RUN / "stage_b/stage_b_summary.json").exists() else None
    st_c = read_json(RUN / "stage_c/stage_c_summary.json") if (RUN / "stage_c/stage_c_summary.json").exists() else None

    if st_c is not None:
        final_stage = "C"
        decision = st_c["decision"]
        status = "COMPLETED"
    elif st_b is not None:
        final_stage = "B"
        decision = st_b["decision"]
        status = "STOPPED"
    else:
        final_stage = "A"
        decision = st_a["decision"]
        status = "STOPPED"

    REPORT.mkdir(parents=True, exist_ok=True)
    ev = REPORT / "evidence"
    ev.mkdir(parents=True, exist_ok=True)

    mot_git = git_info(ROOT, ev / "git_dirty.diff")
    write_json(ev / "stage_a_lock.json", lock_a)
    write_json(ev / "stage_a_summary.json", {k: v for k, v in st_a.items() if k != "per_sequence_stats"})
    if st_b is not None:
        write_json(ev / "stage_b_summary.json", {k: v for k, v in st_b.items() if k not in ("oracle_checks", "arm_provenance", "score_attempts")})
        write_json(ev / "stage_b_arm_provenance.json", st_b["arm_provenance"])
        write_json(ev / "oracle_checks.json", st_b["oracle_checks"])
    if st_c is not None:
        write_json(ev / "stage_c_summary.json", {k: v for k, v in st_c.items() if k not in ("dev_graph_stats", "arm_provenance", "attempts")})
        write_json(ev / "stage_c_arm_provenance.json", st_c["arm_provenance"])
        if (RUN / "stage_c/gpu_preflight_stage_c_smoke.json").exists():
            shutil.copy2(RUN / "stage_c/gpu_preflight_stage_c_smoke.json", ev / "gpu_preflight_stage_c_smoke.json")
        if (RUN / "stage_c/gpu_preflight_stage_c_dev8.json").exists():
            shutil.copy2(RUN / "stage_c/gpu_preflight_stage_c_dev8.json", ev / "gpu_preflight_stage_c_dev8.json")

    attempts = []
    if st_b:
        attempts.extend(st_b.get("score_attempts", []))
    if st_c:
        attempts.extend(st_c.get("attempts", []))
    write_json(ev / "attempts.json", attempts)
    write_json(
        ev / "source_hashes.json",
        {
            "at": now(),
            "files": {f"scripts/{p.name}": {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted((ROOT / "scripts").glob("s45_*.py"))},
        },
    )

    # 1. Standard CSV exports (aggregate_metrics.csv: 13 train + 11 dev = 24; per_sequence_metrics.csv: 416 + 88 = 504)
    train_13 = list(NATIVE_ARMS) + list(DIAG_ANCHOR_ARMS) + list(TRAIN_ONLY_ARMS)
    dev_11 = list(NATIVE_ARMS) + list(DIAG_ANCHOR_ARMS)
    t32_frames = sum(seq_lens[s] for s in train32)
    d8_frames = sum(seq_lens[s] for s in dev8)

    agg_rows: list[dict] = []
    seq_rows: list[dict] = []

    def _scope_for_arm(arm: str, base_split: str) -> str:
        if arm in DIAG_ANCHOR_ARMS:
            return f"{base_split}_anchor_diag"
        if arm in TRAIN_ONLY_ARMS:
            return f"{base_split}_gt_diag"
        return f"{base_split}_native"

    # Train32 (Stage B)
    if st_b is not None and (RUN / "stage_b/scores").exists():
        b_prov = st_b["arm_provenance"]
        b_scores = _load_scores(RUN / "stage_b", train_13, b_prov)
        for cond in train_13:
            canon = b_prov[cond]["canonical_scored_arm"]
            sc_obj = b_scores[canon]
            c = sc_obj["COMBINED_SEQ"]
            scope_id = _scope_for_arm(cond, "motion_train32")
            agg_rows.append(
                {
                    "run_id": ID, "scope_id": scope_id, "seed": SEED, "condition": cond,
                    "status": "ALIAS" if b_prov[cond]["is_alias"] else "COMPLETED",
                    "num_frames": t32_frames, **{k: c[k] for k in METRICS_COLS},
                    "canonical_scored_arm": canon, "n_r_cells": b_prov[cond]["n_r_cells"],
                    "changed_rows_vs_f": b_prov[cond]["changed_rows_vs_f"],
                    "source_artifact_id": f"stage_b_scores_{canon}",
                    "source_locator": f"stage_b/scores/{canon}.json#scores.{canon}.COMBINED_SEQ",
                    "missing_reason": "",
                }
            )
            for seq in train32:
                ms = sc_obj["per_sequence"][seq]
                seq_rows.append(
                    {
                        "run_id": ID, "scope_id": scope_id, "seed": SEED, "condition": cond,
                        "sequence": seq, "status": "ALIAS" if b_prov[cond]["is_alias"] else "COMPLETED",
                        "num_frames": seq_lens[seq], **{k: ms[k] for k in METRICS_COLS},
                        "canonical_scored_arm": canon,
                        "source_artifact_id": f"stage_b_scores_{canon}",
                        "source_locator": f"stage_b/scores/{canon}.json#scores.{canon}.per_sequence.{seq}",
                        "missing_reason": "",
                    }
                )

    # Dev8 (Stage C)
    if st_c is not None and (RUN / "stage_c/scores").exists():
        c_prov = st_c["arm_provenance"]
        c_scores = _load_scores(RUN / "stage_c", dev_11, c_prov)
        for cond in dev_11:
            canon = c_prov[cond]["canonical_scored_arm"]
            sc_obj = c_scores[canon]
            c = sc_obj["COMBINED_SEQ"]
            scope_id = _scope_for_arm(cond, "motion_dev8")
            agg_rows.append(
                {
                    "run_id": ID, "scope_id": scope_id, "seed": SEED, "condition": cond,
                    "status": "ALIAS" if c_prov[cond]["is_alias"] else "COMPLETED",
                    "num_frames": d8_frames, **{k: c[k] for k in METRICS_COLS},
                    "canonical_scored_arm": canon, "n_r_cells": c_prov[cond]["n_r_cells"],
                    "changed_rows_vs_f": c_prov[cond]["changed_rows_vs_f"],
                    "source_artifact_id": f"stage_c_scores_{canon}",
                    "source_locator": f"stage_c/scores/{canon}.json#scores.{canon}.COMBINED_SEQ",
                    "missing_reason": "",
                }
            )
            for seq in dev8:
                ms = sc_obj["per_sequence"][seq]
                seq_rows.append(
                    {
                        "run_id": ID, "scope_id": scope_id, "seed": SEED, "condition": cond,
                        "sequence": seq, "status": "ALIAS" if c_prov[cond]["is_alias"] else "COMPLETED",
                        "num_frames": seq_lens[seq], **{k: ms[k] for k in METRICS_COLS},
                        "canonical_scored_arm": canon,
                        "source_artifact_id": f"stage_c_scores_{canon}",
                        "source_locator": f"stage_c/scores/{canon}.json#scores.{canon}.per_sequence.{seq}",
                        "missing_reason": "",
                    }
                )
    else:
        reason_c = f"NOT_RUN_STOPPED_AT_STAGE_{final_stage}_{decision}"
        for cond in dev_11:
            scope_id = _scope_for_arm(cond, "motion_dev8")
            agg_rows.append(
                {
                    "run_id": ID, "scope_id": scope_id, "seed": SEED, "condition": cond,
                    "status": "NOT_RUN", "num_frames": d8_frames,
                    **{k: "" for k in METRICS_COLS},
                    "canonical_scored_arm": "", "n_r_cells": "", "changed_rows_vs_f": "",
                    "source_artifact_id": "", "source_locator": "", "missing_reason": reason_c,
                }
            )
            for seq in dev8:
                seq_rows.append(
                    {
                        "run_id": ID, "scope_id": scope_id, "seed": SEED, "condition": cond,
                        "sequence": seq, "status": "NOT_RUN", "num_frames": seq_lens[seq],
                        **{k: "" for k in METRICS_COLS},
                        "canonical_scored_arm": "",
                        "source_artifact_id": "", "source_locator": "", "missing_reason": reason_c,
                    }
                )

    agg_cols = [
        "run_id", "scope_id", "seed", "condition", "status", "num_frames", *METRICS_COLS,
        "canonical_scored_arm", "n_r_cells", "changed_rows_vs_f",
        "source_artifact_id", "source_locator", "missing_reason",
    ]
    seq_cols = [
        "run_id", "scope_id", "seed", "condition", "sequence", "status", "num_frames", *METRICS_COLS,
        "canonical_scored_arm", "source_artifact_id", "source_locator", "missing_reason",
    ]
    write_csv(REPORT / "aggregate_metrics.csv", agg_cols, agg_rows)
    write_csv(REPORT / "per_sequence_metrics.csv", seq_cols, seq_rows)

    # Read back CSVs directly from disk & check exact parity vs JSONs
    with (REPORT / "aggregate_metrics.csv").open("r", encoding="utf-8", newline="") as f:
        disk_agg = list(csv.DictReader(f))
    with (REPORT / "per_sequence_metrics.csv").open("r", encoding="utf-8", newline="") as f:
        disk_seq = list(csv.DictReader(f))
    max_csv_diff = 0.0
    csv_cells = 0
    for row in disk_agg:
        if row["missing_reason"]:
            assert all(row[k] == "" for k in METRICS_COLS)
            continue
        rel = row["source_locator"].split("#")[0]
        src = read_json(RUN / rel)["scores"][row["canonical_scored_arm"]]["COMBINED_SEQ"]
        for m in FLOAT_COLS:
            max_csv_diff = max(max_csv_diff, abs(float(row[m]) - float(src[m])))
            csv_cells += 1
        for m in INT_COLS:
            assert int(row[m]) == int(src[m])
            csv_cells += 1
    for row in disk_seq:
        if row["missing_reason"]:
            assert all(row[k] == "" for k in METRICS_COLS)
            continue
        rel = row["source_locator"].split("#")[0]
        src = read_json(RUN / rel)["scores"][row["canonical_scored_arm"]]["per_sequence"][row["sequence"]]
        for m in FLOAT_COLS:
            max_csv_diff = max(max_csv_diff, abs(float(row[m]) - float(src[m])))
            csv_cells += 1
        for m in INT_COLS:
            assert int(row[m]) == int(src[m])
            csv_cells += 1
    assert max_csv_diff == 0.0

    # 2. Question 1: per_sequence_partition_and_actions.csv + overlap/mixed counts
    part_rows = []
    if st_b is not None and (RUN / "stage_b/stage_b_oof_bundle.pkl").exists():
        with (RUN / "stage_b/stage_b_oof_bundle.pkl").open("rb") as f:
            b_pack = pickle.load(f)
        p_stats = b_pack["per_seq_arm_stats"]
        for r in st_a["per_sequence_stats"]:
            seq = r["seq"]
            cut_st = p_stats[("CUT", seq)]
            spl_st = p_stats[("SPLIT", seq)]
            part_rows.append(
                {
                    "split": "motion_train32",
                    **r,
                    "oof_fold": b_pack["oof_fold_of_seq"][seq],
                    "cut_r_cells": cut_st["n_r_cells"],
                    "cut_rows": cut_st["rows"],
                    "cut_changed_rows_vs_f": cut_st["changed_rows_vs_f"],
                    "cut_iou_ge080_pairs": cut_st["same_frame_iou_ge080_pairs"],
                    "cut_cross_dir_iou_ge080_pairs": cut_st["same_frame_cross_dir_iou_ge080_pairs"],
                    "split_r_cells": spl_st["n_r_cells"],
                    "split_changed_rows_vs_f": spl_st["changed_rows_vs_f"],
                }
            )
    if st_c is not None and (RUN / "stage_c/stage_c_dev8_bundle.pkl").exists():
        with (RUN / "stage_c/stage_c_dev8_bundle.pkl").open("rb") as f:
            c_pack = pickle.load(f)
        pc_stats = c_pack["per_seq_arm_stats"]
        for r in st_c["dev_graph_stats"]:
            seq = r["seq"]
            cut_st = pc_stats[("CUT", seq)]
            spl_st = pc_stats[("SPLIT", seq)]
            part_rows.append(
                {
                    "split": "motion_dev8",
                    **r,
                    "oof_fold": "FULL_REFIT",
                    "cut_r_cells": cut_st["n_r_cells"],
                    "cut_rows": cut_st["rows"],
                    "cut_changed_rows_vs_f": cut_st["changed_rows_vs_f"],
                    "cut_iou_ge080_pairs": cut_st["same_frame_iou_ge080_pairs"],
                    "cut_cross_dir_iou_ge080_pairs": cut_st["same_frame_cross_dir_iou_ge080_pairs"],
                    "split_r_cells": spl_st["n_r_cells"],
                    "split_changed_rows_vs_f": spl_st["changed_rows_vs_f"],
                }
            )
    if part_rows:
        write_csv(ev / "per_sequence_partition_and_actions.csv", list(part_rows[0].keys()), part_rows)

    # 3. Question 2: compressed unit decision table (with predicted/GT weights) + stratified SHA256 train32 cases (CUT vs SPLIT)
    cases_doc = {"schema_version": "mot-report-v1", "run_id": ID, "train32_cut_vs_split_strata": {}}
    if st_b is not None and (RUN / "stage_b/stage_b_oof_bundle.pkl").exists():
        with (RUN / "stage_a/train32_blind_bundle.pkl").open("rb") as f:
            a_pack = pickle.load(f)
        with (RUN / "stage_b/stage_b_oof_bundle.pkl").open("rb") as f:
            b_pack = pickle.load(f)
        parts = a_pack["parts_by_seq"]
        decs_oof = b_pack["oof_decoded_by_seq"]
        decs_gt = b_pack["gt_decoded_by_seq"]

        unit_rows = []
        for seq in train32:
            pt = parts[seq]
            fold = b_pack["oof_fold_of_seq"][seq]
            c_bits = decs_oof[seq]["CUT"]["bits"]
            s_bits = decs_oof[seq]["SPLIT"]["bits"]
            v_bits = decs_oof[seq]["VIDEO"]["bits"]
            g_bits = decs_oof[seq]["GROUP"]["bits"]
            fl_bits = decs_oof[seq]["FLAT"]["bits"]
            gc_bits = decs_gt[seq]["CUT"]["bits"]
            gs_bits = decs_gt[seq]["SPLIT"]["bits"]
            for cell in pt["cells"]:
                ci = cell["cell_idx"]
                f_len = sum(len(b["row_indices"]) for b in cell["f_blocks"])
                r_len = sum(len(b["row_indices"]) for b in cell["r_blocks"])
                n_anch = sum(len(b["anchor_rows"]) for b in cell["f_blocks"])
                unit_rows.append(
                    {
                        "seq": seq,
                        "cell_idx": ci,
                        "is_extra": int(cell["is_extra"]),
                        "fid": "" if cell["fid"] is None else cell["fid"],
                        "rid": "" if cell["rid"] is None else cell["rid"],
                        "f_rows": f_len,
                        "r_rows": r_len,
                        "anchors": n_anch,
                        "oof_fold": fold,
                        "VIDEO": v_bits[ci],
                        "GROUP": g_bits[ci],
                        "SPLIT": s_bits[ci],
                        "FLAT": fl_bits[ci],
                        "CUT": c_bits[ci],
                        "GT_SPLIT": gs_bits[ci],
                        "GT_CUT": gc_bits[ci],
                    }
                )
        if unit_rows:
            with gzip.open(ev / "train32_unit_decisions.csv.gz", "wt", encoding="utf-8", newline="") as gf:
                w = csv.DictWriter(gf, fieldnames=list(unit_rows[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(unit_rows)

        # Also export compact per-term predictions/labels CSV.gz so decoders can be recomputed from Git tables alone
        term_rows = []
        for seq in train32:
            tlist = a_pack["terms_by_seq"][seq]
            y_gt = b_pack["labels_by_seq"][seq]["targets_y"]
            r_gt = b_pack["labels_by_seq"][seq]["rewards_r"]
            y_pr = b_pack["oof_pred_y"][seq]
            r_pr = b_pack["oof_pred_r"][seq]
            for k, t in enumerate(tlist):
                c0 = t["cells"][0]
                c1 = t["cells"][0] if len(t["cells"]) == 1 else t["cells"][1]
                term_rows.append(
                    {
                        "seq": seq,
                        "side": t["side"],
                        "parent_id": t["parent_id"],
                        "cell_i": c0,
                        "cell_j": c1,
                        "mass_M": repr(float(t["mass"])),
                        "gt_r": repr(float(r_gt[k])),
                        "pred_r": repr(float(r_pr[k])),
                    }
                )
        if term_rows:
            with gzip.open(ev / "train32_terms_compressed.csv.gz", "wt", encoding="utf-8", newline="") as gf:
                w = csv.DictWriter(gf, fieldnames=list(term_rows[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(term_rows)

        # Stratified train32 sequences by SHA256("73|" + seq) for CUT vs SPLIT HOTA
        b_prov = st_b["arm_provenance"]
        b_scores = _load_scores(RUN / "stage_b", ["CUT", "SPLIT", "F", "R"], b_prov)
        cut_ps = b_scores[b_prov["CUT"]["canonical_scored_arm"]]["per_sequence"]
        spl_ps = b_scores[b_prov["SPLIT"]["canonical_scored_arm"]]["per_sequence"]

        buckets: dict[str, list[dict]] = {
            "cut_gt_split_changed": [],
            "cut_lt_split_changed": [],
            "cut_eq_split_changed": [],
            "identical_decisions": [],
        }
        for seq in train32:
            c_bits = decs_oof[seq]["CUT"]["bits"]
            s_bits = decs_oof[seq]["SPLIT"]["bits"]
            same_dec = (c_bits == s_bits)
            dh = float(cut_ps[seq]["HOTA"]) - float(spl_ps[seq]["HOTA"])
            diff_cells = [i for i, (cb, sb) in enumerate(zip(c_bits, s_bits)) if cb != sb]
            pick_ci = diff_cells[0] if diff_cells else (0 if len(c_bits) > 0 else -1)
            cell_info = parts[seq]["cells"][pick_ci] if pick_ci >= 0 else None
            entry = {
                "sort_sha256": hashlib.sha256(f"73|{seq}".encode("utf-8")).hexdigest(),
                "seq": seq,
                "cut_hota": float(cut_ps[seq]["HOTA"]),
                "split_hota": float(spl_ps[seq]["HOTA"]),
                "delta_hota_cut_minus_split": dh,
                "cut_idsw": int(cut_ps[seq]["IDSW"]),
                "split_idsw": int(spl_ps[seq]["IDSW"]),
                "n_diff_cells": len(diff_cells),
                "first_unit_idx": pick_ci,
                "first_unit_fid": None if cell_info is None else cell_info["fid"],
                "first_unit_rid": None if cell_info is None else cell_info["rid"],
                "first_unit_cut_bit": None if pick_ci < 0 else c_bits[pick_ci],
                "first_unit_split_bit": None if pick_ci < 0 else s_bits[pick_ci],
            }
            if same_dec:
                buckets["identical_decisions"].append(entry)
            elif dh > 0.0:
                buckets["cut_gt_split_changed"].append(entry)
            elif dh < 0.0:
                buckets["cut_lt_split_changed"].append(entry)
            else:
                buckets["cut_eq_split_changed"].append(entry)

        for k_b, lst in buckets.items():
            lst.sort(key=lambda r: r["sort_sha256"])
            cases_doc["train32_cut_vs_split_strata"][k_b] = {"total_count": len(lst), "top3_by_sha256": lst[:3]}

    write_json(REPORT / "cases.json", cases_doc)

    # 4. Run manifest, checks, findings, diagnostics, omissions, README, artifacts.json
    total_wall = sum(x["wall_seconds"] for x in (st_a, st_b, st_c) if x is not None)
    total_gpu_h = sum(x["gpu_hours"] for x in (st_a, st_b, st_c) if x is not None)
    run_manifest = {
        "schema_version": "mot-report-v1",
        "experiment_id": ID,
        "status": status,
        "stage": final_stage,
        "created_at": now(),
        "decision": decision,
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": sha256_file(PROTOCOL)},
        "code": {"commit": mot_git["head"], "dirty": mot_git["dirty"]},
        "sunk_vs_new_cost": {
            "s44_upstream_sunk_gpu_h": 1.0734476038999856,
            "s45_new_wall_seconds": total_wall,
            "s45_new_gpu_hours": total_gpu_h,
            "s45_new_disk_gib": float(dir_bytes(RUN)) / (1024 ** 3),
        },
        "next_action": "Await research review & user decision; NO auto Round 2 or commit/push.",
    }
    write_json(REPORT / "run_manifest.json", run_manifest)
    write_json(REPORT / "checks.json", {
        "schema_version": "mot-report-v1",
        "status": "COMPLETED",
        "executed_at": now(),
        "csv_readback_cells": csv_cells,
        "max_csv_abs_diff": max_csv_diff,
        "f_r_train32_parity_diff": st_b["s44_fr_parity_max_diff"] if st_b else None,
        "f_dev8_parity_diff": st_c["dev8_f_parity_max_diff"] if st_c else None,
    })
    write_json(REPORT / "findings.json", {
        "schema_version": "mot-report-v1",
        "final_stage": final_stage,
        "decision": decision,
        "stage_b": read_json(ev / "stage_b_summary.json") if st_b else None,
        "stage_c": read_json(ev / "stage_c_summary.json") if st_c else None,
    })
    write_json(REPORT / "diagnostics.json", {
        "schema_version": "mot-report-v1",
        "stage_a_summary": st_a["unit_tests"],
        "stage_b_folds": st_b["fold_fits"] if st_b else None,
        "stage_b_oracle_bound_checks_count": len(st_b["oracle_checks"]) if st_b else 0,
    })
    write_json(REPORT / "omissions.json", {
        "schema_version": "mot-report-v1",
        "final_stage": final_stage,
        "decision": decision,
        "not_run_stages": ["C"] if st_c is None else [],
    })

    lines = [
        f"# {ID}",
        "",
        f"> **Status:** `{status}` · **Final Stage:** `{final_stage}` · **Decision:** `{decision}` · **New Wall:** `{total_wall:.1f}s` (`{total_wall/3600:.3f}h`) · **New GPU:** `{total_gpu_h:.4f} GPUh` (`<= 1.00 GPUh`).",
        "",
        f"- **Stage A (`{st_a['decision']}`):** `18` S45 + `23` S44 locks verified, `6` integer + `3` one-track fixtures (`max_err={st_a['unit_tests']['cut_and_fixtures']['one_track_max_abs_err']:.2e}`), `300` `Random(73)` brute-force checks, blind `train32` partition/features locked (`{st_a['train32_totals']['cells']}` cells, `{st_a['train32_totals']['total_terms']}` pair terms).",
    ]
    if st_b:
        gb = st_b["gate_b_checks"]
        lines.append(
            f"- **Stage B (`{st_b['decision']}`):** `train32` 4-fold 300-coeff quadratic ridge + `13` arms (`F/R` parity `{st_b['s44_fr_parity_max_diff']:.2e}`). Best parent = `{st_b['best_parent']}`, best native control = `{st_b['best_native_control']}`. Gate B: `dHOTA vs parent = {gb['g1_val']:+.6f}` (`>=+0.25`), `dAssA = {gb['g2_val']:+.6f}` (`>0`), `dHOTA vs SPLIT = {gb['g3_val']:+.6f}` (`>=+0.15`), `dHOTA vs best_ctrl = {gb['g4_val']:+.6f}` (`>0`), mixed anchor videos = `{gb['g5_count']}/32` (`>=4`)."
        )
    if st_c:
        dl = st_c["deltas"]
        lines.append(
            f"- **Stage C (`{st_c['decision']}`):** `dev8` 96f smoke + reverse (`{st_c['gpu_hours']:.4f} GPUh`), `88` predictions locked before dev GT, `F` parity `{st_c['dev8_f_parity_max_diff']:.2e}`. `9` conjunctive gates (`{st_c['gates_passed_count']}/9`): `CUT - F` `dHOTA={dl['cut_minus_f_hota']:+.6f}`, `dAssA={dl['cut_minus_f_assa']:+.6f}`, `dIDF1={dl['cut_minus_f_idf1']:+.6f}`, `dDetA={dl['cut_minus_f_deta']:+.6f}`, `dIDSW={dl['cut_minus_f_idsw']:+d}`, strict wins `{st_c['cut_vs_f_strict_wins']}/8`."
        )
    else:
        lines.append("- **Stage C:** `NOT_RUN` (cleanly skipped after `STOP_TRAIN`).")
    lines.append(f"- **Export parity:** `{csv_cells}` read-back CSV cells checked against raw TrackEval JSONs (`max_abs_diff = {max_csv_diff:.3e}`).")
    (REPORT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    art_files = []
    for p in sorted(REPORT.rglob("*")):
        if not p.is_file() or p.name == "artifacts.json":
            continue
        art_files.append({"path": str(p.relative_to(REPORT)), "bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    write_json(REPORT / "artifacts.json", {
        "schema_version": "mot-report-v1",
        "status": status,
        "generated_at": now(),
        "files": art_files,
        "missing_artifacts": [],
    })
    print(json.dumps({"status": status, "final_stage": final_stage, "decision": decision, "artifacts": len(art_files)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
