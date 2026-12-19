"""CPU-only single-pass TrackEval scoring, exact CLEAR replay, gate evaluation, and blind-ledger diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

if __name__ == "__main__":
    scripts = str(Path(__file__).resolve().parent)
    if os.environ.get("PYTHONPATH") != scripts:
        os.execve(sys.executable, [sys.executable, "-B", *sys.argv], dict(os.environ, PYTHONPATH=scripts))

import numpy as np
from scipy.optimize import linear_sum_assignment

from s47r_common import box_iou_matrix_f64
from s52_common import (
    ROOT,
    SOURCE,
    SPEC,
    TRACKEVAL_ROOT,
    git,
    gt_access_events,
    install_gt_guard,
    key_label,
    load_inventory_doc,
    load_split_doc,
    now,
    read_json,
    rehash,
    sha256_file,
    write_csv,
    write_json,
)
import s52_design as design

LAYERS = ("success", "harm", "both_correct", "both_wrong")


def detailed_scores(path: Path) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = {row["seq"]: row for row in csv.DictReader(stream)}

    def parse(row: dict[str, str]) -> dict[str, Any]:
        counts = {
            key: Decimal(row[col])
            for key, col in (("IDSW", "IDSW"), ("FP", "CLR_FP"), ("FN", "CLR_FN"), ("Frag", "Frag"))
        }
        if not all(v.is_finite() and v == v.to_integral_value() for v in counts.values()):
            raise RuntimeError(f"Non-integer count in {path}: {counts}")
        return {
            **{k: float(np.float32(row[f"{k}___AUC"])) * 100.0 for k in ("HOTA", "DetA", "AssA")},
            **{k: float(row[k]) * 100.0 for k in ("IDF1", "MOTA")},
            **{k: int(v) for k, v in counts.items()},
        }

    return {
        "COMBINED_SEQ": parse(rows.pop("COMBINED")),
        "per_sequence": {seq: parse(row) for seq, row in rows.items()},
    }


def replay_scores(expected: dict[str, Any], csv_path: Path) -> dict[str, Any]:
    actual = detailed_scores(csv_path)
    if actual != expected:
        raise AssertionError(f"Score replay mismatch against {csv_path}")
    return {
        "path": str(csv_path),
        "sha256": sha256_file(csv_path),
        "tested_values": 9 * (1 + len(actual["per_sequence"])),
        "maximum_error": 0.0,
    }


def _offline_gt_labels(split: str, seq: str, gt_path: Path) -> dict[tuple[int, int], tuple[int, float]]:
    ds = SOURCE / "detector_features" / split / seq
    with np.load(ds / "index.npz", allow_pickle=False) as packed:
        offsets = packed["offsets"]
    boxes = np.memmap(ds / "boxes.bin", dtype=np.float32, mode="r", shape=(int(offsets[-1]), 5))
    truth: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with gt_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if int(row[6]) == 0 or int(row[7]) != 1:
                continue
            x, y, w, h = map(float, row[2:6])
            truth[int(row[0])].append((int(row[1]), x, y, x + w, y + h))
    labels: dict[tuple[int, int], tuple[int, float]] = {}
    for t in range(1, len(offsets)):
        gt = sorted(truth.get(t, []))
        b = boxes[offsets[t - 1] : offsets[t], :4].astype(np.float64)
        targets = np.asarray([r[1:] for r in gt], dtype=np.float64).reshape(-1, 4)
        if not len(b) or not len(targets):
            continue
        iou = box_iou_matrix_f64(b, targets)
        rows, cols = linear_sum_assignment(np.where(iou >= 0.50, -iou, 100.0))
        for d, g in zip(rows, cols):
            if iou[d, g] >= 0.50:
                labels[(t, int(d))] = (int(gt[g][0]), float(iou[d, g]))
    return labels


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        return [json.loads(line) for line in gz]


def _correctness(a: bool, b: bool) -> str:
    return {(True, False): "success", (False, True): "harm", (True, True): "both_correct", (False, False): "both_wrong"}[
        (a, b)
    ]


def _common_stats_for_seq(
    seed: int,
    seq: str,
    arm_name: str,
    ref_name: str,
    policy: str,
    arm_led: list[dict[str, Any]],
    ref_led: list[dict[str, Any]],
    labels: dict[tuple[int, int], tuple[int, float]],
    candidates_by_stratum: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    arm_by_t = {r["t"]: r for r in arm_led}
    ref_by_t = {r["t"]: r for r in ref_led}
    first = {(r["t"], int(d)): int(tid) for r in arm_led for d, tid in r["emitted"]}
    second = {(r["t"], int(d)): int(tid) for r in ref_led for d, tid in r["emitted"]}
    common = sorted(first.keys() & second.keys())
    matched: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for key in common:
        if key in labels:
            matched[labels[key][0]].append(key)

    c: Counter[str] = Counter(
        common_rows=len(common),
        arm_only_rows=len(first.keys() - second.keys()),
        reference_only_rows=len(second.keys() - first.keys()),
        gt_labeled_common_rows=sum(len(v) for v in matched.values()),
        undecidable_common_rows=len(common) - sum(len(v) for v in matched.values()),
    )
    max_t = max(arm_by_t) if arm_by_t else 0
    for gt_id, keys in matched.items():
        for a, b in zip(keys, keys[1:]):
            if not (1 <= b[0] - a[0] <= 30):
                continue
            stratum = _correctness(first[a] == first[b], second[a] == second[b])
            c[stratum] += 1
            f1, d1 = a
            f2, d2 = b

            def _window_context(led_by_t: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
                out = []
                for t in range(max(1, f1 - 8), min(max_t, f2 + 8) + 1):
                    row = led_by_t.get(t)
                    if row is None:
                        continue
                    target_emitted = [[int(d), int(tid)] for d, tid in row["emitted"] if labels.get((t, int(d)), (None,))[0] == gt_id]
                    target_assoc = [
                        x for x in row["associations"] if labels.get((t, int(x[0])), (None,))[0] == gt_id
                    ]
                    out.append({"frame": t, "emitted_for_gt": target_emitted, "associations_for_gt": target_assoc})
                return out

            def _bystanders(led_by_t: dict[int, dict[str, Any]], f_num: int, det_num: int, tid_val: int) -> list[dict[str, Any]]:
                row = led_by_t.get(f_num)
                if row is None:
                    return []
                items = []
                for d, tid, sc, tag in row["associations"]:
                    if int(d) == det_num:
                        continue
                    gt_hit = labels.get((f_num, int(d)))
                    if int(tid) == tid_val or (gt_hit is not None and gt_hit[0] != gt_id):
                        items.append(
                            {
                                "det_id": int(d),
                                "tid": int(tid),
                                "score": sc,
                                "stage": tag,
                                "gt_id": int(gt_hit[0]) if gt_hit is not None else None,
                            }
                        )
                return items[:12]

            candidates_by_stratum[stratum].append(
                {
                    "seed": int(seed),
                    "policy": policy,
                    "arm": arm_name,
                    "reference": ref_name,
                    "seq": seq,
                    "frame": int(f1),
                    "det_id": int(d1),
                    "last_frame": int(f2),
                    "last_det_id": int(d2),
                    "gt_id": int(gt_id),
                    "first_iou": float(labels[a][1]),
                    "last_iou": float(labels[b][1]),
                    "arm_local_tids": [int(first[a]), int(first[b])],
                    "reference_local_tids": [int(second[a]), int(second[b])],
                    "stratum": stratum,
                    "comparison": f"{arm_name} vs {ref_name} ({policy} AUTO), independent rollouts, offline 1-to-1 GT match IoU>=0.5",
                    "context_8frames": {
                        "arm": _window_context(arm_by_t),
                        "reference": _window_context(ref_by_t),
                    },
                    "bystanders": {
                        "arm_start": _bystanders(arm_by_t, f1, d1, first[a]),
                        "arm_end": _bystanders(arm_by_t, f2, d2, first[b]),
                        "ref_start": _bystanders(ref_by_t, f1, d1, second[a]),
                        "ref_end": _bystanders(ref_by_t, f2, d2, second[b]),
                    },
                }
            )
    c["comparable"] = sum(c[k] for k in LAYERS)
    return {
        "seed": int(seed),
        "policy": policy,
        "arm": arm_name,
        "reference": ref_name,
        "sequence": seq,
        **{
            k: int(c[k])
            for k in (
                "common_rows",
                "arm_only_rows",
                "reference_only_rows",
                "gt_labeled_common_rows",
                "undecidable_common_rows",
                "comparable",
                *LAYERS,
            )
        },
    }


def _run_diagnostics(
    out_dir: Path,
    split: str,
    inv_doc: dict[str, Any],
    sequences: list[str],
    pairs: list[tuple[str, int, str, str, str, Path, Path]],
) -> None:
    """Compute common_stats continuity counts and sample first 2 cases per stratum."""
    labels_cache = {
        seq: _offline_gt_labels(split, seq, Path(inv_doc[split][seq]["path"]) / "gt/gt.txt")
        for seq in sequences
    }
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    sample_sizes: dict[str, dict[str, int]] = {}

    for group_tag, seed, policy, arm_name, ref_name, arm_dir, ref_dir in pairs:
        by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for seq in sequences:
            arm_led = _read_ledger(arm_dir / f"{seq}.jsonl.gz")
            ref_led = _read_ledger(ref_dir / f"{seq}.jsonl.gz")
            stat = _common_stats_for_seq(
                seed, seq, arm_name, ref_name, policy, arm_led, ref_led, labels_cache[seq], by_stratum
            )
            stat["comparison_group"] = group_tag
            rows.append(stat)

        counts = {}
        for layer in LAYERS:
            picked = sorted(
                by_stratum[layer],
                key=lambda x: (x["seed"], x["seq"], x["frame"], x["det_id"], x["last_frame"], x["last_det_id"]),
            )[:2]
            counts[layer] = len(picked)
            for idx, item in enumerate(picked, 1):
                cases.append({"case_id": f"{group_tag}_s{seed}_{policy}_{layer}_{idx}", **item})
        sample_sizes[f"{group_tag}_s{seed}_{policy}"] = counts

    if rows:
        write_csv(out_dir / "common_detection.csv", list(rows[0].keys()), rows)
    with (out_dir / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for item in cases:
            stream.write(json.dumps(item, allow_nan=False) + "\n")

    agg = {}
    for group_tag in sorted({r["comparison_group"] for r in rows}):
        for policy in ("PLAIN", "HYBRID"):
            sub = [r for r in rows if r["comparison_group"] == group_tag and r["policy"] == policy]
            agg[f"{group_tag}_{policy}"] = {
                k: int(sum(r[k] for r in sub))
                for k in (
                    "common_rows",
                    "arm_only_rows",
                    "reference_only_rows",
                    "gt_labeled_common_rows",
                    "undecidable_common_rows",
                    "comparable",
                    *LAYERS,
                )
            }
    write_json(
        out_dir / "diagnostics.json",
        {
            "at": now(),
            "split": split,
            "gt_role": "offline 1-to-1 IoU>=0.5 match on shared emitted detections, 1..30 frame gap within-arm continuity",
            "causal_caveat": "Independent rollouts; describes closed-loop continuity only, never infers attention causality.",
            "aggregate": agg,
            "case_sample_sizes": sample_sizes,
            "total_cases": len(cases),
        },
    )


def score_scope(attempt: Path, blind_lock_path: Path, mode: str) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Official TrackEval scoring requires CPU-only CUDA_VISIBLE_DEVICES=''")

    t0 = time.monotonic()
    a0_locks = read_json(attempt / "stage_a0/asset_locks.json")
    blind_sha = sha256_file(blind_lock_path)
    blind = read_json(blind_lock_path)
    if blind["gt_read"] is not False:
        raise RuntimeError("Blind lock violated: gt_read must be false")

    out_dir = attempt / ("stage_d/eval" if mode == "D" else "stage_v/eval")
    out_dir.mkdir(parents=True, exist_ok=False)
    tracks_dir = out_dir / "trackers"
    tracks_dir.mkdir()

    inv_doc = load_inventory_doc()
    split_doc = load_split_doc()
    split_name = "train" if mode == "D" else "val"
    sequences = sorted(split_doc["motion_dev"]["sequences"]) if mode == "D" else sorted(inv_doc["val"])
    seq_meta = {s: inv_doc[split_name][s] for s in sequences}

    if git("rev-parse", "HEAD:TrackEval", cwd=TRACKEVAL_ROOT.parent) != a0_locks["trackeval_tree"]:
        raise RuntimeError("TrackEval tree hash mismatch")

    rehash_files = 0
    for label, rec in sorted(blind["conditions"].items()):
        folder = Path(rec["trackers"])
        if rec["gt_read"] is not False or rec["prefix"]["status"] != "PASS" or set(rec["sequences"]) != set(sequences):
            raise RuntimeError(f"Incomplete blind receipt for {label}")
        dest = tracks_dir / label
        dest.mkdir()
        for seq in sequences:
            srec = rec["sequences"][seq]
            txt = folder / f"{seq}.txt"
            led = folder / f"{seq}.jsonl.gz"
            if sha256_file(txt) != srec["txt_sha256"] or sha256_file(led) != srec["ledger_sha256"]:
                raise RuntimeError(f"Blind artifact hash mismatch for {label}/{seq}")
            (dest / txt.name).symlink_to(txt)
            rehash_files += 2

    write_json(
        out_dir / "gt_open_authorization.json",
        {
            "at": now(),
            "mode": mode,
            "split": split_name,
            "sequences": len(sequences),
            "blind_lock_sha256": blind_sha,
            "rehashed_blind_files": rehash_files,
            "conditions": len(blind["conditions"]),
            "evaluation_calls_planned": 1,
        },
    )

    allowed_gt = {Path(meta["path"]) / "gt/gt.txt" for meta in seq_meta.values()}
    install_gt_guard(allowed_gt, allow_historical=False)
    for seq, meta in seq_meta.items():
        if sha256_file(Path(meta["path"]) / "gt/gt.txt") != meta["gt_sha256"]:
            raise RuntimeError(f"GT SHA-256 mismatch on {split_name}/{seq}")

    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace

    names = sorted(blind["conditions"])
    data_root = Path(next(iter(seq_meta.values()))["path"]).parent
    eval_dir = out_dir / "evaluation"
    scores = evaluate_trackers(tracks_dir, names, sequences, eval_dir, data_root=data_root)
    audit = {name: replay_scores(val, eval_dir / "official" / name / "pedestrian_detailed.csv") for name, val in scores.items()}
    write_json(out_dir / "scores.json", scores)
    write_json(out_dir / "score_source_replay.json", audit)

    dataset = trackeval_dataset(tracks_dir, eval_dir, data_root=data_root, conditions=names)
    clear_summary: dict[str, Any] = {}
    clear_dir = out_dir / "clear_events"
    clear_dir.mkdir()
    for name in names:
        per = {}
        total: Counter[str] = Counter()
        cdir = clear_dir / name
        cdir.mkdir()
        for seq in sequences:
            pre = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name, seq), "pedestrian")
            events = clear_event_trace(pre)["idsw_events"]
            if len(events) != scores[name]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError(f"CLEAR IDSW mismatch on {name}/{seq}: {len(events)} vs {scores[name]['per_sequence'][seq]['IDSW']}")
            row = {
                "idsw": len(events),
                "high_overlap": sum(bool(e["heavy_gt_overlap_iou030"]) for e in events),
                "after_gap": sum(bool(e["gap_unmatched_frames"] > 0) for e in events),
                "high_overlap_after_gap": sum(
                    bool(e["heavy_gt_overlap_iou030"] and e["gap_unmatched_frames"] > 0) for e in events
                ),
            }
            per[seq] = row
            total.update(row)
            write_json(cdir / f"{seq}.json", events)
        if int(total["idsw"]) != int(scores[name]["COMBINED_SEQ"]["IDSW"]):
            raise RuntimeError(f"Combined CLEAR IDSW mismatch on {name}")
        clear_summary[name] = {"per_sequence": per, "combined": {k: int(v) for k, v in total.items()}}
    write_json(out_dir / "clear_summary.json", clear_summary)

    # Gate evaluation via frozen s52_design.evaluate
    keyed_scores = {}
    for label, rec in blind["conditions"].items():
        key = (int(rec["seed"]), str(rec["arm"]), str(rec["policy"]), str(rec["calibration_mode"]))
        keyed_scores[key] = scores[label]["COMBINED_SEQ"]

    if mode == "D":
        verdict, gates = design.evaluate("dev8", keyed_scores)
        decision_doc = {
            "at": now(),
            "mode": "D",
            "verdict": verdict,
            "authorize_F": bool(verdict["passed"]),
            "gates": gates,
        }
        diag_pairs = [
            (
                "D_V_OUT_vs_BASE",
                73,
                policy,
                "V_OUT",
                "BASE",
                Path(blind["conditions"][key_label("D", 73, "V_OUT", policy, "AUTO")]["trackers"]),
                Path(blind["conditions"][key_label("D", 73, "BASE", policy, "AUTO")]["trackers"]),
            )
            for policy in ("PLAIN", "HYBRID")
        ]
    else:
        p_keys = set(design.matrix("bridge"))
        f_keys = set(design.matrix("confirm"))
        has_p = p_keys <= set(keyed_scores)
        has_f = (p_keys | f_keys) <= set(keyed_scores)
        p_verdict, p_gates = design.evaluate("bridge", {k: keyed_scores[k] for k in p_keys}) if has_p else (None, None)
        f_verdict, f_gates = design.evaluate("confirm", keyed_scores) if has_f else (None, None)
        decision_doc = {
            "at": now(),
            "mode": "V",
            "P_complete": has_p,
            "F_complete": has_f,
            "P_verdict": p_verdict,
            "P_gates": p_gates,
            "F_verdict": f_verdict,
            "F_gates": f_gates,
        }
        diag_pairs = []
        if has_p:
            for seed in (13, 37, 73):
                for policy in ("PLAIN", "HYBRID"):
                    diag_pairs.append(
                        (
                            "P_BASE_vs_K0",
                            seed,
                            policy,
                            "BASE",
                            "K0",
                            Path(blind["conditions"][key_label("PF", seed, "BASE", policy, "AUTO")]["trackers"]),
                            Path(blind["conditions"][key_label("PF", seed, "K0", policy, "AUTO")]["trackers"]),
                        )
                    )
        if has_f:
            for seed in (13, 37, 73):
                for policy in ("PLAIN", "HYBRID"):
                    diag_pairs.append(
                        (
                            "F_V_OUT_vs_BASE",
                            seed,
                            policy,
                            "V_OUT",
                            "BASE",
                            Path(blind["conditions"][key_label("PF", seed, "V_OUT", policy, "AUTO")]["trackers"]),
                            Path(blind["conditions"][key_label("PF", seed, "BASE", policy, "AUTO")]["trackers"]),
                        )
                    )

    decision_path = attempt / ("stage_d/decision.json" if mode == "D" else "stage_v/decision.json")
    write_json(decision_path, decision_doc)
    _run_diagnostics(out_dir, split_name, inv_doc, sequences, diag_pairs)

    if sha256_file(blind_lock_path) != blind_sha:
        raise RuntimeError("Blind lock file mutated during scoring")

    write_json(
        out_dir / "score_acceptance.json",
        {
            "status": "PASS",
            "at": now(),
            "mode": mode,
            "official_evaluations": 1,
            "aggregate_count": len(scores),
            "per_sequence_count": sum(len(x["per_sequence"]) for x in scores.values()),
            "raw_metric_values": sum(x["tested_values"] for x in audit.values()),
            "raw_score_max_error": 0.0,
            "gt_sha256_verified": len(sequences),
            "clear_counts_exact": True,
            "gt_opened_after_blind_lock": True,
            "wall_seconds": float(time.monotonic() - t0),
            "gt_access_events": gt_access_events(),
        },
    )
    print(f"S52 {mode} TrackEval, CLEAR replay, gate evaluation, and diagnostics PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("blind_lock", type=Path)
    parser.add_argument("mode", choices=("D", "V"))
    args = parser.parse_args()
    score_scope(args.attempt, args.blind_lock, args.mode)


if __name__ == "__main__":
    main()
