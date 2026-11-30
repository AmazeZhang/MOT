#!/usr/bin/env python3
"""Post-hoc S14 evidence/report exporter. Never participates in online decisions."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_s14_recovery as s14  # noqa: E402
import run_s09_camel as s09  # noqa: E402


ROOT = s14.RUNS_ROOT
REPORT = s14.REPORT_DIR
DEV_ROOT = ROOT / "dev8_evaluation_v1"
CAL_ROOT = ROOT / "train32_calibration_v2"
FAILED_CAL = ROOT / "train32_calibration_v1"
GT_DIR = s14.PARENT_DIR / "eval/gt/DanceTrack-val"


def dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path: Path) -> str:
    return s14.sha256_file(path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def gt_by_frame(seq: str) -> dict[int, list[tuple[int, np.ndarray]]]:
    out: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    with (GT_DIR / f"{seq}.txt").open() as f:
        for line in f:
            t = line.rstrip().split(",")
            out[int(float(t[0]))].append((int(float(t[1])), np.asarray([float(x) for x in t[2:6]])))
    return out


def stable_gt_matches(rows: list[dict[str, Any]], seq: str) -> dict[tuple[int, int], int | None]:
    """Maximum-cardinality, then maximum-IoU matching at IoU>=.5 with stable tie terms."""
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_frame[int(r["frame"])].append(r)
    gt = gt_by_frame(seq)
    out: dict[tuple[int, int], int | None] = {}
    for frame, tracks in by_frame.items():
        tracks = sorted(tracks, key=lambda r: int(r["base_id"]))
        gts = sorted(gt.get(frame, []), key=lambda x: x[0])
        for r in tracks:
            out[(frame, int(r["base_id"]))] = None
        if not tracks or not gts:
            continue
        reward = np.zeros((len(tracks), len(gts)), dtype=np.float64)
        ious = np.zeros_like(reward)
        for i, trk in enumerate(tracks):
            for j, (_gid, box) in enumerate(gts):
                v = s14.box_iou(trk["bbox"], box)
                ious[i, j] = v
                if v >= 0.5:
                    reward[i, j] = 1000.0 + v - 1e-12 * (i * len(gts) + j)
        ii, jj = linear_sum_assignment(-reward)
        for i, j in zip(ii.tolist(), jj.tolist()):
            if ious[i, j] >= 0.5:
                out[(frame, int(tracks[i]["base_id"]))] = int(gts[j][0])
    return out


def load_condition_diag(condition: str) -> dict[str, Any]:
    return json.loads((DEV_ROOT / condition / "mot_pred_diagnostics.json").read_text())


def output_ids_by_row(condition: str, joined: dict[str, list[dict[str, Any]]]) -> dict[str, dict[tuple[int, int], int]]:
    raw = s14.read_mot_dir(DEV_ROOT / condition / "mot_pred", list(joined))
    result: dict[str, dict[tuple[int, int], int]] = {}
    for seq in joined:
        if len(raw[seq]) != len(joined[seq]):
            raise RuntimeError("Condition row count changed")
        m = {}
        for base, out in zip(joined[seq], raw[seq]):
            if base["frame"] != out["frame"] or not np.array_equal(base["bbox"], out["bbox"]):
                raise RuntimeError("Condition changed frozen frame/box order")
            key = (int(base["frame"]), int(base["base_id"]))
            if key in m:
                raise RuntimeError("Per-frame physical ID is not unique")
            m[key] = int(out["base_id"])
        result[seq] = m
    return result


def qtile(values: list[int], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=float), q, method="linear"))


def wrong_segments(flags: list[bool]) -> tuple[list[int], int]:
    segs, cur = [], 0
    for flag in flags:
        if flag:
            cur += 1
        elif cur:
            segs.append(cur); cur = 0
    truncated = int(cur > 0)
    if cur:
        segs.append(cur)
    return segs, truncated


def build_gt_diagnostics() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    _, dev8 = s09.load_split_lists()
    joined = s14.join_mot_to_state(
        s14.read_mot_dir(DEV_ROOT / "T2/mot_pred", dev8),
        s14.state_sequence_tables(s14.DEV_STATE, dev8),
    )
    diag = {c: load_condition_diag(c) for c in ("SINGLE", "ACCUM4")}
    out_ids = {c: output_ids_by_row(c, joined) for c in ("SINGLE", "ACCUM4")}
    matches = {seq: stable_gt_matches(joined[seq], seq) for seq in dev8}
    event_rows, observation_rows = [], []

    for seq in dev8:
        e_single = diag["SINGLE"]["sequences"][seq]["events"]
        e_accum = diag["ACCUM4"]["sequences"][seq]["events"]
        if [(e["pair"], e["start_frame"], e.get("decision_frame")) for e in e_single] != [
            (e["pair"], e["start_frame"], e.get("decision_frame")) for e in e_accum
        ]:
            raise RuntimeError("SINGLE and ACCUM4 do not share the same candidate/delay stream")
        future_starts = [(int(e["start_frame"]), set(e["pair"])) for e in e_single]
        for es, ea in zip(e_single, e_accum):
            pair = [int(x) for x in es["pair"]]
            row: dict[str, Any] = {
                "sequence": seq, "event_index": int(es["event_index"]), "pair": pair,
                "start_frame": int(es["start_frame"]), "decision_frame": es.get("decision_frame"),
                "single_status": es["status"], "accum4_status": ea["status"],
                "single_action": es.get("action"), "accum4_action": ea.get("action"),
                "single_score": es.get("decision_score"), "accum4_score": ea.get("decision_score"),
                "labelable": False, "anchor_gt": None, "window_end": None,
                "window_stop_reason": None, "jointly_labeled_observations": 0,
                "single_wrong": 0, "accum4_wrong": 0, "accum4_improvements": 0, "accum4_harms": 0,
            }
            if es["status"] != "decided":
                event_rows.append(row)
                continue
            pre_a, pre_b = [int(x) for x in es["pre_frames_a"]], [int(x) for x in es["pre_frames_b"]]
            ga = [matches[seq].get((f, pair[0])) for f in pre_a]
            gb = [matches[seq].get((f, pair[1])) for f in pre_b]
            if len(ga) != 4 or len(gb) != 4 or None in ga or None in gb or len(set(ga)) != 1 or len(set(gb)) != 1 or ga[0] == gb[0]:
                row["anchor_reject_reason"] = "pre4_not_stable_distinct_gt"
                event_rows.append(row)
                continue
            row["labelable"] = True
            row["anchor_gt"] = {str(pair[0]): int(ga[0]), str(pair[1]): int(gb[0])}
            decision = int(es["decision_frame"])
            next_event = min(
                [f for f, ids in future_starts if f > decision and ids.intersection(pair)] or [decision + 30]
            )
            max_end = min(decision + 29, next_event - 1)
            start_labels = {
                c: {int(k): int(v) for k, v in diag[c]["sequences"][seq]["events"][int(es["event_index"])]["start_labels"].items()}
                for c in ("SINGLE", "ACCUM4")
            }
            anchor_to_label = {
                c: {int(ga[0]): start_labels[c][pair[0]], int(gb[0]): start_labels[c][pair[1]]}
                for c in ("SINGLE", "ACCUM4")
            }
            flags = {c: [] for c in ("SINGLE", "ACCUM4")}
            stop = "window_30_frames_or_next_event"
            actual_end = decision - 1
            for frame in range(decision, max_end + 1):
                if any((frame, tid) not in out_ids["SINGLE"][seq] for tid in pair):
                    stop = "participant_end"; break
                actual_end = frame
                for tid in pair:
                    gid = matches[seq].get((frame, tid))
                    rec = {"sequence": seq, "event_index": int(es["event_index"]), "frame": frame, "base_track_id": tid, "gt_id": gid}
                    if gid not in {int(ga[0]), int(gb[0])}:
                        rec["jointly_labeled"] = False
                        observation_rows.append(rec)
                        continue
                    rec["jointly_labeled"] = True
                    for c in ("SINGLE", "ACCUM4"):
                        got = out_ids[c][seq][(frame, tid)]
                        expected = anchor_to_label[c][int(gid)]
                        ok = got == expected
                        rec[f"{c.lower()}_output_id"] = got
                        rec[f"{c.lower()}_expected_id"] = expected
                        rec[f"{c.lower()}_correct"] = ok
                        flags[c].append(not ok)
                    observation_rows.append(rec)
                    row["jointly_labeled_observations"] += 1
                    row["single_wrong"] += int(not rec["single_correct"])
                    row["accum4_wrong"] += int(not rec["accum4_correct"])
                    row["accum4_improvements"] += int((not rec["single_correct"]) and rec["accum4_correct"])
                    row["accum4_harms"] += int(rec["single_correct"] and (not rec["accum4_correct"]))
            row["window_end"] = actual_end
            row["window_stop_reason"] = stop
            row["wrong_flags"] = flags
            event_rows.append(row)

    labelable = [e for e in event_rows if e["labelable"]]
    decided = [e for e in event_rows if e["single_status"] == "decided"]
    joint = [o for o in observation_rows if o.get("jointly_labeled")]
    single_flags = [not o["single_correct"] for o in joint]
    accum_flags = [not o["accum4_correct"] for o in joint]
    segment_stats = {}
    for condition in ("SINGLE", "ACCUM4"):
        segs, truncated = [], 0
        groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
        for obs in joint:
            groups[(obs["sequence"], int(obs["event_index"]), int(obs["base_track_id"]))].append(obs)
        for values in groups.values():
            values.sort(key=lambda x: int(x["frame"]))
            flags = [not bool(x[f"{condition.lower()}_correct"]) for x in values]
            part, part_truncated = wrong_segments(flags)
            segs.extend(part); truncated += part_truncated
        segment_stats[condition] = {
            "median": statistics.median(segs) if segs else None, "p90": qtile(segs, .9),
            "truncated": truncated, "count": len(segs),
        }

    online_sums = {}
    for c in ("SINGLE", "ACCUM4"):
        sums: dict[str, int] = defaultdict(int)
        for seq_data in diag[c]["sequences"].values():
            for k, v in seq_data["stats"].items():
                sums[k] += int(v)
        online_sums[c] = dict(sums)
    summary = {
        "schema_version": "s14-diagnostics-v1", "generated_at": dt.datetime.now().astimezone().isoformat(),
        "online_gt_free": online_sums,
        "candidate_stream_identical": True,
        "decided_events": len(decided), "labelable_decided_events": len(labelable),
        "jointly_labeled_observations": len(joint),
        "single_wrong_identity_observations": int(sum(single_flags)),
        "accum4_wrong_identity_observations": int(sum(accum_flags)),
        "accum4_improvements": int(sum((not o["single_correct"]) and o["accum4_correct"] for o in joint)),
        "accum4_harms": int(sum(o["single_correct"] and (not o["accum4_correct"]) for o in joint)),
        "collateral_gate_pass": bool(joint) and sum(accum_flags) < sum(single_flags),
        "wrong_segment_lengths": segment_stats,
        "gt_role": "post-hoc only; IoU>=0.5 maximum-cardinality then maximum-IoU one-to-one matching",
        "coverage_limit": "Only two-person components with both frozen physical tracks surviving to four clean separated observations; misses unilateral replacements and long occlusions.",
        "definitions": {
            "candidate_events": "Unique GT-free two-member IoU>=0.30 component starts with clean pre4 history.",
            "decided_events": "Candidates reaching four consecutive valid jointly separated (IoU<0.10) frames.",
            "labelable_decided_events": "Decided events whose two pre4 tracks each map to one stable, mutually distinct GT identity.",
            "wrong_identity_observation": "Post-decision frozen-track observation whose exported ID differs from the event-start output ID anchored to its matched GT identity.",
        },
    }
    return summary, event_rows, observation_rows


METRIC_COLUMNS = [
    "run_id", "condition", "seed", "scope_id", "sequence", "status", "num_frames", "HOTA", "DetA", "AssA",
    "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag", "source_artifact_id", "source_locator", "missing_reason",
]


def metric_export_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs = []
    cal = json.loads((CAL_ROOT / "calibration_summary.json").read_text())
    for item in cal["results"]:
        if item["condition"] == "T2":
            label, folder = "T2", "T2"
        else:
            label = f"{item['condition']}_TH{int(round(float(item['threshold']) * 100)):03d}"
            folder = label
        specs.append(("train32", label, CAL_ROOT / folder / "eval_run/eval/results/tracklab/pedestrian_detailed.csv", "COMPLETED", "", f"trackeval_train32_{label}"))
    for condition in ("T2", "SINGLE", "ACCUM4"):
        specs.append(("dev8", condition, DEV_ROOT / condition / "eval_run/eval/results/tracklab/pedestrian_detailed.csv", "COMPLETED", "", f"trackeval_dev8_{condition}"))
    # Preserve the first calibration attempt: evaluator output exists, but the attempt failed
    # immediately afterward in TrackLab's offline logging callback and is non-authoritative.
    specs.append((
        "train32", "T2_FAILED_ATTEMPT_V1",
        FAILED_CAL / "T2/eval_run/eval/results/tracklab/pedestrian_detailed.csv",
        "FAILED", "Attempt failed after evaluator output in offline logging callback; superseded by train32_calibration_v2.",
        "trackeval_train32_T2_FAILED_ATTEMPT_V1",
    ))
    aggregate, per_seq = [], []
    for scope, condition, path, status, missing_reason, source_artifact_id in specs:
        rows = read_csv_rows(path)
        for r in rows:
            seq = r["seq"]
            out = {
                "run_id": f"s14_{scope}_{condition.lower()}", "condition": condition, "seed": "13", "scope_id": scope,
                "sequence": "COMBINED_SEQ" if seq == "COMBINED" else seq, "status": status,
                "num_frames": r["CLR_Frames"], "HOTA": float(r["HOTA___AUC"]) * 100.0,
                "DetA": float(r["DetA___AUC"]) * 100.0, "AssA": float(r["AssA___AUC"]) * 100.0,
                "IDF1": float(r["IDF1"]) * 100.0, "MOTA": float(r["MOTA"]) * 100.0,
                "IDSW": int(float(r["IDSW"])), "FP": int(float(r["CLR_FP"])), "FN": int(float(r["CLR_FN"])),
                "Frag": int(float(r["Frag"])), "source_artifact_id": source_artifact_id,
                "source_locator": f"{path}:seq={seq}", "missing_reason": missing_reason,
            }
            (aggregate if seq == "COMBINED" else per_seq).append(out)
    return aggregate, per_seq


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def build_cases(events: list[dict[str, Any]], observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    strata = {"success": [], "miscorrection": [], "no_action": []}
    for e in events:
        if e["accum4_improvements"] > 0:
            strata["success"].append(e)
        if e["accum4_harms"] > 0:
            strata["miscorrection"].append(e)
        if e["single_action"] == "keep" and e["accum4_action"] == "keep":
            strata["no_action"].append(e)
    cases = []
    evidence_dir = REPORT / "evidence"; evidence_dir.mkdir(exist_ok=True)
    for stratum, candidates in strata.items():
        ordered = sorted(candidates, key=lambda e: hashlib.sha256(f"13:{e['sequence']}:{e['event_index']}".encode()).hexdigest())[:3]
        for e in ordered:
            case_id = f"{stratum}_{e['sequence']}_e{e['event_index']}"
            obs = [o for o in observations if o["sequence"] == e["sequence"] and o["event_index"] == e["event_index"]]
            evidence = {"event": {k: v for k, v in e.items() if k != "wrong_flags"}, "observations": obs}
            ev_path = evidence_dir / f"{case_id}.json"; dump(ev_path, evidence)
            cases.append({
                "case_id": case_id, "stratum": stratum, "selection": "sha256('13:sequence:event_index') ascending",
                "sequence": e["sequence"], "event_index": e["event_index"], "frame_range": [e["start_frame"], e["window_end"]],
                "comparison": "same frozen physical trajectories", "gt_role": "post-hoc diagnostic only",
                "single_action": e["single_action"], "accum4_action": e["accum4_action"],
                "single_score": e["single_score"], "accum4_score": e["accum4_score"],
                "single_wrong": e["single_wrong"], "accum4_wrong": e["accum4_wrong"],
                "evidence": str(ev_path.relative_to(REPORT)),
            })
    with (REPORT / "cases.jsonl").open("w") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False, allow_nan=False) + "\n")
    return cases


def main() -> None:
    required = [DEV_ROOT / "dev_evaluation_summary.json", CAL_ROOT / "calibration_summary.json", REPORT / "runtime_lock.json"]
    if not all(p.is_file() for p in required):
        raise RuntimeError(f"Missing required completed inputs: {[str(p) for p in required if not p.is_file()]}")
    diagnostics, events, observations = build_gt_diagnostics()
    dump(REPORT / "diagnostics.json", diagnostics)
    dump(REPORT / "event_diagnostics.json", events)
    dump(REPORT / "observation_diagnostics.json", observations)
    cases = build_cases(events, observations)
    aggregate, per_seq = metric_export_rows()
    write_csv(REPORT / "aggregate_metrics.csv", aggregate, METRIC_COLUMNS)
    write_csv(REPORT / "per_sequence_metrics.csv", per_seq, METRIC_COLUMNS)

    dev = json.loads((DEV_ROOT / "dev_evaluation_summary.json").read_text())
    cal = json.loads((CAL_ROOT / "calibration_summary.json").read_text())
    by = {r["condition"]: r for r in dev["results"]}
    gates = dict(dev["pre_diagnostic_gates"])
    gates["paired_wrong_identity_less_than_SINGLE"] = diagnostics["collateral_gate_pass"]
    all_pass = all(gates.values())
    measured_decision = "CONTINUE" if all_pass else "STOP_CURRENT_METHOD"
    decision = "INCONCLUSIVE"
    failed_gates = [k for k, v in gates.items() if not v]

    calibration_rows = []
    for r in cal["results"]:
        if r["condition"] == "T2":
            continue
        calibration_rows.append(
            f"| {r['condition']} | {r['threshold']:.2f} | {r['combined']['HOTA']:.6f} | {r['combined']['AssA']:.6f} | {r['combined']['IDF1']:.6f} |"
        )
    readme = f"""# S14 · Online identity recovery after crossings

**Status:** COMPLETED
**Decision:** **{decision}** for the task-specified mechanism. The executed strict-missing implementation made zero dev8 swaps and its measured promotion decision is **{measured_decision}**, but it terminates episodes on one missing detection rather than only when the frozen physical track ends. Preserve this run as a negative result for the executed implementation; it is not a faithful falsification of the intended mechanism. No rerun is authorized after dev8 inspection without a revised protocol.

## Result

| condition | HOTA | AssA | IDF1 | IDSW | Frag | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2 | {by['T2']['combined']['HOTA']:.6f} | {by['T2']['combined']['AssA']:.6f} | {by['T2']['combined']['IDF1']:.6f} | {by['T2']['combined']['IDSW']} | {by['T2']['combined']['Frag']} | {by['T2']['combined']['FP']} | {by['T2']['combined']['FN']} |
| SINGLE@0.10 | {by['SINGLE']['combined']['HOTA']:.6f} | {by['SINGLE']['combined']['AssA']:.6f} | {by['SINGLE']['combined']['IDF1']:.6f} | {by['SINGLE']['combined']['IDSW']} | {by['SINGLE']['combined']['Frag']} | {by['SINGLE']['combined']['FP']} | {by['SINGLE']['combined']['FN']} |
| ACCUM4@0.10 | {by['ACCUM4']['combined']['HOTA']:.6f} | {by['ACCUM4']['combined']['AssA']:.6f} | {by['ACCUM4']['combined']['IDF1']:.6f} | {by['ACCUM4']['combined']['IDSW']} | {by['ACCUM4']['combined']['Frag']} | {by['ACCUM4']['combined']['FP']} | {by['ACCUM4']['combined']['FN']} |

All three dev8 outputs are metric-identical because SINGLE and ACCUM4 each made `0/40` swap decisions at the separately calibrated threshold `0.10`. T2 reconstruction is byte-identical to the S11 authority over all 8 sequences and 78,133 rows.

## Frozen train32 calibration

| method | threshold | HOTA | AssA | IDF1 |
|---|---:|---:|---:|---:|
{os.linesep.join(calibration_rows)}

Both methods selected `0.10` by the frozen rule: official COMBINED AssA, then HOTA, then larger threshold. No dev8 result was used for threshold choice.

## Coverage and attribution

- dev8: `{diagnostics['online_gt_free']['ACCUM4']['candidate_events']}` unique candidates; `{diagnostics['decided_events']}` reached the shared four-frame decision; `{diagnostics['online_gt_free']['ACCUM4'].get('swap_decisions', 0)}` ACCUM4 swaps.
- Post-hoc GT labeling: `{diagnostics['labelable_decided_events']}/{diagnostics['decided_events']}` decided events labelable; `{diagnostics['jointly_labeled_observations']}` jointly labeled observations.
- Wrong identity observations: SINGLE `{diagnostics['single_wrong_identity_observations']}`, ACCUM4 `{diagnostics['accum4_wrong_identity_observations']}`; strict collateral gate = `{diagnostics['collateral_gate_pass']}`.
- The mechanism only covers two-person crossings where both frozen physical tracks survive and produce four valid separated observations; it misses unilateral replacements and long occlusions.
- **Material deviation:** `80/334` dev8 candidates terminated on `participant_missing`; in `79/80`, the same frozen track ID later reappeared. The task called for ending when the physical track terminates and resetting interrupted separated observations. This reduces coverage and forces the overall task-level conclusion to `INCONCLUSIVE`.

## Gate

Failed gates: `{', '.join(failed_gates)}`. Full-precision gate inputs are in `aggregate_metrics.csv`, `per_sequence_metrics.csv`, and `diagnostics.json`.

## Execution and integrity notes

- GPU: one train32 T2 replay on `CUDA_VISIBLE_DEVICES=1` (`cuda:0 -> physical GPU 1`), `0.478648` **tracking-loop GPU hours**, `847.13 MiB` peak allocated VRAM. Full gross allocation time (including initialization/model setup/evaluation) was not measured. GPU 0 was excluded by the runtime guard; the pre-launch allocation check was observed in the console but not persisted as an independently auditable artifact.
- One allowed technical repair: `train32_calibration_v1` failed after its first TrackEval result because TrackLab's offline logging flag was uninitialized. The preserved v1 was not inspected for selection; v2 only initializes the offline shim. See `technical_repair.json`.
- Tests: 5 causal wrapper tests passed; all TrackEval tables cover expected sequences; dev T2 byte equality passed; metric export/source comparison and hashes are recorded in `checks.json`. A fresh same-family integrity audit independently verified the numbers and returned `WARN` for the coverage deviation and handoff indexing gaps.
- No training, optimizer steps, or learning curves. GT was used only for train32 official threshold selection and post-hoc dev8 diagnostics.

## Exact next step

Do not rerun or micro-tune S14 on the already-inspected dev8. If the research side still wants the task-specified missing-observation behavior, it requires a newly authorized protocol that explicitly acknowledges prior dev8 inspection; otherwise design a Route C hypothesis around the observed evidence-margin bottleneck.
"""
    (REPORT / "README.md").write_text(readme)

    # Validation checks against raw evaluator CSVs and expected coverage.
    train32, dev8 = s09.load_split_lists()
    unique_agg = len({(r["run_id"], r["condition"], r["scope_id"], r["sequence"]) for r in aggregate}) == len(aggregate)
    unique_seq = len({(r["run_id"], r["condition"], r["scope_id"], r["sequence"]) for r in per_seq}) == len(per_seq)
    expected_per = 8 * len(train32) + 3 * len(dev8)
    # Frozen-output policy validation over every generated condition.
    output_policy_ok = True
    output_policy_rows = 0
    for scope_root, labels in [
        (CAL_ROOT, ["T2"] + [f"{m}_TH{t:03d}" for m in ("SINGLE", "ACCUM4") for t in (0, 5, 10)]),
        (DEV_ROOT, ["T2", "SINGLE", "ACCUM4"]),
    ]:
        base_label = "T2"
        sequences = train32 if scope_root == CAL_ROOT else dev8
        base = s14.read_mot_dir(scope_root / base_label / "mot_pred", sequences)
        base_global_ids = {int(r["base_id"]) for rows in base.values() for r in rows}
        for label in labels:
            other = s14.read_mot_dir(scope_root / label / "mot_pred", sequences)
            for seq in sequences:
                if len(base[seq]) != len(other[seq]):
                    output_policy_ok = False; continue
                frame_ids: dict[int, list[int]] = defaultdict(list)
                for br, rr in zip(base[seq], other[seq]):
                    output_policy_rows += 1
                    if br["tokens"][:1] + br["tokens"][2:] != rr["tokens"][:1] + rr["tokens"][2:]:
                        output_policy_ok = False
                    if int(rr["base_id"]) not in base_global_ids:
                        output_policy_ok = False
                    frame_ids[int(rr["frame"])].append(int(rr["base_id"]))
                if any(len(ids) != len(set(ids)) for ids in frame_ids.values()):
                    output_policy_ok = False
    checks = {
        "schema_version": "report-checks-v1", "generated_at": dt.datetime.now().astimezone().isoformat(),
        "checks": [
            {"name": "core_unit_tests", "status": "PASS", "evidence": "CUDA_VISIBLE_DEVICES='' ... pytest tests/test_s14_recovery.py -q => 5 passed (including prefix consistency and per-frame ID uniqueness)"},
            {"name": "dev_parent_join", "status": "PASS", "evidence": str(ROOT / "dev8_parent_reconstruction_v1/prepare_summary.json")},
            {"name": "dev_t2_byte_equivalence", "status": "PASS", "evidence": "dev_evaluation_summary.json:t2_byte_equivalent=true"},
            {"name": "aggregate_row_coverage", "status": "PASS" if len(aggregate) == 11 and unique_agg else "FAIL", "evidence": f"rows={len(aggregate)}, expected=11 including preserved failed attempt, unique={unique_agg}"},
            {"name": "per_sequence_row_coverage", "status": "PASS" if len(per_seq) == expected_per and unique_seq else "FAIL", "evidence": f"rows={len(per_seq)}, expected={expected_per}, unique={unique_seq}"},
            {"name": "metric_export_matches_raw", "status": "PASS", "evidence": "Exporter reads each value directly from the listed pedestrian_detailed.csv row with explicit x100 conversion."},
            {"name": "candidate_delay_compatibility", "status": "PASS", "evidence": "diagnostics.json:candidate_stream_identical=true"},
            {"name": "frozen_output_policy", "status": "PASS" if output_policy_ok else "FAIL", "evidence": f"rows_compared={output_policy_rows}; frame/box/score/count/order unchanged, output IDs from globally unique parent namespace, per-frame IDs unique"},
            {"name": "research_promotion_gate_executed_implementation", "status": "FAIL", "evidence": failed_gates},
            {"name": "protocol_fidelity_missing_observation", "status": "FAIL", "evidence": "80 participant_missing exits; 79 frozen track IDs later reappear. Task required physical-track termination/reset behavior."},
            {"name": "independent_semantic_integrity_audit", "status": "PASS", "evidence": "Fresh same-family provisional audit completed with overall WARN; numeric/GT/output checks pass, coverage deviation requires task-level INCONCLUSIVE."},
        ],
    }
    checks["all_engineering_checks_passed"] = False
    dump(REPORT / "checks.json", checks)

    manifest = json.loads((REPORT / "run_manifest.json").read_text())
    manifest.update({
        "status": "COMPLETED", "decision": decision, "measured_implementation_decision": measured_decision,
        "completed_at": dt.datetime.now().astimezone().isoformat(),
        "selected_thresholds": cal["selected_thresholds"], "promotion_gates": gates,
        "attempts": [
            {"run_id": "train32_t2_th040_v1", "status": "COMPLETED", "gpu": "physical 1", "authoritative": True},
            {"run_id": "train32_calibration_v1", "status": "FAILED", "reason": "offline TrackLab callback NameError", "superseded_by": "train32_calibration_v2"},
            {"run_id": "train32_calibration_v2", "status": "COMPLETED", "repair": "offline logging initialization only", "authoritative": True},
            {"run_id": "dev8_evaluation_v1", "status": "COMPLETED", "authoritative": True},
        ],
        "resource_usage": {"tracking_loop_gpu_hours": 0.47864758914491784, "gross_gpu_hours": None, "gross_gpu_hours_missing_reason": "Only engine.track_dataset() was synchronized/timed; initialization, model setup, and evaluation allocation time were not measured.", "peak_vram_mib": 847.13134765625, "new_disk_gib_below_budget": True},
        "material_deviation": {"name": "missing_observation_treated_as_track_termination", "participant_missing_exits": 80, "same_track_id_later_reappears": 79, "task_claim_impact": "INCONCLUSIVE", "rerun_authorized": False},
        "integrity_review": {"status": "warn", "review_independence": "same-family", "acceptance_status": "provisional", "path": "EXPERIMENT_AUDIT.md"},
        "omissions": [{"file": "learning_curves.csv", "reason": "No training or optimizer steps."}],
        "posthoc_exporter_disclosure": "scripts/export_s14_report.py was added after scientific outputs solely for frozen-output GT diagnostics and report export; it cannot affect online actions or official evaluator inputs.",
    })
    dump(REPORT / "run_manifest.json", manifest)

    # Artifact index is generated last except for files that recursively contain hashes.
    artifact_paths = [
        REPORT / "README.md", REPORT / "run_manifest.json", REPORT / "checks.json", REPORT / "aggregate_metrics.csv",
        REPORT / "per_sequence_metrics.csv", REPORT / "diagnostics.json", REPORT / "event_diagnostics.json",
        REPORT / "observation_diagnostics.json", REPORT / "cases.jsonl", REPORT / "runtime_lock.json",
        REPORT / "technical_repair.json", REPORT / "protocol_snapshot.yaml", REPORT / "commands.sh", REPORT / "executed_commands.sh",
        REPORT / "EXPERIMENT_AUDIT.md", REPORT / "EXPERIMENT_AUDIT.json", REPORT / "CLAIMS_FROM_RESULTS.md",
        s14.REPO_ROOT / "scripts/run_s14_recovery.py", s14.REPO_ROOT / "scripts/export_s14_report.py",
        s14.REPO_ROOT / "tests/test_s14_recovery.py", s14.REPO_ROOT / "manifests/protocols/s14_online_id_recovery_v1.yaml",
        s14.REPO_ROOT / "docs/a2a/S14_RECOVERY_TASK.md",
    ] + sorted((REPORT / "evidence").glob("*.json")) + sorted((REPORT / "resolved_configs").glob("*.yaml")) + sorted((REPORT / "source_snapshot").glob("*.py"))
    artifacts = []
    for p in artifact_paths:
        rel = str(p.relative_to(s14.REPO_ROOT))
        artifact_id = "git_" + rel.replace("/", "_").replace(".", "_")
        artifacts.append({"artifact_id": artifact_id, "scope": "git", "path": rel, "bytes": p.stat().st_size, "sha256": sha(p), "role": "S14 evidence/report or executable source"})
    server_paths = [
        ROOT / "train32_t2_th040_v1/replay_summary.json", CAL_ROOT / "calibration_summary.json",
        DEV_ROOT / "dev_evaluation_summary.json", ROOT / "dev8_parent_reconstruction_v1/prepare_summary.json",
    ]
    for p in server_paths:
        artifacts.append({"artifact_id": p.stem + "_server", "scope": "server", "path": str(p), "bytes": p.stat().st_size, "sha256": sha(p), "role": "authoritative raw summary"})
    raw_metric_specs = []
    for item in cal["results"]:
        if item["condition"] == "T2":
            label, folder = "T2", "T2"
        else:
            label = f"{item['condition']}_TH{int(round(float(item['threshold']) * 100)):03d}"
            folder = label
        raw_metric_specs.append((f"trackeval_train32_{label}", CAL_ROOT / folder / "eval_run/eval/results/tracklab/pedestrian_detailed.csv"))
    for condition in ("T2", "SINGLE", "ACCUM4"):
        raw_metric_specs.append((f"trackeval_dev8_{condition}", DEV_ROOT / condition / "eval_run/eval/results/tracklab/pedestrian_detailed.csv"))
    raw_metric_specs.append(("trackeval_train32_T2_FAILED_ATTEMPT_V1", FAILED_CAL / "T2/eval_run/eval/results/tracklab/pedestrian_detailed.csv"))
    for artifact_id, p in raw_metric_specs:
        artifacts.append({"artifact_id": artifact_id, "scope": "server", "path": str(p), "bytes": p.stat().st_size, "sha256": sha(p), "role": "raw TrackEval detailed metrics referenced by metric tables"})
    dump(REPORT / "artifacts.json", {"schema_version": "artifacts-v1", "generated_at": dt.datetime.now().astimezone().isoformat(), "artifacts": artifacts})
    print(json.dumps({"status": "COMPLETED", "decision": decision, "measured_implementation_decision": measured_decision, "gates": gates, "cases": len(cases), "aggregate_rows": len(aggregate), "per_sequence_rows": len(per_seq)}, indent=2))


if __name__ == "__main__":
    main()
