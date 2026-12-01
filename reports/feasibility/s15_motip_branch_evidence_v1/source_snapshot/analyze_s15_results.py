#!/usr/bin/env python3
"""Offline dev-gate and same-state GT diagnostics for S15."""

from __future__ import annotations

import configparser
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = Path("/media/imc/data/mot-data/runs/s15_motip_branch_evidence_v1")
ATTEMPTS = RUN_ROOT / "attempts"
DATA_ROOT = Path("/media/imc/data/mot-data/datasets/dancetrack/train")
EVAL = ATTEMPTS / "s15_c_dev_eval_v1" / "summary.json"
DEV = ATTEMPTS / "s15_c_dev_v1"
OUTPUT = ATTEMPTS / "s15_d_mechanism_v1"


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sequence_hw(sequence: str) -> tuple[int, int]:
    parser = configparser.ConfigParser()
    parser.read(DATA_ROOT / sequence / "seqinfo.ini")
    section = parser["Sequence"]
    return section.getint("imHeight"), section.getint("imWidth")


def load_gt(sequence: str) -> dict[int, list[dict[str, Any]]]:
    frames: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for line in (DATA_ROOT / sequence / "gt" / "gt.txt").read_text().splitlines():
        values = line.split(",")
        frame, identity = int(float(values[0])), int(float(values[1]))
        x, y, w, h = map(float, values[2:6])
        frames[frame].append({"id": identity, "xyxy": [x, y, x + w, y + h]})
    return frames


def cxcywh_norm_to_xyxy(box: list[float], height: int, width: int) -> list[float]:
    cx, cy, w, h = box
    return [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]


def iou(a: list[float], b: list[float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter) if area_a + area_b - inter > 0 else 0.0


def match_boxes(boxes: list[list[float]], gt_rows: list[dict[str, Any]], threshold: float = 0.5) -> dict[int, int]:
    if not boxes or not gt_rows:
        return {}
    overlaps = np.asarray([[iou(box, gt["xyxy"]) for gt in gt_rows] for box in boxes], dtype=np.float64)
    # Every legal edge gets a dominant cardinality reward, with IoU as the
    # second objective.  Stable row/column order breaks exact ties.
    cost = np.where(overlaps >= threshold, -1000.0 - overlaps, 0.0)
    row_ids, col_ids = linear_sum_assignment(cost)
    result = {}
    for row, col in zip(row_ids.tolist(), col_ids.tolist()):
        if overlaps[row, col] >= threshold:
            result[row] = int(gt_rows[col]["id"])
    return result


def event_gt_label(event: dict[str, Any], gt: dict[int, list[dict[str, Any]]], height: int, width: int) -> dict[str, Any]:
    trigger = event["trigger"]
    word_a, word_b = int(trigger["word_a"]), int(trigger["word_b"])
    anchor_records = []
    by_frame: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for word in (word_a, word_b):
        for observation in trigger["anchors"].get(str(word), []):
            by_frame[int(observation["frame"])].append((word, cxcywh_norm_to_xyxy(observation["box_cxcywh_normalized"], height, width)))
    word_matches: dict[int, list[int | None]] = {word_a: [], word_b: []}
    for frame, rows in sorted(by_frame.items()):
        matched = match_boxes([box for _, box in rows], gt.get(frame, []))
        for local_idx, (word, box) in enumerate(rows):
            identity = matched.get(local_idx)
            word_matches[word].append(identity)
            anchor_records.append({"frame": frame, "word": word, "gt_id": identity, "box_xyxy": box})
    anchored = all(
        len(word_matches[word]) >= 2
        and word_matches[word][-1] is not None
        and word_matches[word][-2] == word_matches[word][-1]
        for word in (word_a, word_b)
    )
    anchor_gt = {word: word_matches[word][-1] for word in (word_a, word_b)} if anchored else {}
    if anchored and anchor_gt[word_a] == anchor_gt[word_b]:
        anchored = False
        anchor_gt = {}

    valid_frames = [row for row in event["per_frame"] if row.get("both_visible") and "a_mapping" in row]
    final = valid_frames[-1] if valid_frames and valid_frames[-1]["frame"] == event["decision_frame"] else None
    result = {
        "event_key": event["event_key"], "sequence": event["sequence"],
        "trigger_frame": event["trigger_frame"], "decision_frame": event["decision_frame"],
        "anchored": anchored, "anchor_gt_by_word": {str(k): v for k, v in anchor_gt.items()},
        "anchor_observations": anchor_records, "decision_both_visible": final is not None,
        "choices": event["choices"], "reason": event["reason"],
    }
    if not anchored or final is None:
        return result
    det_ids = [int(final["det_i"]), int(final["det_j"])]
    boxes = [cxcywh_norm_to_xyxy(box, height, width) for box in final["boxes_cxcywh_normalized"]]
    local_match = match_boxes(boxes, gt.get(int(final["frame"]), []))
    det_to_gt = {det_ids[local]: identity for local, identity in local_match.items()}
    result["decision_det_to_gt"] = {str(k): v for k, v in det_to_gt.items()}
    result["a_mapping"] = final["a_mapping"]
    result["b_mapping"] = final["b_mapping"]
    if len(det_to_gt) != 2:
        return result
    mapping_by_branch = {"A": {int(d): int(w) for d, w in final["a_mapping"]}, "B": {int(d): int(w) for d, w in final["b_mapping"]}}
    correctness = {}
    for branch, mapping in mapping_by_branch.items():
        correctness[branch] = {
            str(det): bool(det_to_gt[det] == anchor_gt[mapping[det]]) for det in det_ids
        }
    result["correctness"] = correctness
    result["fully_labelable"] = True
    return result


def dev_gate(eval_summary: dict[str, Any]) -> dict[str, Any]:
    results = eval_summary["results"]
    mix = results["MIX"]["COMBINED_SEQ"]
    controls = ("NATIVE", "SELF", "PREFIX")
    best = {metric: max(results[c]["COMBINED_SEQ"][metric] for c in controls) for metric in ("HOTA", "AssA", "IDF1")}
    absolute = {"HOTA": mix["HOTA"] >= 59.1, "AssA": mix["AssA"] >= 42.85, "IDF1": mix["IDF1"] > 60.11731310289389}
    margins = {
        "HOTA": mix["HOTA"] - best["HOTA"],
        "AssA": mix["AssA"] - best["AssA"],
        "IDF1": mix["IDF1"] - best["IDF1"],
    }
    margin_pass = {"HOTA": margins["HOTA"] >= 0.5, "AssA": margins["AssA"] >= 0.75, "IDF1": margins["IDF1"] >= 0.5}
    strongest = sorted(controls, key=lambda c: (-results[c]["COMBINED_SEQ"]["HOTA"], -results[c]["COMBINED_SEQ"]["AssA"], 0 if c == "SELF" else 1))[0]
    sequence_deltas = {}
    wins = {}
    for control in ("NATIVE", strongest):
        deltas = {seq: results["MIX"]["per_sequence"][seq]["HOTA"] - results[control]["per_sequence"][seq]["HOTA"] for seq in results["MIX"]["per_sequence"]}
        sequence_deltas[control] = deltas
        wins[control] = {
            "wins": sum(value > 1e-8 for value in deltas.values()),
            "ties": sum(abs(value) <= 1e-8 for value in deltas.values()),
            "losses": sum(value < -1e-8 for value in deltas.values()),
        }
    return {
        "mix": mix, "best_control_per_metric": best, "absolute_pass": absolute,
        "margins_over_best_control_points": margins, "margin_pass": margin_pass,
        "strongest_other_control": strongest, "hota_sequence_wins": wins,
        "hota_sequence_deltas": sequence_deltas,
        "metric_and_sequence_gate_pass": all(absolute.values()) and all(margin_pass.values())
            and wins["NATIVE"]["wins"] >= 5 and wins[strongest]["wins"] >= 5,
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    evaluation = json.loads(EVAL.read_text())
    gate = dev_gate(evaluation)
    labels = []
    for event_file in sorted((DEV / "events" / "MIX").glob("*.jsonl")):
        sequence = event_file.stem
        height, width = sequence_hw(sequence)
        gt = load_gt(sequence)
        for line in event_file.read_text().splitlines():
            labels.append(event_gt_label(json.loads(line), gt, height, width))

    counters = Counter()
    comparisons = {control: Counter() for control in ("SELF", "PREFIX")}
    fully = 0
    for label in labels:
        counters["events"] += 1
        if label["anchored"]:
            counters["anchored"] += 1
        else:
            counters["anchor_unavailable"] += 1
        if not label.get("decision_both_visible"):
            counters["decision_missing"] += 1
        if not label.get("fully_labelable"):
            continue
        fully += 1
        if label["a_mapping"] == label["b_mapping"]:
            counters["same_mapping"] += 1
        for control in ("SELF", "PREFIX"):
            mix_branch = label["choices"]["MIX"]
            control_branch = label["choices"][control]
            if mix_branch == control_branch:
                comparisons[control]["same_choice_detections"] += 2
            for det in label["correctness"][mix_branch]:
                mix_ok = label["correctness"][mix_branch][det]
                control_ok = label["correctness"][control_branch][det]
                comparisons[control]["labelable_detections"] += 1
                if mix_ok and not control_ok:
                    comparisons[control]["recovered"] += 1
                elif not mix_ok and control_ok:
                    comparisons[control]["harmed"] += 1
                else:
                    comparisons[control]["unchanged"] += 1
    mechanism = {}
    for control, count in comparisons.items():
        mechanism[control] = dict(count)
        mechanism[control]["net_recovered_minus_harmed"] = count["recovered"] - count["harmed"]
        mechanism[control]["gate_positive"] = mechanism[control]["net_recovered_minus_harmed"] > 0
    result = {
        "status": "COMPLETED", "gt_role": "offline mechanism labeling only; never used by trigger, branching, scoring, or commit",
        "matching": "IoU>=0.5; maximize legal match count then total IoU; stable input order tie break",
        "dev_gate": gate, "event_coverage": dict(counters), "fully_labelable_events": fully,
        "mechanism_vs_controls": mechanism,
        "mechanism_gate_pass": all(value["gate_positive"] for value in mechanism.values()),
        "labels_file": str(OUTPUT / "event_gt_labels.jsonl"),
    }
    (OUTPUT / "event_gt_labels.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in labels))
    json_dump(OUTPUT / "summary.json", result)
    print(json.dumps({"dev_gate_pass": gate["metric_and_sequence_gate_pass"], "mechanism_gate_pass": result["mechanism_gate_pass"], "fully_labelable_events": fully, "mechanism": mechanism}))


if __name__ == "__main__":
    main()

