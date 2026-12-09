#!/usr/bin/env python3
"""S26 CPU TrackEval, CLEAR IDSW breakdown, and promotion gate reconciliation on val25."""

import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np

from s26_assets import DATASET, MOTIP_ROOT, RUN, SPEC, read, sha, write
from s26_detector import feature_folder
from s26_trackers import ALL_ARMS, B0, B1_PAFPN, B1_VIT, B2_PAFPN, B2_VIT, MOTIP_BASE, MOTIP_OUR


THRESHOLDS = tuple(SPEC["model_and_training_policy"]["stage_b_detector_finetune"]["eval_thresholds"])
TRACKERS = RUN / "val_trackers"


def frozen_val():
    val = read(RUN / "input_inventory.json")["sequences"]["val"]
    for name, row in val.items():
        if sha(Path(row["path"]) / "gt/gt.txt") != row["gt_sha256"]:
            raise RuntimeError(f"frozen val25 GT changed: {name}")
    return val


def load_boxes(seq):
    fdir = feature_folder("val", seq)
    meta = read(fdir / "summary.json")
    n = int(meta["boxes"])
    with np.load(fdir / "index.npz", allow_pickle=False) as idx:
        offsets = idx["offsets"]
    boxes = np.memmap(fdir / "boxes.bin", np.float32, mode="r", shape=(n, 5)) if n else np.empty((0, 5), np.float32)
    return offsets, boxes, meta


def restrict(offsets, boxes, threshold):
    if not len(boxes):
        return offsets.copy(), boxes.copy()
    keep = np.asarray(boxes[:, 4] >= np.float32(threshold))
    prefix = np.r_[0, keep.cumsum(dtype=np.int64)]
    return prefix[offsets], np.asarray(boxes[keep], dtype=np.float32)


def detector_eval():
    from export_s17 import extract, frame_metrics

    sys.path.insert(0, str(MOTIP_ROOT / "TrackEval"))
    import trackeval

    val = frozen_val()
    dest = RUN / "detector_probe"
    data = {seq: load_boxes(seq)[:2] for seq in val}
    scores = {}
    for threshold in THRESHOLDS:
        label = f"yolox_{threshold:.2f}"
        tracker = dest / label
        tracker.mkdir(parents=True, exist_ok=True)
        for name, (all_offsets, all_boxes) in data.items():
            offsets, boxes = restrict(all_offsets, all_boxes, threshold)
            with (tracker / f"{name}.txt").open("w", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                for i, (a, b) in enumerate(zip(offsets, offsets[1:]), 1):
                    for det, (x, y, xx, yy, score) in enumerate(boxes[a:b], a + 1):
                        writer.writerow([i, det, float(x), float(y), float(xx - x), float(yy - y), float(score), -1, -1, -1])
        dataset = trackeval.datasets.MotChallenge2DBox(
            dict(
                GT_FOLDER=str(DATASET / "val"),
                TRACKERS_FOLDER=str(dest),
                TRACKERS_TO_EVAL=[label],
                TRACKER_SUB_FOLDER="",
                BENCHMARK="MOT17",
                SPLIT_TO_EVAL="train",
                SKIP_SPLIT_FOL=True,
                SEQ_INFO={k: row["frames"] for k, row in val.items()},
                DO_PREPROC=True,
                PRINT_CONFIG=False,
            )
        )
        metric = trackeval.metrics.HOTA(dict(PRINT_CONFIG=False))
        distinct = {}
        for seq in val:
            sample = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(label, seq), "pedestrian")
            values = sample["similarity_scores"]
            if len(values) != val[seq]["frames"]:
                raise RuntimeError("detector eval lost frames")
            distinct[seq] = metric.combine_sequences({idx: frame_metrics(metric, x) for idx, x in enumerate(values)})
        combined = metric.combine_sequences(distinct)
        rows = {seq: extract(metric, sc, val[seq]["frames"], 0.0, None) for seq, sc in distinct.items()}
        overall = extract(metric, combined, 25508, 0.0, None)
        for row in (*rows.values(), overall):
            row.pop("trainable_params", None)
            row.pop("ms_per_frame", None)
        scores[str(threshold)] = dict(overall=overall, per_sequence=rows)
    picked = max(THRESHOLDS, key=lambda v: (scores[str(v)]["overall"]["DetA"], v))
    deta = float(scores[str(picked)]["overall"]["DetA"])
    gate_spec = SPEC["evaluation_and_gates"]["stage_b_detector_gate_val25"]
    state = "DETECTOR_GATE_NOT_MET" if deta < float(gate_spec["hard_stop_deta_below"]) else "WARN" if deta < float(gate_spec["target_deta_min"]) else "PASS"
    write(
        RUN / "stage_b_detector_gate.json",
        dict(
            status=state,
            threshold=picked,
            deta=deta,
            target=float(gate_spec["target_deta_min"]),
            hard_stop=float(gate_spec["hard_stop_deta_below"]),
            values=scores,
            frames=25508,
            gt_role="offline static detection threshold comparison and Stage B gate",
        ),
    )
    print(f"Stage B gate: {state} DetA={deta:.4f} (best threshold={picked})", flush=True)


def native_eval():
    from s23_track import native_rollout

    val = frozen_val()
    folder = TRACKERS / B0
    folder.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for seq, meta in sorted(val.items()):
        offsets, boxes, _ = load_boxes(seq)
        # B0 uses full >= 0.10 detection cache so ByteTrack can associate 0.10..0.60 low detections.
        output, _ = native_rollout(np.asarray(boxes, dtype=np.float32), offsets, meta)
        prefix = None
        if seq == sorted(val)[0]:
            front, _ = native_rollout(np.asarray(boxes[:int(offsets[200])], dtype=np.float32), offsets[:201].copy(), meta)
            if front != [r for r in output if int(r.split(",", 1)[0]) <= 200]:
                raise RuntimeError("B0 native OC-SORT changed under 200-frame truncation")
            prefix = dict(frames=200, rows=len(front))
        path = folder / f"{seq}.txt"
        path.write_text("".join(output))
        receipts[seq] = dict(rows=len(output), frames=int(meta["frames"]), sha256=sha(path), prefix=prefix, gt_read=False)
    write(RUN / f"{B0}_val_receipt.json", dict(arm=B0, status="COMPLETED", sequences=receipts, gt_read=False))
    print(f"Stage B native {B0} replay complete across {len(receipts)} val25 sequences.", flush=True)


def official_eval(label, conditions):
    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace

    val = frozen_val()
    receipts = {}
    for arm in conditions:
        if arm == B0:
            rec = read(RUN / f"{B0}_val_receipt.json")
        else:
            rec = read(RUN / f"{arm}_val_receipt.json")
        if rec["gt_read"] or set(rec["sequences"]) != set(val):
            raise RuntimeError(f"val25 coverage/GT mismatch for {arm}")
        for seq, row in rec["sequences"].items():
            if sha(TRACKERS / arm / f"{seq}.txt") != row["sha256"]:
                raise RuntimeError(f"trajectory hash mismatch for {arm}/{seq}")
        receipts[arm] = rec

    output = RUN / "official" / label
    values = evaluate_trackers(TRACKERS, list(conditions), sorted(val), output, data_root=DATASET / "val")
    dataset = trackeval_dataset(TRACKERS, output, data_root=DATASET / "val", conditions=list(conditions))
    clear = {}
    for condition in conditions:
        items = {}
        for seq in sorted(val):
            sample = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(condition, seq), "pedestrian")
            rows = clear_event_trace(sample)["idsw_events"]
            if len(rows) != values[condition]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError(f"CLEAR event count mismatch for {condition}/{seq}")
            items[seq] = dict(
                idsw=len(rows),
                high_overlap=sum(r["heavy_gt_overlap_iou030"] for r in rows),
                after_gap=sum(r["gap_unmatched_frames"] > 0 for r in rows),
            )
        clear[condition] = dict(
            per_sequence=items,
            combined={f: sum(r[f] for r in items.values()) for f in ("idsw", "high_overlap", "after_gap")},
        )
    write(output / "bundle.json", dict(scores=values, clear=clear, receipts=receipts, frames=25508, sequences=sorted(val)))
    print(f"Official TrackEval ({label}) finished cleanly for {conditions}.", flush=True)


def stage_d_gates():
    bundle = read(RUN / "official/stage_c/bundle.json")
    scores = bundle["scores"]
    clear = bundle["clear"]
    eff = {arm: read(RUN / "efficiency" / f"{arm}.json") for arm in ALL_ARMS}
    g = SPEC["evaluation_and_gates"]["stage_c_promotion_gates_to_s27_multiseed_and_test35"]

    def check_pair(name, left, right, rule):
        sl, sr = scores[left]["COMBINED_SEQ"], scores[right]["COMBINED_SEQ"]
        hota_gain = sr["HOTA"] - sl["HOTA"]
        assa_gain = sr["AssA"] - sl["AssA"]
        wins = sum(scores[right]["per_sequence"][s]["HOTA"] > scores[left]["per_sequence"][s]["HOTA"] for s in scores[left]["per_sequence"])
        fps_ok = True if "min_end_to_end_fps_gpu1" not in rule else eff[right]["fps"] >= float(rule["min_end_to_end_fps_gpu1"])
        checks = dict(
            min_hota=sr["HOTA"] >= float(rule["min_hota"]),
            hota_gain=hota_gain >= float(rule.get("b2_minus_b1_hota_min", rule.get("our_minus_base_hota_min"))),
            assa_gain=assa_gain >= float(rule.get("b2_minus_b1_assa_min", rule.get("our_minus_base_assa_min"))),
            fps=fps_ok,
        )
        return dict(
            track=name,
            left=left,
            right=right,
            passed=all(checks.values()),
            checks=checks,
            right_hota=sr["HOTA"],
            hota_gain=hota_gain,
            assa_gain=assa_gain,
            sequence_wins=wins,
            high_overlap_diff=clear[right]["combined"]["high_overlap"] - clear[left]["combined"]["high_overlap"],
            right_fps=eff[right]["fps"],
            right_vram_gib=eff[right]["peak_vram_gib"],
        )

    t1 = check_pair("track1_pafpn_rt", B1_PAFPN, B2_PAFPN, g["track1_pafpn_rt"])
    t2 = check_pair("track2_yolox_vda_motip", MOTIP_BASE, MOTIP_OUR, g["track2_yolox_vda_motip"])
    t3 = check_pair("track3_vit_train40", B1_VIT, B2_VIT, g["track3_vit_train40"])
    promoting = [row["track"] for row in (t1, t2, t3) if row["passed"]]
    write(
        RUN / "stage_d_gates.json",
        dict(
            status="PROMOTION_GATE_MET" if promoting else "PROMOTION_GATE_NOT_MET",
            qualifying_tracks=promoting,
            tracks=dict(track1_pafpn_rt=t1, track2_yolox_vda_motip=t2, track3_vit_train40=t3),
            efficiency=eff,
        ),
    )
    print("Stage D gates:", promoting or "NONE_PROMOTED", flush=True)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError("S26 scoring must run CPU-only")
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("detector", "native", "motion", "stage_c", "gates"))
    act = p.parse_args().action
    {
        "detector": detector_eval,
        "native": native_eval,
        "motion": lambda: official_eval("stage_b_motion", (B0,)),
        "stage_c": lambda: official_eval("stage_c", ALL_ARMS),
        "gates": stage_d_gates,
    }[act]()
