#!/usr/bin/env python3
"""Official CPU-only TrackEval, CLEAR breakdown, and static DetA detector scorer for S37 (envs/s01-motip)."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from s37_common import DANCE_ROOT, DATA, SPORTS_ROOT, now, read, write


def score_detector(args):
    from export_s17 import extract, frame_metrics
    sys.path.insert(0, str(DATA / "third_party/MOTIP/TrackEval"))
    import trackeval

    gt_root = Path(args.gt_root)
    det_root = Path(args.det_root)
    seqs = sorted(s.strip() for s in args.seqs.split(",") if s.strip())
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    seq_info = {}
    det_data = {}
    total_frames = 0
    for seq in seqs:
        fdir = det_root / seq
        meta = read(fdir / "summary.json")
        if meta.get("gt_read") is not False:
            raise RuntimeError(f"gt_read != False in {fdir}")
        nf = int(meta["frames"])
        total_frames += nf
        seq_info[seq] = nf
        offsets = np.load(fdir / "index.npz", allow_pickle=False)["offsets"]
        n_b = int(meta["boxes"])
        boxes = np.memmap(fdir / "boxes.bin", np.float32, mode="r", shape=(n_b, 5)) if n_b else np.empty((0, 5), np.float32)
        det_data[seq] = (offsets, np.array(boxes, dtype=np.float32))

    scores = {}
    for th in thresholds:
        label = f"det_{th:.2f}"
        tr_dir = out_dir / "tmp_tr" / label
        tr_dir.mkdir(parents=True, exist_ok=True)
        for seq in seqs:
            offsets, boxes = det_data[seq]
            if len(boxes):
                keep = boxes[:, 4] >= np.float32(th)
                prefix = np.r_[0, keep.cumsum(dtype=np.int64)]
                sub_off = prefix[offsets]
                sub_box = boxes[keep]
            else:
                sub_off, sub_box = offsets, boxes
            with (tr_dir / f"{seq}.txt").open("w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                for fi, (a, b) in enumerate(zip(sub_off, sub_off[1:]), 1):
                    for did, (x1, y1, x2, y2, sc) in enumerate(sub_box[a:b], a + 1):
                        w.writerow([fi, did, float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(sc), -1, -1, -1])

        dataset = trackeval.datasets.MotChallenge2DBox(
            dict(
                GT_FOLDER=str(gt_root),
                TRACKERS_FOLDER=str(out_dir / "tmp_tr"),
                TRACKERS_TO_EVAL=[label],
                TRACKER_SUB_FOLDER="",
                BENCHMARK="MOT17",
                SPLIT_TO_EVAL="train",
                SKIP_SPLIT_FOL=True,
                SEQ_INFO=seq_info,
                DO_PREPROC=True,
                PRINT_CONFIG=False,
            )
        )
        metric = trackeval.metrics.HOTA(dict(PRINT_CONFIG=False))
        distinct = {}
        for seq in seqs:
            sample = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(label, seq), "pedestrian")
            values = sample["similarity_scores"]
            if len(values) != seq_info[seq]:
                raise RuntimeError(f"Frame mismatch on {seq}: {len(values)} != {seq_info[seq]}")
            distinct[seq] = metric.combine_sequences({idx: frame_metrics(metric, x) for idx, x in enumerate(values)})
        combined = metric.combine_sequences(distinct)
        rows = {seq: extract(metric, sc, seq_info[seq], 0.0, None) for seq, sc in distinct.items()}
        overall = extract(metric, combined, total_frames, 0.0, None)
        for row in (*rows.values(), overall):
            row.pop("trainable_params", None)
            row.pop("ms_per_frame", None)
        scores[f"{th:.2f}"] = dict(overall=overall, per_sequence=rows)

    shutil.rmtree(out_dir / "tmp_tr", ignore_errors=True)
    best_th = max(thresholds, key=lambda t: (scores[f"{t:.2f}"]["overall"]["DetA"], t))
    best_row = scores[f"{best_th:.2f}"]["overall"]
    res = dict(
        at=now(),
        mode="detector_static_deta",
        gt_root=str(gt_root),
        det_root=str(det_root),
        sequences=seqs,
        total_frames=total_frames,
        best_threshold=best_th,
        best_static_DetA=float(best_row["DetA"]),
        best_overall=best_row,
        all_thresholds=scores,
    )
    write(out_dir / "detector_static_eval.json", res)
    print(json.dumps({"best_threshold": best_th, "best_static_DetA": best_row["DetA"], "DetRe": best_row["DetRe"], "DetPr": best_row["DetPr"]}, indent=2))


def score_tracker(args):
    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace

    tracker_root = Path(args.tracker_root)
    conditions = sorted(c.strip() for c in args.conditions.split(",") if c.strip())
    seqs = sorted(s.strip() for s in args.seqs.split(",") if s.strip())
    data_root = Path(args.gt_root)
    strata = json.loads(Path(args.strata_json).read_text()) if args.strata_json else None
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    scores = evaluate_trackers(tracker_root, conditions, seqs, out_dir, data_root=data_root, strata=strata)

    clear = {}
    events = {}
    gt_sigs = {}
    if args.with_clear:
        dataset = trackeval_dataset(tracker_root, out_dir, data_root=data_root, conditions=conditions)
        for cond in conditions:
            items = {}
            events[cond] = {}
            gt_sigs[cond] = {}
            for seq in seqs:
                data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(cond, seq), "pedestrian")
                gt_sigs[cond][seq] = hashlib.sha256(
                    json.dumps(
                        [(ids.tolist(), boxes.tolist()) for ids, boxes in zip(data["gt_ids"], data["gt_dets"])],
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()
                trace = clear_event_trace(data)
                rows = trace["idsw_events"]
                if len(rows) != scores[cond]["per_sequence"][seq]["IDSW"]:
                    raise RuntimeError(f"CLEAR event mismatch on {cond}/{seq}")
                events[cond][seq] = trace
                items[seq] = dict(
                    idsw=len(rows),
                    high_overlap=sum(r["heavy_gt_overlap_iou030"] for r in rows),
                    after_gap=sum(r["gap_unmatched_frames"] > 0 for r in rows),
                )
            clear[cond] = dict(
                per_sequence=items,
                combined={k: sum(r[k] for r in items.values()) for k in ("idsw", "high_overlap", "after_gap")},
            )

    summary = dict(
        at=now(),
        gt_root=str(data_root),
        sequences=seqs,
        conditions=conditions,
        strata=strata,
        scores=scores,
        clear_overlap=clear,
        gt_sigs=gt_sigs,
    )
    write(out_dir / "metrics_summary.json", summary)
    if events:
        write(out_dir / "clear_events.json", events)
    print(json.dumps({c: scores[c]["COMBINED_SEQ"] for c in conditions}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["tracker", "detector"])
    p.add_argument("--gt-root", default="")
    p.add_argument("--gt-split", default="")
    p.add_argument("--dataset", default="dancetrack", choices=["dancetrack", "sportsmot"])
    p.add_argument("--tracker-root", default="")
    p.add_argument("--det-root", default="")
    p.add_argument("--conditions", default="")
    p.add_argument("--seqs", required=True)
    p.add_argument("--strata-json", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--with-clear", action="store_true")
    args = p.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("Official TrackEval scoring must run on CPU only (CUDA_VISIBLE_DEVICES='')")

    if not args.gt_root:
        base = DANCE_ROOT if args.dataset == "dancetrack" else SPORTS_ROOT
        args.gt_root = str(base / args.gt_split)

    if args.mode == "detector":
        score_detector(args)
    else:
        score_tracker(args)


if __name__ == "__main__":
    main()
