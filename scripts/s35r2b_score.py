#!/usr/bin/env python3
"""Official CPU-only TrackEval & CLEAR diagnostic scorer for S35-rev2b (envs/s01-motip)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from s35r2b_common import DANCE_ROOT, now, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracker-root", required=True)
    p.add_argument("--conditions", required=True)
    p.add_argument("--seqs", required=True)
    p.add_argument("--gt-split", required=True, choices=["train", "val"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--with-clear", action="store_true")
    args = p.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("Official TrackEval scoring must run on CPU only (CUDA_VISIBLE_DEVICES='')")

    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace

    tracker_root = Path(args.tracker_root)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    seqs = sorted(s.strip() for s in args.seqs.split(",") if s.strip())
    data_root = DANCE_ROOT / args.gt_split
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    scores = evaluate_trackers(tracker_root, sorted(conditions), seqs, out_dir, data_root=data_root)

    clear = {}
    events = {}
    gt_sigs = {}
    if args.with_clear:
        dataset = trackeval_dataset(tracker_root, out_dir, data_root=data_root, conditions=sorted(conditions))
        for cond in sorted(conditions):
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
        gt_split=args.gt_split,
        sequences=seqs,
        conditions=sorted(conditions),
        scores=scores,
        clear_overlap=clear,
        gt_sigs=gt_sigs,
    )
    write(out_dir / "metrics_summary.json", summary)
    if events:
        write(out_dir / "clear_events.json", events)
    print(json.dumps({c: scores[c]["COMBINED_SEQ"] for c in sorted(conditions)}, indent=2))


if __name__ == "__main__":
    main()
