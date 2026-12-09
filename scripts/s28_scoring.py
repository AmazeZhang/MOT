#!/usr/bin/env python3
"""CPU-only official TrackEval val25 scoring and offline CLEAR event extraction for S28."""

import hashlib
import json
import os
from pathlib import Path

from s28_common import ARMS, RUN, S26, now, read, sha, write


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Official TrackEval scoring requires CPU-only environment (CUDA_VISIBLE_DEVICES='')")

    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace

    inv = read(S26 / "input_inventory.json")
    val_meta = inv["sequences"]["val"]
    for seq, meta in val_meta.items():
        if sha(Path(meta["path"]) / "gt/gt.txt") != meta["gt_sha256"]:
            raise RuntimeError(f"val25 GT checksum changed on {seq}")

    tracker_root = RUN / "official_val_trackers"
    tracker_root.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for arm in ARMS:
        receipt = read(RUN / f"{arm}_val_receipt.json")
        if receipt["gt_read"] or set(receipt["sequences"]) != set(val_meta):
            raise RuntimeError(f"val25 coverage or GT boundary mismatch for {arm}")
        folder = RUN / "val_trackers" / arm
        for seq, row in receipt["sequences"].items():
            if sha(folder / f"{seq}.txt") != row["sha256"]:
                raise RuntimeError(f"val25 trajectory checksum changed on {arm}/{seq}")
        link = tracker_root / arm
        if not link.exists():
            link.symlink_to(folder, target_is_directory=True)
        receipts[arm] = receipt

    dest = RUN / "official/stage_c"
    data_root = Path(next(iter(val_meta.values()))["path"]).parent
    scores = evaluate_trackers(tracker_root, sorted(ARMS), sorted(val_meta), dest, data_root=data_root)
    dataset = trackeval_dataset(tracker_root, dest, data_root=data_root, conditions=sorted(ARMS))

    clear = {}
    events = {}
    gt_signatures = {}
    for arm in sorted(ARMS):
        items = {}
        events[arm] = {}
        gt_signatures[arm] = {}
        for seq in sorted(val_meta):
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(arm, seq), "pedestrian")
            gt_signatures[arm][seq] = hashlib.sha256(
                json.dumps(
                    [(ids.tolist(), boxes.tolist()) for ids, boxes in zip(data["gt_ids"], data["gt_dets"])],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            trace = clear_event_trace(data)
            rows = trace["idsw_events"]
            for event in rows:
                frame = event["frame"] - 1
                at = list(data["gt_ids"][frame]).index(event["gt_internal_id"])
                event["gt_box_xywh"] = data["gt_dets"][frame][at].tolist()
            if len(rows) != scores[arm]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError(f"CLEAR event count mismatch vs official IDSW on {arm}/{seq}")
            events[arm][seq] = trace
            items[seq] = dict(
                idsw=len(rows),
                high_overlap=sum(r["heavy_gt_overlap_iou030"] for r in rows),
                after_gap=sum(r["gap_unmatched_frames"] > 0 for r in rows),
            )
        clear[arm] = dict(
            per_sequence=items,
            combined={k: sum(r[k] for r in items.values()) for k in ("idsw", "high_overlap", "after_gap")},
        )

    sigs = list(gt_signatures.values())
    if any(s != sigs[0] for s in sigs):
        raise RuntimeError("Offline CLEAR GT signatures differ across S28 arms")

    write(
        dest / "gt_alignment.json",
        dict(
            status="PASS",
            signatures=gt_signatures,
            meaning="identical per-frame preprocessed GT IDs and boxes; no cross-rollout tracker-ID alignment assumed",
        ),
    )
    write(dest / "clear_events.json", events)
    write(
        dest / "bundle.json",
        dict(
            scored_at=now(),
            scores=scores,
            clear=clear,
            receipts=receipts,
            frames=sum(int(m["frames"]) for m in val_meta.values()),
            sequences=sorted(val_meta),
        ),
    )
    print("S28 official TrackEval val25 completed:", {k: scores[k]["COMBINED_SEQ"]["HOTA"] for k in ARMS}, flush=True)


if __name__ == "__main__":
    main()
