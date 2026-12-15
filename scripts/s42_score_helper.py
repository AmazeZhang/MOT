#!/usr/bin/env python3
"""TrackEval-isolated helper running in s01-motip Python for official scoring & pedestrian GT export."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

from s42_common import DANCE_ROOT, TRACKEVAL_ROOT, enforce_cpu_only, now, read_json, write_json

sys.path.insert(0, str(TRACKEVAL_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def export_pedestrian_gt(seqs: list[str], out_npz: Path, eval_tmp_dir: Path) -> None:
    """Extract TrackEval MotChallenge2DBox official pedestrian GT into a split-scoped compressed npz."""
    from export_s16_c import trackeval_dataset

    if eval_tmp_dir.exists():
        shutil.rmtree(eval_tmp_dir)
    eval_tmp_dir.mkdir(parents=True, exist_ok=True)
    # Create dummy condition folder so trackeval_dataset initializes clean GT reader without reading any tracker predictions
    dummy_root = eval_tmp_dir / "_dummy_tr"
    (dummy_root / "_DUMMY").mkdir(parents=True, exist_ok=True)
    seqmap = eval_tmp_dir / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")
    for seq in seqs:
        (dummy_root / "_DUMMY" / f"{seq}.txt").write_text("")

    dataset = trackeval_dataset(dummy_root, eval_tmp_dir, data_root=DANCE_ROOT / "train", conditions=["_DUMMY"])
    ped_cls_id = int(dataset.class_name_to_class_id["pedestrian"])
    payload = {}
    summary = {}
    for seq in seqs:
        raw = dataset.get_raw_seq_data("_DUMMY", seq)
        fr_list, id_list, box_list = [], [], []
        filtered_out = 0
        for t in range(int(raw["num_timesteps"])):
            gids = raw["gt_ids"][t]
            gcls = raw["gt_classes"][t]
            gboxes = raw["gt_dets"][t]
            gzero = raw["gt_extras"][t]["zero_marked"]
            keep = (np.not_equal(gzero, 0)) & (np.equal(gcls, ped_cls_id))
            filtered_out += int(len(gids) - int(np.sum(keep)))
            if np.any(keep):
                k_ids = gids[keep].astype(np.int32)
                k_bxs = gboxes[keep].astype(np.float64)
                ord_g = np.argsort(k_ids, kind="mergesort")
                for gi, gb in zip(k_ids[ord_g], k_bxs[ord_g]):
                    fr_list.append(t + 1)
                    id_list.append(int(gi))
                    # Convert [x, y, w, h] -> [x1, y1, x2, y2] matching TrackEval _calculate_box_ious
                    box_list.append([float(gb[0]), float(gb[1]), float(gb[0] + gb[2]), float(gb[1] + gb[3])])
        payload[f"{seq}__frames"] = np.asarray(fr_list, dtype=np.int32)
        payload[f"{seq}__ids"] = np.asarray(id_list, dtype=np.int32)
        payload[f"{seq}__boxes"] = (
            np.asarray(box_list, dtype=np.float64) if box_list else np.zeros((0, 4), dtype=np.float64)
        )
        summary[seq] = {"gt_rows": len(fr_list), "filtered_non_ped_or_zero": filtered_out, "timesteps": int(raw["num_timesteps"])}

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)
    write_json(out_npz.with_suffix(".json"), {"at": now(), "seqs": seqs, "summary": summary})
    shutil.rmtree(eval_tmp_dir, ignore_errors=True)


def score_conditions(tracker_root: Path, conditions: list[str], seqs: list[str], eval_dir: Path, out_json: Path) -> None:
    """Evaluate predictions using exact pinned S40/MOTIP TrackEval pipeline."""
    from run_s15_motip import evaluate_trackers

    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    scores = evaluate_trackers(tracker_root, conditions, seqs, eval_dir, data_root=DANCE_ROOT / "train")
    write_json(out_json, {"at": now(), "conditions": conditions, "seqs": seqs, "scores": scores})


def main():
    enforce_cpu_only()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gt = sub.add_parser("export-gt")
    p_gt.add_argument("--seqs", required=True)
    p_gt.add_argument("--out-npz", required=True)
    p_gt.add_argument("--tmp-dir", required=True)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--tracker-root", required=True)
    p_sc.add_argument("--conditions", required=True)
    p_sc.add_argument("--seqs", required=True)
    p_sc.add_argument("--eval-dir", required=True)
    p_sc.add_argument("--out-json", required=True)

    args = ap.parse_args()
    if args.cmd == "export-gt":
        export_pedestrian_gt(
            seqs=[s for s in args.seqs.split(",") if s],
            out_npz=Path(args.out_npz),
            eval_tmp_dir=Path(args.tmp_dir),
        )
    elif args.cmd == "score":
        score_conditions(
            tracker_root=Path(args.tracker_root),
            conditions=[c for c in args.conditions.split(",") if c],
            seqs=[s for s in args.seqs.split(",") if s],
            eval_dir=Path(args.eval_dir),
            out_json=Path(args.out_json),
        )


if __name__ == "__main__":
    main()
