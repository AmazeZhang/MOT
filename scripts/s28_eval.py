#!/usr/bin/env python3
"""S28 Stage A/C OnlineV2 rollout, 15-point suffix calibration, val25 eval, 200f prefix, and GPU 1 profiling."""

import argparse
from collections import Counter
import hashlib
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.modules.setdefault("av", None)

from s22_model import numpy_iou  # noqa: E402
from s22_train import gts, one_to_one  # noqa: E402
from s26_detector import StageBDetector  # noqa: E402
from s26_trackers import FeatureReader  # noqa: E402
from s28_common import ARMS, RUN, S26, SEED, now, read, sha, write  # noqa: E402
from s28_model import DIM, MOTIPv2Aligned, OnlineV2Aligned  # noqa: E402

DET_CUTOFF = 0.45
ID_GRID = (0.10, 0.20, 0.30, 0.40, 0.50)
NEWBORN_GRID = (0.45, 0.55, 0.65)
STAGE_A_DEFAULT_CFG = (0.20, 0.55)
EMPTY_GT = np.empty((0, 5), dtype=np.float32)


def _device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device expected inside guarded S28 evaluation worker")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda:0")


def _mot_row(frame, identity, box):
    x1, y1, x2, y2 = map(float, box[:4])
    return f"{frame},{identity},{x1:.8f},{y1:.8f},{x2 - x1:.8f},{y2 - y1:.8f},1,-1,-1,-1\n"


def _load_model(arm, ckpt_path, expected_sha, dev):
    observed = sha(ckpt_path)
    if observed != expected_sha:
        raise RuntimeError(f"Checkpoint checksum mismatch for {arm} ({ckpt_path}): {observed} != {expected_sha}")
    model = MOTIPv2Aligned(arm)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(dev).eval()
    return model


def _identity_proxy(pairs):
    from scipy.optimize import linear_sum_assignment

    if not pairs:
        return 0
    left = sorted({a for a, _ in pairs})
    right = sorted({b for _, b in pairs})
    mat = np.zeros((len(left), len(right)), dtype=np.int64)
    li = {a: i for i, a in enumerate(left)}
    ri = {b: j for j, b in enumerate(right)}
    for (a, b), count in pairs.items():
        mat[li[a], ri[b]] = count
    r, c = linear_sum_assignment(-mat)
    return int(mat[r, c].sum())


@torch.inference_mode()
def evaluate_suffix_grid(model, grid, dev):
    """Evaluate (id_thresh, newborn_thresh) grid strictly on the 640 held-out train40[::8] suffix frames."""
    inv = read(S26 / "input_inventory.json")
    train_meta = inv["sequences"]["train"]
    suffixes = inv["train40_calibration_suffixes"]

    # Cache suffix frames cleanly so 15-point sweep is fast while running exact OnlineV2Aligned frame-by-frame.
    seq_caches = {}
    for seq, (first, final) in sorted(suffixes.items()):
        meta = train_meta[seq]
        gt_path = Path(meta["path"]) / "gt/gt.txt"
        if sha(gt_path) != meta["gt_sha256"]:
            raise RuntimeError(f"Calibration GT checksum changed on {seq}")
        labels = gts(gt_path)
        reader = FeatureReader("train", seq, kind="pafpn", min_conf=DET_CUTOFF)
        frames = []
        for f in range(first, final + 1):
            sel = reader.slice_indices(f, f)
            raw = reader.get_boxes(sel)
            roi, query = reader.get_roi_and_query(sel)
            frames.append((f, raw, roi, query, labels.get(f, EMPTY_GT)))
        seq_caches[seq] = dict(size=(int(meta["width"]), int(meta["height"])), frames=frames)

    results = []
    for id_th, nb_th in grid:
        tally = Counter()
        for seq, payload in sorted(seq_caches.items()):
            tracker = OnlineV2Aligned(model, id_th, nb_th, payload["size"])
            pairs = Counter()
            prev = {}
            for idx, (f, raw, roi, query, truth) in enumerate(payload["frames"], 1):
                sel_map = tracker.step(
                    idx,
                    raw,
                    torch.from_numpy(roi).to(dev, dtype=torch.float32),
                    torch.from_numpy(query).to(dev, dtype=torch.float32),
                )
                pred_indices = sorted(sel_map)
                pred_boxes = raw[pred_indices, :4] if pred_indices else np.empty((0, 4), dtype=np.float32)
                pred_ids = [sel_map[i] for i in pred_indices]
                tally.update(frames=1, gt=len(truth), pred=len(pred_indices))
                if len(pred_boxes) and len(truth):
                    for gi, pi in one_to_one(numpy_iou(truth[:, 1:], pred_boxes), 0.50):
                        gt_id = int(truth[gi, 0])
                        pr_id = pred_ids[pi]
                        pairs[(gt_id, pr_id)] += 1
                        tally["switches_proxy"] += int(gt_id in prev and prev[gt_id] != pr_id)
                        prev[gt_id] = pr_id
            tally["idtp_proxy"] += _identity_proxy(pairs)
        proxy = 200.0 * tally["idtp_proxy"] / max(1, tally["gt"] + tally["pred"])
        penalty = 5.0 * max(0, tally["pred"] - tally["gt"]) / max(1, tally["gt"])
        objective = proxy - 0.15 * tally["switches_proxy"] - penalty
        results.append(
            dict(
                id_thresh=float(id_th),
                newborn_thresh=float(nb_th),
                matched_idf1_proxy=float(proxy),
                objective=float(objective),
                excess_prediction_penalty=float(penalty),
                switches_proxy=int(tally["switches_proxy"]),
                gt=int(tally["gt"]),
                pred=int(tally["pred"]),
                idtp_proxy=int(tally["idtp_proxy"]),
                frames=int(tally["frames"]),
            )
        )
    return results, suffixes


@torch.inference_mode()
def rollout_sequence(model, id_th, newborn_th, reader, seq_meta, dev, stop_frame=None):
    frames = int(stop_frame) if stop_frame is not None else int(seq_meta["frames"])
    size = (int(seq_meta["width"]), int(seq_meta["height"]))
    tracker = OnlineV2Aligned(model, id_th, newborn_th, size)
    rows = []
    for f in range(1, frames + 1):
        sel = reader.slice_indices(f, f)
        raw = reader.get_boxes(sel)
        roi, query = reader.get_roi_and_query(sel)
        sel_map = tracker.step(
            f,
            raw,
            torch.from_numpy(roi).to(dev, dtype=torch.float32),
            torch.from_numpy(query).to(dev, dtype=torch.float32),
        )
        rows.extend(_mot_row(f, tid, raw[i]) for i, tid in sorted(sel_map.items()))
    return rows


def check_prefix_200(model, id_th, newborn_th, dev):
    """Verify exact byte-prefix equivalence on dancetrack0004 (frames 1..200 vs full sequence, zero GT)."""
    inv = read(S26 / "input_inventory.json")
    seq = sorted(inv["sequences"]["val"])[0]  # dancetrack0004
    meta = inv["sequences"]["val"][seq]
    reader = FeatureReader("val", seq, kind="pafpn", min_conf=DET_CUTOFF)
    full_rows = rollout_sequence(model, id_th, newborn_th, reader, meta, dev, stop_frame=None)
    pref_rows = rollout_sequence(model, id_th, newborn_th, reader, meta, dev, stop_frame=200)
    full_head = "".join(r for r in full_rows if int(r.split(",", 1)[0]) <= 200)
    pref_body = "".join(pref_rows)
    if full_head != pref_body or not pref_rows:
        raise RuntimeError(f"200-frame physical truncation prefix mismatch on {seq}")
    return dict(
        status="PASS",
        sequence=seq,
        frames_checked=200,
        prefix_rows=len(pref_rows),
        prefix_sha256=hashlib.sha256(pref_body.encode()).hexdigest(),
        gt_read=False,
    )


def run_stage_a_online_check(arm):
    dev = _device()
    summary = read(RUN / "stage_a" / arm / "summary.json")
    model = _load_model(arm, Path(summary["checkpoint"]), summary["checkpoint_sha256"], dev)
    id_th, nb_th = STAGE_A_DEFAULT_CFG
    trials, suffixes = evaluate_suffix_grid(model, [STAGE_A_DEFAULT_CFG], dev)
    trial = trials[0]
    prefix = check_prefix_200(model, id_th, nb_th, dev)
    out = dict(
        arm=arm,
        stage="A",
        checkpoint=summary["checkpoint"],
        checkpoint_sha256=summary["checkpoint_sha256"],
        default_config=list(STAGE_A_DEFAULT_CFG),
        suffixes=suffixes,
        suffix_result=trial,
        matched_idf1_proxy=trial["matched_idf1_proxy"],
        prefix_200f=prefix,
        val25_gt_read=False,
        checked_at=now(),
    )
    write(RUN / "stage_a" / arm / "online_prefix_check.json", out)
    print(
        f"[Stage A OnlineV2] {arm}: suffix matched_idf1_proxy={trial['matched_idf1_proxy']:.3f}, "
        f"prefix={prefix['status']}",
        flush=True,
    )


def run_calibrate(arm):
    dev = _device()
    t0 = time.monotonic()
    summary = read(RUN / "stage_b" / arm / "summary.json")
    model = _load_model(arm, Path(summary["checkpoint"]), summary["checkpoint_sha256"], dev)
    grid = list(product(ID_GRID, NEWBORN_GRID))
    trials, suffixes = evaluate_suffix_grid(model, grid, dev)
    chosen = max(
        trials,
        key=lambda x: (x["objective"], x["matched_idf1_proxy"], -x["switches_proxy"], x["newborn_thresh"], -x["id_thresh"]),
    )
    cal_dir = RUN / "calibration" / arm
    cal_dir.mkdir(parents=True, exist_ok=True)
    out = dict(
        arm=arm,
        seed=SEED,
        scope="train40_suffixes_640",
        detector_cutoff=DET_CUTOFF,
        window_history=29,
        window_context=30,
        suffixes=suffixes,
        selected=[chosen["id_thresh"], chosen["newborn_thresh"]],
        chosen=chosen,
        candidates=trials,
        checkpoint=summary["checkpoint"],
        checkpoint_sha256=summary["checkpoint_sha256"],
        val25_read=False,
        elapsed_seconds=time.monotonic() - t0,
        calibrated_at=now(),
    )
    write(cal_dir / "summary.json", out)
    print(
        f"[Calibrate] {arm}: selected=(id={chosen['id_thresh']}, nb={chosen['newborn_thresh']}) "
        f"proxy={chosen['matched_idf1_proxy']:.3f} obj={chosen['objective']:.3f}",
        flush=True,
    )


def run_val25(arm):
    dev = _device()
    t0 = time.monotonic()
    train_sum = read(RUN / "stage_b" / arm / "summary.json")
    cal = read(RUN / "calibration" / arm / "summary.json")
    if cal["checkpoint_sha256"] != train_sum["checkpoint_sha256"] or cal["val25_read"]:
        raise RuntimeError(f"Invalid calibration lineage for {arm}")
    id_th, nb_th = cal["selected"]
    model = _load_model(arm, Path(train_sum["checkpoint"]), train_sum["checkpoint_sha256"], dev)

    inv = read(S26 / "input_inventory.json")
    val_meta = inv["sequences"]["val"]
    out_dir = RUN / "val_trackers" / arm
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_receipts = {}
    for seq, meta in sorted(val_meta.items()):
        reader = FeatureReader("val", seq, kind="pafpn", min_conf=DET_CUTOFF)
        rows = rollout_sequence(model, id_th, nb_th, reader, meta, dev, stop_frame=None)
        txt_path = out_dir / f"{seq}.txt"
        txt_path.write_text("".join(rows))
        seq_receipts[seq] = dict(frames=int(meta["frames"]), rows=len(rows), sha256=sha(txt_path))

    prefix = check_prefix_200(model, id_th, nb_th, dev)
    # Also confirm val25 200f matches exact file on disk.
    first_seq = prefix["sequence"]
    disk_head = "".join(r for r in (out_dir / f"{first_seq}.txt").read_text().splitlines(True) if int(r.split(",", 1)[0]) <= 200)
    if hashlib.sha256(disk_head.encode()).hexdigest() != prefix["prefix_sha256"]:
        raise RuntimeError(f"Saved trajectory prefix mismatch on {arm} {first_seq}")

    receipt = dict(
        arm=arm,
        seed=SEED,
        detector_cutoff=DET_CUTOFF,
        selected=[id_th, nb_th],
        checkpoint=train_sum["checkpoint"],
        checkpoint_sha256=train_sum["checkpoint_sha256"],
        calibration_sha256=sha(RUN / "calibration" / arm / "summary.json"),
        gt_read=False,
        sequences=seq_receipts,
        prefix_200f=prefix,
        elapsed_seconds=time.monotonic() - t0,
        evaluated_at=now(),
    )
    write(RUN / f"{arm}_val_receipt.json", receipt)
    print(f"[Val25] {arm}: completed {len(seq_receipts)}/25 seqs, prefix={prefix['status']}", flush=True)


@torch.inference_mode()
def run_profile(arm, physical_card=1):
    """End-to-end batch=1 online latency, FPS, and peak VRAM breakdown on physical GPU 1."""
    import cv2

    cv2.setNumThreads(1)
    dev = _device()
    train_sum = read(RUN / "stage_b" / arm / "summary.json")
    cal = read(RUN / "calibration" / arm / "summary.json")
    id_th, nb_th = cal["selected"]
    model = _load_model(arm, Path(train_sum["checkpoint"]), train_sum["checkpoint_sha256"], dev)

    inv = read(S26 / "input_inventory.json")
    seq = sorted(inv["sequences"]["val"])[0]  # dancetrack0004
    meta = inv["sequences"]["val"][seq]
    h, w = int(meta["height"]), int(meta["width"])
    img_dir = Path(meta["image_dir"])

    det_ckpt = S26 / "detector_training/s26_stage_b_v1/final.pth"
    detector = StageBDetector(dev, det_ckpt, extract_roi=True)
    cached_reader = FeatureReader("val", seq, kind="pafpn", min_conf=DET_CUTOFF)
    tracker = OnlineV2Aligned(model, id_th, nb_th, (w, h))

    torch.cuda.reset_peak_memory_stats(dev)
    t_det_all, t_feat_all, t_assoc_all = [], [], []
    lines = []

    for f in range(1, int(meta["frames"]) + 1):
        img = cv2.imread(str(img_dir / f"{f:08d}.jpg"))
        boxes, roi, (td, tr) = detector(img, conf_min=DET_CUTOFF, profile=True)
        expected_boxes = cached_reader.get_boxes(cached_reader.slice_indices(f, f))
        if not np.allclose(boxes, expected_boxes, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"Live detector mismatch vs frozen S26 cache on {arm} frame {f}")

        torch.cuda.synchronize(dev)
        ta_start = time.perf_counter()
        if len(boxes):
            roi_t = roi.float()
            q_t = roi_t.mean(dim=(2, 3))
        else:
            roi_t = torch.empty((0, DIM, 7, 7), device=dev, dtype=torch.float32)
            q_t = torch.empty((0, DIM), device=dev, dtype=torch.float32)
        sel_map = tracker.step(f, boxes, roi_t, q_t)
        lines.extend(_mot_row(f, tid, boxes[i]) for i, tid in sorted(sel_map.items()))
        torch.cuda.synchronize(dev)
        ta = time.perf_counter() - ta_start

        if f > 20:
            t_det_all.append(td)
            t_feat_all.append(tr)
            t_assoc_all.append(ta)

    n = len(t_det_all)
    det_ms = 1000.0 * sum(t_det_all) / n
    feat_ms = 1000.0 * sum(t_feat_all) / n
    assoc_ms = 1000.0 * sum(t_assoc_all) / n
    tot_ms = det_ms + feat_ms + assoc_ms
    fps = 1000.0 / tot_ms
    peak_bytes = int(torch.cuda.max_memory_allocated(dev))

    eff_dir = RUN / "efficiency"
    eff_dir.mkdir(parents=True, exist_ok=True)
    out = dict(
        arm=arm,
        seed=SEED,
        sequence=seq,
        physical_gpu=physical_card,
        total_frames=int(meta["frames"]),
        measured_frames=n,
        warmup_frames=20,
        detector_ms=det_ms,
        feature_ms=feat_ms,
        association_ms=assoc_ms,
        ms_per_frame=tot_ms,
        fps=fps,
        peak_vram_gib=peak_bytes / (1024 ** 3),
        peak_bytes=peak_bytes,
        online_rows=len(lines),
        gt_read=False,
        timing_boundary="batch=1 GPU-synchronized compute on physical GPU 1; JPEG disk read excluded",
        profiled_at=now(),
    )
    write(eff_dir / f"{arm}.json", out)
    print(
        f"[Profile GPU{physical_card}] {arm}: det={det_ms:.2f}ms feat={feat_ms:.2f}ms "
        f"assoc={assoc_ms:.2f}ms total={tot_ms:.2f}ms ({fps:.2f} FPS) VRAM={out['peak_vram_gib']:.3f} GiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("stage_a", "calibrate", "val25", "profile"):
        p = sub.add_parser(name)
        p.add_argument("--arm", required=True, choices=ARMS)
        if name == "profile":
            p.add_argument("--physical", type=int, default=1)
    args = parser.parse_args()
    if args.cmd == "stage_a":
        run_stage_a_online_check(args.arm)
    elif args.cmd == "calibrate":
        run_calibrate(args.arm)
    elif args.cmd == "val25":
        run_val25(args.arm)
    elif args.cmd == "profile":
        run_profile(args.arm, physical_card=args.physical)


if __name__ == "__main__":
    main()
