"""S52 strict calibration, blind causal rollouts, truncation checks, and GPU1 profiling."""
from __future__ import annotations

from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import s26_detector as detector
import s26_trackers as native
from s24_track import PolicyTracker
from s27_pair import truncated
from s31_hybrid import HybridTracker
from s52_common import (
    SPEC,
    PartitionCounter,
    attach_partition_audit,
    now,
    read_json,
    readonly_base_partition_stats,
    reset_seeds,
    sha256_file,
    write_json,
)
from s52_fit import load_trained_s52_model


def make_tracker(policy: str, model, cfg: tuple[float, float, float], seed: int):
    reset_seeds(seed)
    if policy == "PLAIN":
        return PolicyTracker(model, tuple(cfg), True)
    if policy == "HYBRID":
        return HybridTracker(model, tuple(cfg), True)
    raise ValueError(f"Unknown policy: {policy}")


def _calibration_tails(scope: str, inv_doc: dict[str, Any]) -> tuple[dict[str, list[int]], int]:
    if scope == "D":
        return {k: list(v) for k, v in SPEC["data"]["dev_training_tails"].items()}, 512
    if scope == "PF":
        return {k: list(v) for k, v in inv_doc["calibration"].items()}, 640
    raise ValueError(f"Unknown scope: {scope}")


def _rollout_scope_meta(scope: str, inv_doc: dict[str, Any], split_doc: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    if scope == "D":
        seqs = sorted(split_doc["motion_dev"]["sequences"])
        return "train", {s: inv_doc["train"][s] for s in seqs}, "dancetrack0012"
    if scope == "PF":
        return "val", {s: inv_doc["val"][s] for s in sorted(inv_doc["val"])}, "dancetrack0004"
    raise ValueError(f"Unknown scope: {scope}")


def trial_objective(tally: dict[str, Any]) -> tuple[float, float, float]:
    proxy = 200.0 * tally["idtp_proxy"] / max(1, tally["gt"] + tally["pred"])
    penalty = 5.0 * max(0, tally["pred"] - tally["gt"]) / max(1, tally["gt"])
    return float(proxy), float(penalty), float(proxy - 0.15 * tally["switches_proxy"] - penalty)


def choose_trial(trials: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        trials,
        key=lambda item: (-item["objective"], item["switches_proxy"], -item["high"], -item["low"], item["appearance"]),
    )


@torch.inference_mode()
def calibrate_model(
    scope: str,
    arm: str,
    seed: int,
    fit_dir: Path,
    dest_root: Path,
    inv_doc: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Pre-encode tails once for (arm, seed) and sweep all 27 candidates for PLAIN & HYBRID."""
    reset_seeds(seed)
    model, ckpt_sha = load_trained_s52_model(arm, fit_dir, device)
    attach_partition_audit(model, None)
    tails, expected_frames = _calibration_tails(scope, inv_doc)
    grid = SPEC["calibration"]["grid"]
    candidates = [
        (float(w), float(h), float(l))
        for w, h, l in product(grid["appearance"], grid["high"], grid["low"])
        if float(l) <= float(h)
    ]
    if len(candidates) != 27:
        raise RuntimeError(f"Unexpected calibration grid size: {len(candidates)}")

    tallies = {policy: {cfg: Counter() for cfg in candidates} for policy in ("PLAIN", "HYBRID")}
    t0 = time.monotonic()
    for seq, (first, final) in sorted(tails.items()):
        meta = inv_doc["train"][seq]
        gt_path = Path(meta["path"]) / "gt/gt.txt"
        if sha256_file(gt_path) != meta["gt_sha256"]:
            raise RuntimeError(f"Calibration GT SHA-256 mismatch: {gt_path}")
        gt = native.gts(gt_path)
        reader = native.FeatureReader("train", seq, kind="pafpn", min_conf=None)
        encoded_cache = []
        for f in range(first, final + 1):
            sl = reader.slice_indices(f, f)
            raw = reader.get_boxes(sl)
            encoded_cache.append((raw, native.encode_pair_frame(model, raw, reader.get_tokens(sl), device)))

        for policy in ("PLAIN", "HYBRID"):
            for cfg, count in tallies[policy].items():
                tracker = make_tracker(policy, model, cfg, seed)
                pairs: Counter[tuple[int, int]] = Counter()
                prev: dict[int, int] = {}
                for step_idx, (raw, encoded) in enumerate(encoded_cache, 1):
                    _, _, obs = tracker.step(step_idx, raw, encoded, False)
                    truth = gt.get(first + step_idx - 1, native.EMPTY_GT)
                    out = np.asarray(obs, dtype=np.float32).reshape(-1, 5)
                    count.update(frames=1, gt=len(truth), pred=len(out))
                    for i, j in native.one_to_one(native.numpy_iou(truth[:, 1:], out[:, 1:]), 0.50):
                        a, b = int(truth[i, 0]), int(out[j, 0])
                        pairs[(a, b)] += 1
                        count["switches_proxy"] += int(a in prev and prev[a] != b)
                        prev[a] = b
                count["idtp_proxy"] += int(native._identity_proxy(pairs))
        del encoded_cache

    elapsed = time.monotonic() - t0
    receipts: dict[str, dict[str, Any]] = {}
    for policy in ("PLAIN", "HYBRID"):
        dest = dest_root / f"{arm}_s{seed}_{policy}_AUTO"
        dest.mkdir(parents=True, exist_ok=False)
        table = []
        for (w, h, l), count in tallies[policy].items():
            if int(count["frames"]) != expected_frames:
                raise RuntimeError(f"Calibration frame count mismatch: {count['frames']} != {expected_frames}")
            proxy, penalty, obj = trial_objective(count)
            table.append(
                {
                    "scope": scope,
                    "arm": arm,
                    "seed": int(seed),
                    "policy": policy,
                    "appearance": float(w),
                    "high": float(h),
                    "low": float(l),
                    "frames": int(count["frames"]),
                    "gt": int(count["gt"]),
                    "pred": int(count["pred"]),
                    "idtp_proxy": int(count["idtp_proxy"]),
                    "switches_proxy": int(count["switches_proxy"]),
                    "matched_IDF1_proxy": float(proxy),
                    "excess_prediction_penalty": float(penalty),
                    "objective": float(obj),
                }
            )
        chosen = choose_trial(table)
        cfg = [chosen["appearance"], chosen["high"], chosen["low"]]
        for row in table:
            row["selected"] = row is chosen
        receipt = {
            "status": "COMPLETED",
            "scope": scope,
            "arm": arm,
            "seed": int(seed),
            "policy": policy,
            "calibration_policy": "STRICT_HIGH_EMIT",
            "checkpoint_sha256": ckpt_sha,
            "selected": cfg,
            "chosen": chosen,
            "candidates": table,
            "metric_unit": "200*IDTP/max(1,GT+pred) - 0.15*switches - 5*max(0,pred-GT)/max(1,GT)",
            "selected_on_axis_boundary": {
                "appearance": chosen["appearance"] in (min(grid["appearance"]), max(grid["appearance"])),
                "high": chosen["high"] in (min(grid["high"]), max(grid["high"])),
                "low": chosen["low"] in (min(grid["low"]), max(grid["low"])),
            },
            "eval_gt_read": False,
            "seconds": float(elapsed),
        }
        write_json(dest / "receipt.json", receipt)
        receipts[policy] = receipt
    return receipts


@torch.inference_mode()
def rollout_sequence(
    arm: str,
    policy: str,
    model,
    cfg: tuple[float, float, float],
    seed: int,
    reader,
    frames: int,
    device: torch.device,
    *,
    collect_ledger: bool,
    counter: PartitionCounter | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    tracker = make_tracker(policy, model, cfg, seed)
    ro_base = attach_partition_audit(model, counter) if arm == "BASE" else None
    if arm != "BASE":
        attach_partition_audit(model, counter)
    if reader.frames != frames:
        raise RuntimeError(f"Frame count mismatch: {reader.frames} != {frames}")

    preds: list[str] = []
    logs: list[dict[str, Any]] = []
    for f in range(1, frames + 1):
        sl = reader.slice_indices(f, f)
        raw = reader.get_boxes(sl)
        enc = native.encode_pair_frame(model, raw, reader.get_tokens(sl), device)
        if ro_base is not None:
            readonly_base_partition_stats(enc[0], ro_base)
        out, events, _ = tracker.step(f, raw, enc, collect_ledger)
        preds.extend(out)
        if collect_ledger:
            emitted_ids = {int(row.split(",")[1]) for row in out}
            observed = [[int(det), int(tid)] for det, tid, _, _ in events if tid in emitted_ids]
            if len(observed) != len(out):
                raise RuntimeError(f"Emitted row/ledger mismatch at frame {f}: {len(observed)} vs {len(out)}")
            logs.append(
                {
                    "t": int(f),
                    "n": int(len(raw)),
                    "emitted": observed,
                    "associations": [[int(i), int(tid), None if sc is None else float(sc), str(tag)] for i, tid, sc, tag in events],
                }
            )
    attach_partition_audit(model, None)
    return preds, logs


@torch.inference_mode()
def infer_group(
    scope: str,
    arm: str,
    seed: int,
    policy: str,
    cal_mode: str,
    cal_receipt_path: Path,
    fit_dir: Path,
    dest: Path,
    inv_doc: dict[str, Any],
    split_doc: dict[str, Any],
    device: torch.device,
    physical: int,
) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=False)
    model, ckpt_sha = load_trained_s52_model(arm, fit_dir, device)
    cal = read_json(cal_receipt_path)
    if cal["status"] != "COMPLETED" or cal["policy"] != policy:
        raise RuntimeError(f"Invalid calibration receipt: {cal_receipt_path}")
    if cal_mode == "AUTO" and cal["checkpoint_sha256"] != ckpt_sha:
        raise RuntimeError(f"AUTO calibration checkpoint mismatch: {cal_receipt_path}")
    params = tuple(float(x) for x in cal["selected"])

    split_name, seq_meta, prefix_seq = _rollout_scope_meta(scope, inv_doc, split_doc)
    write_json(
        dest / "config.json",
        {
            "scope": scope,
            "arm": arm,
            "seed": int(seed),
            "policy": policy,
            "calibration_mode": cal_mode,
            "parameters": list(params),
            "calibration_source": str(cal_receipt_path),
            "checkpoint_sha256": ckpt_sha,
            "STRICT_HIGH_EMIT": True,
            "gt_read": False,
        },
    )

    t0 = time.monotonic()
    seq_receipts: dict[str, Any] = {}
    partition_by_seq: dict[str, Any] = {}
    stored: list[Path] = [dest / "config.json"]
    for seq, info in sorted(seq_meta.items()):
        reader = native.FeatureReader(split_name, seq, kind="pafpn", min_conf=None)
        seq_counter = PartitionCounter() if arm != "K0" else None
        began = time.monotonic()
        rows, logs = rollout_sequence(
            arm,
            policy,
            model,
            params,
            seed,
            reader,
            int(info["frames"]),
            device,
            collect_ledger=True,
            counter=seq_counter,
        )
        prefix = None
        if seq == prefix_seq:
            sub = truncated(reader, 200)
            check, _ = rollout_sequence(
                arm, policy, model, params, seed, sub, 200, device, collect_ledger=False, counter=None
            )
            expected = [row for row in rows if int(row.split(",", 1)[0]) <= 200]
            if check != expected:
                raise RuntimeError(f"200-frame physical truncation mismatch on {scope}/{arm}/s{seed}/{policy}/{cal_mode}/{seq}")
            prefix = {"status": "PASS", "sequence": seq, "frames": 200, "rows": len(check), "gt_read": False}

        pred_path = dest / f"{seq}.txt"
        trace_path = dest / f"{seq}.jsonl.gz"
        pred_path.write_text("".join(rows), encoding="utf-8")
        with gzip.open(trace_path, "wt", encoding="utf-8") as gz:
            for row in logs:
                gz.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

        stored.extend([pred_path, trace_path])
        if seq_counter is not None:
            partition_by_seq[seq] = seq_counter.summary()["real"]
        else:
            partition_by_seq[seq] = PartitionCounter._empty_bucket()
        seq_receipts[seq] = {
            "frames": int(info["frames"]),
            "rows": len(rows),
            "txt_sha256": sha256_file(pred_path),
            "txt_bytes": int(pred_path.stat().st_size),
            "ledger_sha256": sha256_file(trace_path),
            "ledger_bytes": int(trace_path.stat().st_size),
            "prefix": prefix,
            "seconds": float(time.monotonic() - began),
            "gt_read": False,
        }

    write_json(dest / "partition_counts.json", partition_by_seq)
    stored.append(dest / "partition_counts.json")
    receipt = {
        "status": "COMPLETED",
        "scope": scope,
        "arm": arm,
        "seed": int(seed),
        "policy": policy,
        "calibration_mode": cal_mode,
        "calibration": list(params),
        "calibration_sha256": sha256_file(cal_receipt_path),
        "checkpoint_sha256": ckpt_sha,
        "physical_gpu": int(physical),
        "gt_read": False,
        "prefix": seq_receipts[prefix_seq]["prefix"],
        "sequences": seq_receipts,
        "seconds": float(time.monotonic() - t0),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
    write_json(dest / "receipt.json", receipt)
    return receipt


def audit_live_vs_cache(raw: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    """Non-blocking audit comparing live detector boxes against frozen S26 cache."""
    if raw.shape != expected.shape:
        return {
            "shape_match": False,
            "live_count": int(len(raw)),
            "cache_count": int(len(expected)),
            "exceeds_1e4": True,
            "max_abs_diff": None,
            "max_coord_diff_px": None,
            "max_rel_diff": None,
        }
    if len(raw) == 0:
        return {
            "shape_match": True,
            "live_count": 0,
            "cache_count": 0,
            "exceeds_1e4": False,
            "max_abs_diff": 0.0,
            "max_coord_diff_px": 0.0,
            "max_rel_diff": 0.0,
        }
    diff = np.abs(raw.astype(np.float64) - expected.astype(np.float64))
    max_abs = float(np.max(diff))
    max_coord = float(np.max(diff[:, :4]))
    rel = diff / np.maximum(np.abs(expected.astype(np.float64)), 1e-12)
    max_rel = float(np.max(rel))
    exceeds = not bool(np.allclose(raw, expected, atol=1e-4, rtol=1e-4))
    return {
        "shape_match": True,
        "live_count": int(len(raw)),
        "cache_count": int(len(expected)),
        "exceeds_1e4": exceeds,
        "max_abs_diff": max_abs,
        "max_coord_diff_px": max_coord,
        "max_rel_diff": max_rel,
    }


@torch.inference_mode()
def profile_group(
    arm: str,
    seed: int,
    policy: str,
    cal_receipt_path: Path,
    fit_dir: Path,
    dest_path: Path,
    inv_doc: dict[str, Any],
    det_ckpt_path: Path,
    device: torch.device,
    physical: int,
) -> dict[str, Any]:
    import cv2

    cv2.setNumThreads(1)
    reset_seeds(seed)
    model, ckpt_sha = load_trained_s52_model(arm, fit_dir, device)
    attach_partition_audit(model, None)  # Explicitly disable partition stats during timing.
    cal = read_json(cal_receipt_path)
    params = tuple(float(x) for x in cal["selected"])
    tracker = make_tracker(policy, model, params, seed)

    det = detector.StageBDetector(device, checkpoint=det_ckpt_path, extract_roi=True)
    seq = "dancetrack0012"
    info = inv_doc["train"][seq]
    reader = native.FeatureReader("train", seq, kind=None, min_conf=detector.CACHE_CONF)
    files = sorted(Path(info["image_dir"]).glob("*.jpg"))
    if len(files) != int(info["frames"]) or int(info["frames"]) != 1203:
        raise RuntimeError(f"Unexpected frame count for {seq}: {len(files)}")

    torch.cuda.reset_peak_memory_stats(device)
    times = []
    shape_mismatches = 0
    exceed_1e4_frames = 0
    max_abs_diff = 0.0
    max_coord_diff_px = 0.0
    max_rel_diff = 0.0
    sample_exceeds: list[dict[str, Any]] = []
    for f, img_path in enumerate(files, 1):
        pic = cv2.imread(str(img_path))
        if pic is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        raw, roi, (det_time, roi_time) = det(pic, profile=True)
        expected_boxes = reader.get_boxes(reader.slice_indices(f, f))
        audit = audit_live_vs_cache(raw, expected_boxes)
        if not audit["shape_match"]:
            shape_mismatches += 1
        else:
            max_abs_diff = max(max_abs_diff, audit["max_abs_diff"])
            max_coord_diff_px = max(max_coord_diff_px, audit["max_coord_diff_px"])
            max_rel_diff = max(max_rel_diff, audit["max_rel_diff"])
        if audit["exceeds_1e4"]:
            exceed_1e4_frames += 1
            if len(sample_exceeds) < 10:
                sample_exceeds.append({"frame": int(f), **audit})
        tok_t = (
            roi.to(torch.float16).flatten(2).transpose(1, 2)
            if len(raw)
            else torch.empty((0, 49, 256), device=device, dtype=torch.float16)
        )
        torch.cuda.synchronize(device)
        prepared = time.perf_counter()
        boxes_t = torch.as_tensor(raw[:, :4], device=device, dtype=torch.float32)
        if len(raw):
            feat, logits, _ = model.encode(tok_t, boxes_t, torch.zeros(len(raw), device=device, dtype=torch.long))
            enc = (boxes_t, feat, model.quality(logits))
        else:
            enc = (boxes_t, boxes_t.new_empty((0, native.WIDTH)), boxes_t.new_ones(0))
        tracker.step(f, raw, enc, False)
        torch.cuda.synchronize(device)
        end = time.perf_counter()
        if f > 20:
            times.append([det_time, prepared - t0 - det_time, end - prepared, end - t0])

    arr = np.asarray(times, dtype=np.float64)
    if len(arr) != 1183 or not np.isfinite(arr).all() or not (arr >= 0).all():
        raise RuntimeError("Invalid profiling array")
    names = ("detection_ms", "feature_ms", "association_ms", "total_ms")
    out = {
        "arm": arm,
        "seed": int(seed),
        "policy": policy,
        "sequence": seq,
        "physical_gpu": int(physical),
        "checkpoint_sha256": ckpt_sha,
        "calibration": list(params),
        "warmup_frames": 20,
        "measured_frames": int(len(arr)),
        "median": {k: float(v) for k, v in zip(names, np.median(arr, axis=0) * 1000.0)},
        "mean": {k: float(v) for k, v in zip(names, np.mean(arr, axis=0) * 1000.0)},
        "p95": {k: float(v) for k, v in zip(names, np.quantile(arr, 0.95, axis=0) * 1000.0)},
        "fps": float(len(arr) / arr[:, 3].sum()),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "batch": 1,
        "excludes_image_decoding": True,
        "audit_stats_disabled": True,
        "gt_read": False,
        "live_vs_cache_audit": {
            "frames_checked": int(len(files)),
            "shape_mismatches": int(shape_mismatches),
            "frames_exceeding_1e4": int(exceed_1e4_frames),
            "max_abs_diff": float(max_abs_diff),
            "max_coord_diff_px": float(max_coord_diff_px),
            "max_rel_diff": float(max_rel_diff),
            "sample_exceeds": sample_exceeds,
        },
    }
    write_json(dest_path, out)
    return out
