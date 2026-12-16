#!/usr/bin/env python3
"""S46 Stage A (CPU-only): verify provenance locks, image inventory, offline fixtures, and freeze blind events."""

from __future__ import annotations

import os

from s46_common import enforce_cpu_only

enforce_cpu_only()

import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s36_engine import SeqDetections
from s46_common import (
    DANCE_TRAIN_ROOT,
    DATA,
    PROTOCOL,
    RATIONALE_DOC,
    REPORT,
    ROOT,
    RUN,
    S26_DET_CKPT,
    S26_DET_TRAIN,
    S36_CACHE_TRAIN,
    S36_RUNTIME_LOCK,
    S43_TRAIN_GT_NPZ,
    S44_STAGE_A_LOCK,
    SPLIT_MANIFEST,
    TASK_DOC,
    dir_size_bytes,
    git_info,
    load_motion_train32,
    load_protocol,
    max_rss_mib,
    now,
    read_json,
    seq_info,
    sha256_bytes,
    sha256_file,
    write_csv,
    write_json,
)
from s46_events import extract_sequence_blind_events, run_stage_a_fixtures


def _verify_locks_and_inputs() -> dict:
    spec = load_protocol()
    repo_locks = {}
    for rel, exp in spec["locks"].items():
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked file: {rel}")
        disk_sha = sha256_file(p)
        lf_sha = sha256_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        if disk_sha != exp and lf_sha != exp:
            raise RuntimeError(f"Lock hash mismatch on {rel}: disk={disk_sha} lf={lf_sha} exp={exp}")
        repo_locks[rel] = {
            "expected": exp,
            "disk_sha256": disk_sha,
            "lf_sha256": lf_sha,
            "matched": True,
        }

    # Check SAM weights, detector checkpoint, GT raw bytes ONLY (zero GT parsing in Stage A)
    weights_sha = sha256_file(DATA / spec["paths"]["under_data"]["weights"])
    assert weights_sha == spec["data"]["weights_sha256"], f"SAM weights mismatch: {weights_sha}"
    gt_sha = sha256_file(S43_TRAIN_GT_NPZ)
    assert gt_sha == spec["data"]["gt_sha256"], f"train32_gt.npz mismatch: {gt_sha}"
    det_ckpt_sha = sha256_file(S26_DET_CKPT) if S26_DET_CKPT.exists() else None
    if det_ckpt_sha is not None:
        assert det_ckpt_sha == spec["data"]["detector_sha256"], f"S26 detector ckpt mismatch: {det_ckpt_sha}"

    s36_rt = read_json(S36_RUNTIME_LOCK)
    assert s36_rt["sam2_checkpoint"]["config"] == spec["data"]["sam_config"]
    assert s36_rt["sam2_checkpoint"]["sha256"] == weights_sha

    s44_lock = read_json(S44_STAGE_A_LOCK)
    seq40 = s44_lock["sequences_40"]
    seqs32 = load_motion_train32()
    total_frames = 0
    per_seq_locks = {}
    img_manifest = {}

    for seq in seqs32:
        assert seq in seq40, f"{seq} missing in S44 sequences_40 lock"
        rec44 = seq40[seq]
        w, h, seq_len = seq_info(seq)
        assert seq_len == int(rec44["seq_len"]), f"seqLength drift on {seq}: {seq_len} vs {rec44['seq_len']}"

        img_dir = DANCE_TRAIN_ROOT / seq / "img1"
        jpgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
        assert len(jpgs) == seq_len, f"Image count mismatch on {seq}: {len(jpgs)} vs {seq_len}"
        # Lock sorted image names & byte sizes deterministically (+ first/mid/last sha256 + full sorted listing sha256)
        img_entries = [{"name": p.name, "bytes": int(p.stat().st_size)} for p in jpgs]
        sample_idx = sorted({0, len(jpgs) // 2, len(jpgs) - 1})
        img_manifest[seq] = {
            "seq_len": seq_len,
            "img_wh": [w, h],
            "count": len(jpgs),
            "first_name": jpgs[0].name,
            "last_name": jpgs[-1].name,
            "listing_sha256": sha256_bytes(json.dumps(img_entries, sort_keys=True).encode("utf-8")),
            "sentinel_sha256": {jpgs[k].name: sha256_file(jpgs[k]) for k in sample_idx},
        }

        s26_dir = S26_DET_TRAIN / seq
        s_sum = sha256_file(s26_dir / "summary.json")
        s_idx = sha256_file(s26_dir / "index.npz")
        s_box = sha256_file(s26_dir / "boxes.bin")
        sum_obj = read_json(s26_dir / "summary.json")
        assert sum_obj.get("gt_read") is False
        assert int(sum_obj["frames"]) == seq_len
        assert s_sum == rec44["s26_summary_sha256"]
        assert s_idx == rec44["s26_index_sha256"]
        assert s_box == rec44["s26_boxes_sha256"]

        s36_path = S36_CACHE_TRAIN / f"{seq}.npz"
        s36_sha = sha256_file(s36_path)
        assert s36_sha == rec44["s36_cache_sha256"]
        with np.load(s36_path) as z:
            z_wh = (int(z["img_wh"][0]), int(z["img_wh"][1]))
            assert z_wh == (w, h), f"img_wh mismatch on {seq}: S36={z_wh} ini={(w,h)}"

        total_frames += seq_len
        per_seq_locks[seq] = {
            "seq_len": seq_len,
            "img_wh": [w, h],
            "s26_summary_sha256": s_sum,
            "s26_index_sha256": s_idx,
            "s26_boxes_sha256": s_box,
            "s36_cache_sha256": s36_sha,
            "img_listing_sha256": img_manifest[seq]["listing_sha256"],
        }

    assert total_frames == 34231, f"Expected 34231 total frames, got {total_frames}"
    return {
        "repo_locks": repo_locks,
        "weights_sha256": weights_sha,
        "detector_ckpt_sha256": det_ckpt_sha,
        "gt_sha256": gt_sha,
        "total_frames": total_frames,
        "per_seq_locks": per_seq_locks,
        "img_manifest": img_manifest,
    }


def main() -> int:
    t0 = time.perf_counter()
    started_at = now()
    st_a = RUN / "stage_a"
    st_a.mkdir(parents=True, exist_ok=True)

    lock_res = _verify_locks_and_inputs()
    fixtures_res = run_stage_a_fixtures()

    seqs32 = load_motion_train32()
    all_events = []
    all_queries = []
    per_seq_rows = []
    events_by_fold = {0: 0, 1: 0, 2: 0, 3: 0}
    queries_by_fold = {0: 0, 1: 0, 2: 0, 3: 0}
    diff_cand_events = 0

    for seq_idx, seq in enumerate(seqs32):
        w, h, seq_len = seq_info(seq)
        det_reader = SeqDetections(S26_DET_TRAIN / seq)
        with np.load(S36_CACHE_TRAIN / f"{seq}.npz") as npz:
            s36_cache = {
                "frames": npz["frames"].copy(),
                "tids": npz["tids"].copy(),
                "modal_boxes": npz["modal_boxes"].copy(),
                "obj_ptrs": npz["obj_ptrs"].copy(),
            }
        evs, qs, stats = extract_sequence_blind_events(
            seq=seq,
            seq_idx=seq_idx,
            seq_len=seq_len,
            img_wh=(w, h),
            det_reader=det_reader,
            s36_cache=s36_cache,
        )
        all_events.extend(evs)
        all_queries.extend(qs)
        fold = int(seq_idx % 4)
        events_by_fold[fold] += stats["accepted_events"]
        queries_by_fold[fold] += stats["accepted_queries"]
        seq_diff = sum(1 for e in evs if e["diff_candidates"])
        diff_cand_events += seq_diff
        per_seq_rows.append(
            {
                "seq": seq,
                "seq_idx": seq_idx,
                "fold": fold,
                "seq_len": seq_len,
                "img_w": w,
                "img_h": h,
                **stats,
                "diff_candidate_events": seq_diff,
            }
        )

    # Assert strict uniqueness of (seq, t) events and query keys (seq, t, d_index)
    ev_keys = [(e["seq"], e["t"]) for e in all_events]
    q_keys = [(q["seq"], q["t"], q["d_index"]) for q in all_queries]
    assert len(ev_keys) == len(set(ev_keys)), "Duplicate (seq, t) event detected"
    assert len(q_keys) == len(set(q_keys)), "Duplicate (seq, t, d_index) query detected"
    covered_videos = sum(1 for r in per_seq_rows if r["accepted_events"] > 0)
    min_fold_events = min(events_by_fold.values())

    write_csv(
        st_a / "per_sequence_event_summary.csv",
        [
            "seq", "seq_idx", "fold", "seq_len", "img_w", "img_h",
            "candidate_t_count", "filtered_lt2_at_s", "filtered_lt2_at_r", "filtered_lt2_at_t",
            "filtered_iou_lt_010", "accepted_events", "accepted_queries", "diff_candidate_events",
        ],
        per_seq_rows,
    )
    write_json(st_a / "source_images_manifest.json", lock_res["img_manifest"])
    write_json(st_a / "blind_events_index.json", all_events)

    blind_pkl = st_a / "train32_blind_events.pkl"
    tmp_pkl = blind_pkl.with_suffix(".pkl.tmp")
    with tmp_pkl.open("wb") as f:
        pickle.dump(
            {
                "events": all_events,
                "queries": all_queries,
                "per_seq": per_seq_rows,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp_pkl.replace(blind_pkl)

    source_hashes = {
        f"scripts/{p.name}": sha256_file(p)
        for p in sorted((ROOT / "scripts").glob("s46_*.py"))
    }
    git_rec = git_info(ROOT, st_a / "git_dirty.diff")

    lock_doc = {
        "at": now(),
        "protocol_sha256": sha256_file(PROTOCOL),
        "task_sha256": sha256_file(TASK_DOC),
        "rationale_sha256": sha256_file(RATIONALE_DOC),
        "split_sha256": sha256_file(SPLIT_MANIFEST),
        "mot_git": git_rec,
        "source_hashes": source_hashes,
        "repo_locks": lock_res["repo_locks"],
        "weights_sha256": lock_res["weights_sha256"],
        "detector_ckpt_sha256": lock_res["detector_ckpt_sha256"],
        "gt_sha256": lock_res["gt_sha256"],
        "total_frames": lock_res["total_frames"],
        "per_seq_locks": lock_res["per_seq_locks"],
        "source_images_manifest_sha256": sha256_file(st_a / "source_images_manifest.json"),
        "blind_events_index_sha256": sha256_file(st_a / "blind_events_index.json"),
        "blind_bundle_sha256": sha256_file(blind_pkl),
    }
    write_json(st_a / "stage_a_lock.json", lock_doc)

    gate_a_checks = {
        "videos_32_complete": len(per_seq_rows) == 32,
        "total_frames_34231": lock_res["total_frames"] == 34231,
        "offline_fixtures_passed": bool(fixtures_res["passed"]),
        "distinct_events_ge_512": len(all_events) >= 512,
        "covered_videos_ge_20": covered_videos >= 20,
        "min_fold_events_ge_64": min_fold_events >= 64,
    }
    passed = all(gate_a_checks.values())
    elapsed = time.perf_counter() - t0
    new_disk_gib = dir_size_bytes(st_a) / (1024 ** 3)

    summary = {
        "at": now(),
        "started_at": started_at,
        "stage": "A",
        "decision": "PASS_TO_B" if passed else "STOP_STAGE_A",
        "passed": passed,
        "gpu_probed": False,
        "gpu_hours": 0.0,
        "gt_read": False,
        "wall_seconds": round(elapsed, 4),
        "new_disk_gib": round(new_disk_gib, 6),
        "max_rss_mib": round(max_rss_mib(), 2),
        "total_frames": lock_res["total_frames"],
        "total_candidate_t": sum(r["candidate_t_count"] for r in per_seq_rows),
        "filtered_lt2_at_s": sum(r["filtered_lt2_at_s"] for r in per_seq_rows),
        "filtered_lt2_at_r": sum(r["filtered_lt2_at_r"] for r in per_seq_rows),
        "filtered_lt2_at_t": sum(r["filtered_lt2_at_t"] for r in per_seq_rows),
        "filtered_iou_lt_010": sum(r["filtered_iou_lt_010"] for r in per_seq_rows),
        "distinct_events": len(all_events),
        "total_queries": len(all_queries),
        "diff_candidate_events": diff_cand_events,
        "covered_videos": covered_videos,
        "events_by_fold": {str(k): int(v) for k, v in events_by_fold.items()},
        "queries_by_fold": {str(k): int(v) for k, v in queries_by_fold.items()},
        "min_fold_events": min_fold_events,
        "fixtures": fixtures_res,
        "gate_a_checks": gate_a_checks,
        "blind_bundle_sha256": sha256_file(blind_pkl),
    }
    write_json(st_a / "stage_a_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("stage", "decision", "distinct_events", "total_queries", "covered_videos", "events_by_fold", "gate_a_checks", "wall_seconds")}, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
