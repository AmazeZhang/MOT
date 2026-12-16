#!/usr/bin/env python3
"""S47 Stage A0 (CPU-only): verify 28 repo locks, inputs, S26/S36/img1 integrity, fixtures, and 24 historical hashes."""

from __future__ import annotations

from s47_common import enforce_cpu_only

enforce_cpu_only()

import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47_common import (
    ALPHA_MIX,
    COMPARATORS,
    DANCE_TRAIN_ROOT,
    DATA,
    EXECUTION_ORDER,
    FIXTURE_MAIN,
    FIXTURE_RESIDUAL,
    PROTOCOL,
    ROOT,
    RUN,
    S26_DET_CKPT,
    S26_DET_TRAIN,
    S36_CACHE_TRAIN,
    S40_MIX_FIT,
    S44_STAGE_A_LOCK,
    SAM2_WEIGHTS,
    SAM_PY,
    SCORE_PY,
    SPLIT_MANIFEST,
    TASK_DOC,
    TRACKEVAL_ROOT,
    VIEWS,
    dir_size_bytes,
    git_info,
    load_motion_dev8,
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
from s47_fixtures import run_all_lifecycle_fixtures, verify_s42_004_historical_24_hashes


def main() -> int:
    t0 = time.perf_counter()
    started_at = now()
    st_a0 = RUN / "stage_a0"
    st_a0.mkdir(parents=True, exist_ok=True)
    spec = load_protocol()

    # 1. Verify all 28 repo locks (CRLF->LF allowed only if exact HEAD match & logged)
    repo_locks = {}
    for rel, exp in spec["locks"].items():
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked file: {rel}")
        raw = p.read_bytes()
        disk_sha = sha256_bytes(raw)
        lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
        head_sha = sha256_bytes(subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=ROOT))
        if lf_sha != exp or head_sha != exp:
            raise RuntimeError(f"Lock mismatch on {rel}: disk={disk_sha} lf={lf_sha} head={head_sha} exp={exp}")
        repo_locks[rel] = {
            "expected": exp,
            "disk_sha256": disk_sha,
            "lf_sha256": lf_sha,
            "head_sha256": head_sha,
            "exact_disk_match": disk_sha == exp,
            "lf_and_head_match": True,
        }

    # 2. Verify binaries/weights/TrackEval/S40 mix alpha (ZERO GT reads!)
    sam_sha = sha256_file(SAM2_WEIGHTS)
    sam_bytes = int(SAM2_WEIGHTS.stat().st_size)
    assert sam_sha == spec["data"]["sam_sha256"] and sam_bytes == spec["data"]["sam_bytes"]
    det_sha = sha256_file(S26_DET_CKPT)
    assert det_sha == spec["data"]["detector_sha256"]
    mix_sha = sha256_file(S40_MIX_FIT)
    assert mix_sha == spec["data"]["mix_fit_sha256"]
    mix_obj = read_json(S40_MIX_FIT)
    assert float(mix_obj["analytic"]["MIX"]["clamped_alpha"]) == float(ALPHA_MIX)
    te_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TRACKEVAL_ROOT.parent, text=True).strip()
    assert te_commit == spec["data"]["trackeval_parent"]

    # 3. Verify 8 dev sequences against S44 stage_a_lock.sequences_40 + seqinfo + img1 inventory
    dev8 = load_motion_dev8()
    s44_lock = read_json(S44_STAGE_A_LOCK)
    seq40 = s44_lock["sequences_40"]
    total_frames = 0
    per_seq_locks = {}
    img_manifest = {}

    for seq in dev8:
        rec44 = seq40[seq]
        w, h, seq_len = seq_info(seq)
        assert seq_len == int(spec["data"]["frame_counts"][seq]) == int(rec44["seq_len"])

        img_dir = DANCE_TRAIN_ROOT / seq / "img1"
        jpgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
        assert len(jpgs) == seq_len
        img_entries = [{"name": p.name, "bytes": int(p.stat().st_size)} for p in jpgs]
        sample_idx = sorted({0, len(jpgs) // 2, len(jpgs) - 1})
        img_manifest[seq] = {
            "seq_len": seq_len,
            "img_wh": [w, h],
            "count": len(jpgs),
            "listing_sha256": sha256_bytes(json.dumps(img_entries, sort_keys=True).encode("utf-8")),
            "sentinel_sha256": {jpgs[k].name: sha256_file(jpgs[k]) for k in sample_idx},
        }

        s26_dir = S26_DET_TRAIN / seq
        sum_obj = read_json(s26_dir / "summary.json")
        assert sum_obj.get("gt_read") is False
        s_sum = sha256_file(s26_dir / "summary.json")
        s_idx = sha256_file(s26_dir / "index.npz")
        s_box = sha256_file(s26_dir / "boxes.bin")
        assert s_sum == rec44["s26_summary_sha256"]
        assert s_idx == rec44["s26_index_sha256"]
        assert s_box == rec44["s26_boxes_sha256"]

        s36_path = S36_CACHE_TRAIN / f"{seq}.npz"
        s36_sha = sha256_file(s36_path)
        assert s36_sha == rec44["s36_cache_sha256"]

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
    assert total_frames == 7565

    # 4. Run offline fixtures + verify 24 historical MIX/DET/MK3 hashes (+ RAW baseline hashes)
    fixtures_res = run_all_lifecycle_fixtures()
    hist_res = verify_s42_004_historical_24_hashes()
    s0_raw_hashes_by_seq = {r["seq"]: r["raw_sha256"] for r in hist_res["sequences"]}

    # 5. Build planned coverage manifest (88 rollouts, 34x8 evaluation files)
    plan_rows = []
    for arm in EXECUTION_ORDER:
        for seq in dev8:
            plan_rows.append(
                {
                    "arm": arm,
                    "sequence": seq,
                    "expected_frames": int(spec["data"]["frame_counts"][seq]),
                    "expected_views": "RAW;MIX;DET",
                }
            )
    write_csv(st_a0 / "coverage_plan.csv", ["arm", "sequence", "expected_frames", "expected_views"], plan_rows)
    write_json(st_a0 / "source_images_manifest.json", img_manifest)
    write_json(st_a0 / "historical_24_hashes.json", hist_res)

    src_hashes = {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s47_*.py"))}
    git_rec = git_info(ROOT, st_a0 / "git_dirty.diff")

    resolved_commands = {
        "A0": [str(SCORE_PY), str(ROOT / "scripts/s47_stage_a0.py")],
        "A1": [str(SCORE_PY), str(ROOT / "scripts/s47_stage_a1.py")],
        "B": [str(SCORE_PY), str(ROOT / "scripts/s47_stage_b.py")],
        "C": [str(SCORE_PY), str(ROOT / "scripts/s47_stage_c.py")],
        "export": [str(SCORE_PY), str(ROOT / "scripts/s47_export.py")],
        "recompute": [str(SCORE_PY), str(ROOT / "scripts/s47_recompute_from_table.py")],
    }
    lock_doc = {
        "at": now(),
        "protocol_sha256": sha256_file(PROTOCOL),
        "task_sha256": sha256_file(TASK_DOC),
        "fixture_main_sha256": sha256_file(FIXTURE_MAIN),
        "fixture_residual_sha256": sha256_file(FIXTURE_RESIDUAL),
        "split_sha256": sha256_file(SPLIT_MANIFEST),
        "mot_git": git_rec,
        "trackeval_parent_commit": te_commit,
        "sam2_weights_sha256": sam_sha,
        "sam2_weights_bytes": sam_bytes,
        "detector_ckpt_sha256": det_sha,
        "mix_fit_sha256": mix_sha,
        "source_hashes": src_hashes,
        "repo_locks_28": repo_locks,
        "per_seq_locks_8": per_seq_locks,
        "resolved_commands": resolved_commands,
        "resolved_config_snapshot": spec,
        "s0_raw_hashes_by_seq": s0_raw_hashes_by_seq,
    }
    write_json(st_a0 / "stage_a0_lock.json", lock_doc)

    elapsed = time.perf_counter() - t0
    summary = {
        "at": now(),
        "started_at": started_at,
        "stage": "A0",
        "decision": "PASS_TO_A1",
        "passed": True,
        "gpu_probed": False,
        "gpu_hours": 0.0,
        "gt_read": False,
        "wall_seconds": round(elapsed, 4),
        "new_disk_gib": round(dir_size_bytes(st_a0) / (1024 ** 3), 6),
        "max_rss_mib": round(max_rss_mib(), 2),
        "repo_locks_verified": len(repo_locks),
        "total_dev8_frames": total_frames,
        "fixtures": fixtures_res,
        "historical_24_hashes_verified": hist_res["verified_hashes_count"],
        "planned_rollouts": len(plan_rows),
    }
    write_json(st_a0 / "stage_a0_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("stage", "decision", "repo_locks_verified", "total_dev8_frames", "historical_24_hashes_verified", "wall_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
