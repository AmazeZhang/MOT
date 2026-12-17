#!/usr/bin/env python3
"""S47 v1.1 Stage A0 (CPU-only): directory isolation check, v1 backfill, full repo/protocol/ordered-image locks, resolved config, and full acceptance tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s47r_common import enforce_cpu_only

enforce_cpu_only()

from s47r_backfill import audit_v1_backfill
from s47r_common import (
    ALPHA_MIX,
    DANCE_TRAIN_ROOT,
    EXECUTION_ORDER,
    FIXTURE_MAIN,
    FIXTURE_RESIDUAL,
    FIXTURE_RESUME,
    PARENT_PROTOCOL,
    PARENT_TASK_DOC,
    PROTOCOL,
    REPORT,
    ROOT,
    RUN,
    S26_DET_CKPT,
    S26_DET_TRAIN,
    S36_CACHE_TRAIN,
    S40_MIX_FIT,
    S44_STAGE_A_LOCK,
    SAM2_REPO,
    SAM2_WEIGHTS,
    SAM_PY,
    SCORE_PY,
    SPLIT_MANIFEST,
    TASK_DOC,
    TRACKEVAL_ROOT,
    V1_REPORT,
    dir_size_bytes,
    git_info,
    load_motion_dev8,
    load_protocol,
    load_resolved_protocol,
    max_rss_mib,
    now,
    read_json,
    seq_info,
    sha256_bytes,
    sha256_file,
    write_csv,
    write_json,
)
from s47r_fixtures import (
    run_all_lifecycle_fixtures,
    run_resume_v1_1_fixtures,
    verify_s42_004_historical_24_hashes,
)


def _check_blob_or_lf_lock(rel: str, exp: str) -> dict[str, Any]:
    p = ROOT / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing locked file: {rel}")
    raw = p.read_bytes()
    disk_sha = sha256_bytes(raw)
    lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
    head_sha = sha256_bytes(subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=ROOT))
    if head_sha != exp or (disk_sha != exp and lf_sha != exp):
        raise RuntimeError(f"Lock mismatch on {rel}: disk={disk_sha} lf={lf_sha} head={head_sha} exp={exp}")
    return {
        "expected": exp,
        "disk_sha256": disk_sha,
        "lf_sha256": lf_sha,
        "head_sha256": head_sha,
        "exact_disk_match": disk_sha == exp,
        "crlf_to_lf_match": lf_sha == exp,
    }


def _env_package_versions(py_bin: Path) -> dict[str, str]:
    out = subprocess.check_output(
        [
            str(py_bin),
            "-c",
            "import json, sys; mods={}; "
            "[mods.__setitem__(m, getattr(__import__(m), '__version__', 'ok')) for m in ('torch','torchvision','numpy','scipy','cv2','yaml') if __import__(m)]; "
            "print(json.dumps({'python': sys.version.split()[0], 'packages': mods}))",
        ],
        env={"CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1", "PATH": "/usr/bin:/bin"},
        text=True,
    )
    return json.loads(out)


def main() -> int:
    t0 = time.perf_counter()
    started_at = now()

    # Strict directory conflict check BEFORE creating RUN or REPORT
    if RUN.exists():
        raise FileExistsError(f"v1.1 run directory already exists (conflict stop): {RUN}")
    if REPORT.exists():
        raise FileExistsError(f"v1.1 report directory already exists (conflict stop): {REPORT}")

    st_a0 = RUN / "stage_a0"
    st_a0.mkdir(parents=True, exist_ok=False)

    parent_spec = load_protocol(PARENT_PROTOCOL)
    delta_spec = load_protocol(PROTOCOL)
    resolved_spec = load_resolved_protocol()

    # 1. Read-only v1 backfill audit (never re-runs v1)
    backfill = audit_v1_backfill()
    write_json(st_a0 / "v1_backfill_audit.json", backfill)

    # 2. Verify all 9 v1.1 protocol locks + all 28 parent protocol locks + 11 v1 scripts
    v1_1_locks = {rel: _check_blob_or_lf_lock(rel, exp) for rel, exp in delta_spec["locks_sha256"].items()}
    parent_locks_28 = {rel: _check_blob_or_lf_lock(rel, exp) for rel, exp in parent_spec["locks"].items()}
    v1_scripts_expected = read_json(V1_REPORT / "evidence/source_hashes.json")
    v1_scripts_check = {}
    for rel, exp in v1_scripts_expected.items():
        p = ROOT / rel
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"v1 source mutated ({rel}): {got} != {exp}")
        v1_scripts_check[rel] = {"expected": exp, "disk_sha256": got, "match": True}

    # 3. Verify binaries / weights / TrackEval / SAM2 repo / Python envs (ZERO GT reads)
    sam_sha = sha256_file(SAM2_WEIGHTS)
    sam_bytes = int(SAM2_WEIGHTS.stat().st_size)
    assert sam_sha == resolved_spec["data"]["sam_sha256"] and sam_bytes == resolved_spec["data"]["sam_bytes"]
    det_sha = sha256_file(S26_DET_CKPT)
    assert det_sha == resolved_spec["data"]["detector_sha256"]
    mix_sha = sha256_file(S40_MIX_FIT)
    assert mix_sha == resolved_spec["data"]["mix_fit_sha256"]
    mix_obj = read_json(S40_MIX_FIT)
    assert float(mix_obj["analytic"]["MIX"]["clamped_alpha"]) == float(ALPHA_MIX)
    te_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TRACKEVAL_ROOT.parent, text=True).strip()
    assert te_commit == resolved_spec["data"]["trackeval_parent"]
    sam2_git = git_info(SAM2_REPO)

    env_versions = {
        "sam2_env": _env_package_versions(SAM_PY),
        "score_env": _env_package_versions(SCORE_PY),
        "sam2_git": sam2_git,
        "trackeval_parent_commit": te_commit,
    }

    # 4. Verify 8 dev sequences against S44 + seqinfo.ini SHA256 + byte-level ordered content SHA256 of all 7,565 JPG images + S26/S36
    dev8 = load_motion_dev8()
    s44_lock = read_json(S44_STAGE_A_LOCK)
    seq40 = s44_lock["sequences_40"]
    total_frames = 0
    per_seq_locks = {}
    ordered_img_rows: list[dict[str, Any]] = []
    img_summary_by_seq: dict[str, Any] = {}

    for seq in dev8:
        rec44 = seq40[seq]
        w, h, seq_len = seq_info(seq)
        assert seq_len == int(resolved_spec["data"]["frame_counts"][seq]) == int(rec44["seq_len"])
        ini_path = DANCE_TRAIN_ROOT / seq / "seqinfo.ini"
        ini_sha = sha256_file(ini_path)

        img_dir = DANCE_TRAIN_ROOT / seq / "img1"
        jpgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
        assert len(jpgs) == seq_len

        seq_img_bytes = 0
        seq_rows_for_digest = []
        for idx_f, jpg_p in enumerate(jpgs, start=1):
            b_cnt = int(jpg_p.stat().st_size)
            f_sha = sha256_file(jpg_p)
            rel_img = f"{seq}/img1/{jpg_p.name}"
            row = {
                "sequence": seq,
                "frame_idx": idx_f,
                "relpath": rel_img,
                "bytes": b_cnt,
                "sha256": f_sha,
            }
            ordered_img_rows.append(row)
            seq_rows_for_digest.append(row)
            seq_img_bytes += b_cnt

        sample_idx = sorted({0, len(jpgs) // 2, len(jpgs) - 1})
        seq_list_sha = sha256_bytes(json.dumps(seq_rows_for_digest, sort_keys=True).encode("utf-8"))
        img_summary_by_seq[seq] = {
            "seq_len": seq_len,
            "img_wh": [w, h],
            "seqinfo_sha256": ini_sha,
            "image_count": len(jpgs),
            "total_image_bytes": seq_img_bytes,
            "ordered_image_contents_sha256": seq_list_sha,
            "sentinel_sha256": {jpgs[k].name: seq_rows_for_digest[k]["sha256"] for k in sample_idx},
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
            "seqinfo_sha256": ini_sha,
            "ordered_image_contents_sha256": seq_list_sha,
            "s26_summary_sha256": s_sum,
            "s26_index_sha256": s_idx,
            "s26_boxes_sha256": s_box,
            "s36_cache_sha256": s36_sha,
        }

    assert total_frames == 7565 and len(ordered_img_rows) == 7565
    ordered_csv_p = st_a0 / "ordered_images_manifest.csv"
    write_csv(ordered_csv_p, ["sequence", "frame_idx", "relpath", "bytes", "sha256"], ordered_img_rows)
    img_summary_doc = {
        "total_sequences": len(dev8),
        "total_images": len(ordered_img_rows),
        "data_disk_manifest_csv": str(ordered_csv_p),
        "data_disk_manifest_sha256": sha256_file(ordered_csv_p),
        "sequences": img_summary_by_seq,
    }
    write_json(st_a0 / "source_images_summary.json", img_summary_doc)

    # 5. Save resolved scientific config + machine-readable diff vs parent
    resolved_diff = {
        "parent_protocol_id": parent_spec["protocol_id"],
        "v1_1_protocol_id": delta_spec["protocol_id"],
        "immutable_sections_verified_unchanged": delta_spec["inherits"]["immutable_sections"],
        "paths_override": delta_spec["paths_override"],
        "budget_override": delta_spec["budget"],
        "execution_addendum": delta_spec["execution_addendum"],
    }
    write_json(st_a0 / "resolved_config.json", resolved_spec)
    write_json(st_a0 / "resolved_diff_vs_parent.json", resolved_diff)

    # 6. Run offline fixtures (v1 + v1.1 + isolated synthetic export/recompute + 24 historical hashes)
    v1_fix_res = run_all_lifecycle_fixtures()
    v11_fix_res = run_resume_v1_1_fixtures()
    hist_res = verify_s42_004_historical_24_hashes()
    s0_raw_hashes_by_seq = {r["seq"]: r["raw_sha256"] for r in hist_res["sequences"]}

    fixture_doc = {
        "v1_lifecycle_fixtures": v1_fix_res,
        "v1_1_resume_fixtures": v11_fix_res,
    }
    write_json(st_a0 / "fixture_checks.json", fixture_doc)
    write_json(st_a0 / "historical_24_hashes.json", hist_res)

    # 7. Coverage plan (88 rollouts, 34x8 predictions)
    plan_rows = [
        {"arm": arm, "sequence": seq, "expected_frames": int(resolved_spec["data"]["frame_counts"][seq]), "expected_views": "RAW;MIX;DET"}
        for arm in EXECUTION_ORDER
        for seq in dev8
    ]
    write_csv(st_a0 / "coverage_plan.csv", ["arm", "sequence", "expected_frames", "expected_views"], plan_rows)

    src_hashes = {f"scripts/{p.name}": sha256_file(p) for p in sorted((ROOT / "scripts").glob("s47r_*.py"))}
    git_rec = git_info(ROOT, st_a0 / "git_dirty.diff")
    resolved_commands = {
        "A0": [str(SCORE_PY), str(ROOT / "scripts/s47r_stage_a0.py")],
        "A1": [str(SCORE_PY), str(ROOT / "scripts/s47r_stage_a1.py")],
        "B": [str(SCORE_PY), str(ROOT / "scripts/s47r_stage_b.py")],
        "C": [str(SCORE_PY), str(ROOT / "scripts/s47r_stage_c.py")],
        "export": [str(SCORE_PY), str(ROOT / "scripts/s47r_export.py")],
        "recompute": [str(SCORE_PY), str(ROOT / "scripts/s47r_recompute_from_table.py")],
    }
    lock_doc = {
        "at": now(),
        "protocol_v1_1_sha256": sha256_file(PROTOCOL),
        "protocol_parent_sha256": sha256_file(PARENT_PROTOCOL),
        "task_v1_1_sha256": sha256_file(TASK_DOC),
        "task_parent_sha256": sha256_file(PARENT_TASK_DOC),
        "fixture_main_sha256": sha256_file(FIXTURE_MAIN),
        "fixture_resume_sha256": sha256_file(FIXTURE_RESUME),
        "fixture_residual_sha256": sha256_file(FIXTURE_RESIDUAL),
        "split_sha256": sha256_file(SPLIT_MANIFEST),
        "mot_git": git_rec,
        "env_versions": env_versions,
        "sam2_weights_sha256": sam_sha,
        "sam2_weights_bytes": sam_bytes,
        "detector_ckpt_sha256": det_sha,
        "mix_fit_sha256": mix_sha,
        "source_hashes_s47r": src_hashes,
        "v1_1_locks_9": v1_1_locks,
        "parent_locks_28": parent_locks_28,
        "v1_scripts_11": v1_scripts_check,
        "per_seq_locks_8": per_seq_locks,
        "resolved_commands": resolved_commands,
        "s0_raw_hashes_by_seq": s0_raw_hashes_by_seq,
    }
    write_json(st_a0 / "stage_a0_lock.json", lock_doc)

    elapsed = time.perf_counter() - t0
    disk_gib = dir_size_bytes(st_a0) / (1024 ** 3)
    assert elapsed <= 8400.0 and disk_gib <= 0.99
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
        "new_disk_gib": round(disk_gib, 6),
        "max_rss_mib": round(max_rss_mib(), 2),
        "v1_1_locks_verified": len(v1_1_locks),
        "parent_locks_verified": len(parent_locks_28),
        "v1_scripts_verified": len(v1_scripts_check),
        "total_dev8_frames": total_frames,
        "ordered_images_hashed": len(ordered_img_rows),
        "fixtures": fixture_doc,
        "historical_24_hashes_verified": hist_res["verified_hashes_count"],
        "planned_rollouts": len(plan_rows),
    }
    write_json(st_a0 / "stage_a0_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("stage", "decision", "v1_1_locks_verified", "parent_locks_verified", "ordered_images_hashed", "historical_24_hashes_verified", "wall_seconds", "new_disk_gib")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
