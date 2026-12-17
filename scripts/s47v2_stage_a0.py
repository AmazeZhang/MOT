"""S47 v2 CPU input locks and isolated regression gates."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from s47r_common import enforce_cpu_only
from s47r_stage_a0 import _check_blob_or_lf_lock, _env_package_versions
from s47v2_runtime import PRIOR, PROTOCOL, REPORT, RUN, check_wall_disk, project_schedule, protocol, summarize_a1

from s47r_common import (
    ALPHA_MIX,
    DANCE_TRAIN_ROOT,
    EXECUTION_ORDER,
    FIXTURE_MAIN,
    FIXTURE_RESIDUAL,
    FIXTURE_RESUME,
    PARENT_PROTOCOL,
    PARENT_TASK_DOC,
    ROOT,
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
    TRACKEVAL_ROOT,
    V1_REPORT,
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
from s47r_fixtures import (
    run_all_lifecycle_fixtures,
    run_resume_v1_1_fixtures,
    verify_s42_004_historical_24_hashes,
)


from s47r_common import INT_METRICS, METRICS_9, VIEWS, render_three_views_from_cache, rows_to_mot_text, sha256_text
from s47r_parity import _extract_ledger_f96_tid38
from s47v2_report import export, replay, verify_b_lock


def budget_fixtures(spec: dict, folder: Path) -> list[dict]:
    fixture = read_json(ROOT / spec["budget_fixture"])
    rows = []
    for case in fixture["cases"]:
        kwargs = {**fixture["defaults"], **case["replace"]}
        try:
            _, forecast = project_schedule(spec, **kwargs)
        except ValueError:
            assert case["expected"] == "ValueError", case["id"]
            rows.append({"id": case["id"], "state": "ValueError"})
            continue
        assert forecast["state"] == case["expected"], case["id"]
        for key in ("gpu_s", "wall_s"):
            if key in case:
                assert abs(forecast[key] - case[key]) < 1e-8, (case["id"], key)
        if "loads" in case:
            assert list(forecast["loads"].values()) == case["loads"]
        if "failed_check" in case:
            assert forecast["checks"][case["failed_check"]] is False
        rows.append({"id": case["id"], **forecast})
    for filename in ("substep_01_s36_297", "substep_02_fp32_24", "substep_03_bf16_24",
                     "substep_04_edge_tests", "substep_05_s0_smoke"):
        write_json(folder / f"{filename}.json", {"passed": True})
    interim = summarize_a1(folder, forecast=rows[0])
    interrupted = summarize_a1(folder, reason="synthetic interrupted S7")
    for doc in (interim, interrupted):
        assert doc["smoke"]["S7"] is None and doc["projection"] in (None, rows[0])
        assert {"S7_smoke", "projection"}.issubset(doc["not_completed"])
    assert interim["decision"] == "NEED_S7" and interrupted["decision"] == "INCONCLUSIVE"
    assert rows[1]["gpu_s"] > 19440 and rows[1]["wall_s"] > 10800 and rows[1]["state"] == "FITS"
    return rows


def export_fixtures(spec: dict, folder: Path) -> list[dict]:
    fixture = read_json(ROOT / spec["resume_fixture"])["export"]
    results = []
    seqs = spec["data"]["frame_counts"]
    conditions = [f"{arm}_{view}" for arm in EXECUTION_ORDER for view in VIEWS] + ["REF_MK3"]
    for case in fixture["cases"]:
        scores = {}
        for cond in conditions:
            flags = {**fixture["defaults"], **fixture["overrides"].get(cond, {}), **case.get("change", {}).get(cond, {})}
            indiv = {m: int(v) // fixture["counts_per_video_divisor"] if m in INT_METRICS else v for m, v in flags.items()}
            scores[cond] = {"COMBINED_SEQ": flags, "per_sequence": {seq: indiv.copy() for seq in seqs}}
        if case.get("omit"):
            c, seq = case["omit"]
            del scores[c]["per_sequence"][seq]
        tag = case["id"]
        report = folder / tag
        export(folder / "mock", report, synthetic_scores=scores)
        rec = replay(report)
        assert rec["decision"] == case["decision"], (tag, rec)
        if "W" in case:
            assert (rec["winner_arm"], rec["gates_passed_count"]) == (case["W"], case["passed"])
        results.append({"id": tag, **rec})
    export(folder / "mock", folder / "stopped", synthetic_stopped=True)
    assert replay(folder / "stopped")["decision"] == "INCONCLUSIVE"
    # Complete mock inventory exercises the production barrier with every file type.
    import gzip
    import numpy as np
    stage_b = folder / "mock_b"
    locked = {"prediction_sha256": {}, "cache_sha256": {}, "ledger_sha256": {}}
    for cond in conditions:
        for seq in seqs:
            name = f"{cond}/{seq}.txt"
            path = stage_b / "predictions" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("1,1,10,10,20,40,0.9,-1,-1,-1\n")
            locked["prediction_sha256"][name] = sha256_file(path)
    for arm in EXECUTION_ORDER:
        for seq in seqs:
            name = f"{arm}/{seq}.npz"
            path = stage_b / "caches" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, frames=[1], tids=[1], det_ids=[0])
            locked["cache_sha256"][name] = sha256_file(path)
            name = f"{arm}/{seq}_ledger.json.gz"
            path = stage_b / "ledgers" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt") as handle:
                handle.write("{}")
            locked["ledger_sha256"][name] = sha256_file(path)
    verify_b_lock(stage_b, locked)
    victim = stage_b / "predictions" / next(iter(locked["prediction_sha256"]))
    victim.write_bytes(victim.read_bytes().replace(b"0.9", b"0.8"))
    try:
        verify_b_lock(stage_b, locked)
    except RuntimeError as exc:
        assert "SHA mismatch" in str(exc)
    else:
        raise AssertionError("Pre-GT verifier accepted tampered byte")
    return results


def prior_artifacts() -> dict:
    previous = read_json(PRIOR / "artifacts.json")
    files = {}
    for row in previous["files"]:
        assert row["location"] == "git"
        file = PRIOR / row["path"]
        if file.stat().st_size != row["bytes"] or sha256_file(file) != row["sha256"]:
            raise RuntimeError(f"v1.1 artifact content mismatch: {row['path']}")
        files[row["path"]] = row["sha256"]
    return files


def verify_prior_s0(historical: dict) -> dict:
    old_run = RUN.parent / PRIOR.name
    smoke_dir = old_run / "stage_a1/smoke"
    full = smoke_dir / "S0_0020_full.npz"
    prefix = smoke_dir / "S0_0020_prefix200.npz"
    ledger = smoke_dir / "S0_0020_full_ledger.json.gz"
    saved = read_json(PRIOR / "evidence/smoke_s0_0020.json")
    previous = read_json(PRIOR / "evidence/historical_24_hashes.json")
    assert previous == historical
    hist = next(row for row in historical["sequences"] if row["seq"] == "dancetrack0020")
    try:
        f_views = render_three_views_from_cache(full, alpha=ALPHA_MIX)
        p_views = render_three_views_from_cache(prefix, alpha=ALPHA_MIX)
        trace = _extract_ledger_f96_tid38(ledger)
    except FileNotFoundError:
        return {"eligible": False, "reason": "historical raw smoke artifacts unavailable"}
    assert len(f_views["RAW"]) == saved["rows_full"] == 18423
    assert len(p_views["RAW"]) == saved["rows_prefix200"] == 6399
    for view in VIEWS:
        assert sha256_text(rows_to_mot_text(f_views[view])) == hist[f"{view.lower()}_sha256"] == saved["hashes"][view]
        assert rows_to_mot_text([r for r in f_views[view] if r[0] <= 200]) == rows_to_mot_text(p_views[view])
        assert saved["prefix_checks"][view]
    assert trace == saved["f96_tid38_trace"] and trace["reprompted"] and not trace["acm_promoted_f96"]
    return {"eligible": True, "file_hashes": {p.name: sha256_file(p) for p in (full, prefix, ledger)},
            "rows_full": 18423, "rows_prefix200": 6399, "trace": trace}


def main() -> int:
    enforce_cpu_only(threads=8)
    t0 = time.monotonic()
    started_at = now()
    spec = protocol()
    st_a0 = RUN / "stage_a0"
    st_a0.mkdir(exist_ok=False)
    resolved_spec = spec
    parent_spec = load_protocol(PARENT_PROTOCOL)
    delta_spec = load_protocol(ROOT / spec["lineage"]["correction"])
    science_sections = spec["lineage"]["immutable_sections"]
    assert all(spec[k] == parent_spec[k] for k in science_sections)
    locks = {f: _check_blob_or_lf_lock(f, h) for f, h in spec["locks"].items()}
    parent = {f: _check_blob_or_lf_lock(f, h) for f, h in parent_spec["locks"].items()}
    amendment = {f: _check_blob_or_lf_lock(f, h) for f, h in delta_spec["locks_sha256"].items()}
    historic_artifacts = prior_artifacts()
    old_runtime = read_json(PRIOR / "evidence/runtime_lock.json")
    previous_sources = read_json(PRIOR / "evidence/source_hashes.json")
    assert previous_sources == old_runtime["source_hashes_s47r"]
    for rel, digest in previous_sources.items():
        assert sha256_file(ROOT / rel) == digest, f"Previous source lock mismatch: {rel}"

    lookup_start = time.monotonic()
    cmd_timing = ["python3", "-B", "scripts/collect_s36_dev8_timing.py"]
    try:
        lookup = subprocess.run(cmd_timing, cwd=ROOT, capture_output=True, text=True, check=True,
                                timeout=spec["resources"]["A0"]["timing_lookup_max_s"])
        timings = json.loads(lookup.stdout)
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        timings = {"valid": 0, "expected": 8, "reason": f"{type(exc).__name__}: {exc}"}
    timings.update(command=cmd_timing, lookup_seconds=time.monotonic() - lookup_start)
    write_json(st_a0 / "s36_existing_timings.json", timings)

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

    assert dev8 == list(spec["data"]["frame_counts"])
    sam_lock = read_json(ROOT / "reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/runtime_lock.json")
    assert not sam2_git["dirty"] and sam2_git["head"] == old_runtime["env_versions"]["sam2_git"]["head"]
    te_changed = subprocess.check_output(["git", "status", "--porcelain", "--", "TrackEval"], cwd=TRACKEVAL_ROOT.parent, text=True)
    assert all(line.startswith("?? ") and "__pycache__/" in line for line in te_changed.splitlines()), te_changed
    hist_res = verify_s42_004_historical_24_hashes()
    write_json(st_a0 / "historical_24_hashes.json", hist_res)
    prior_s0 = verify_prior_s0(hist_res)
    eligibility = {"environment_matches": env_versions == old_runtime["env_versions"],
                   "sequence_inputs_match": per_seq_locks == old_runtime["per_seq_locks_8"],
                   "previous_sources_match": True, "prior_s0": prior_s0, "prior_artifacts": historic_artifacts,
                   "requires_current_gpu_preflight": True}
    write_json(st_a0 / "reuse_eligibility.json", eligibility)
    write_json(st_a0 / "resolved_config.json", spec)
    write_json(st_a0 / "resolved_diff_vs_parent.json", {"identical_science": science_sections,
                "revised_fields": sorted(k for k in set(spec) | set(parent_spec) if spec.get(k) != parent_spec.get(k))})
    fixture_doc = {"original": run_all_lifecycle_fixtures(), "correction": run_resume_v1_1_fixtures()}
    with tempfile.TemporaryDirectory(prefix="s47v2_fixture_", dir=st_a0) as tmp:
        fixture_doc["budget"] = budget_fixtures(spec, Path(tmp) / "budget")
        fixture_doc["report"] = export_fixtures(spec, Path(tmp) / "report")
    write_json(st_a0 / "fixture_checks.json", fixture_doc)
    plan_rows = [{"arm": arm, "sequence": seq, "expected_frames": spec["data"]["frame_counts"][seq], "expected_views": "RAW;MIX;DET"}
                 for arm in EXECUTION_ORDER for seq in dev8]
    write_csv(st_a0 / "coverage_plan.csv", list(plan_rows[0]), plan_rows)

    source_files = {**previous_sources, **{rel: sha256_file(ROOT / rel) for rel in locks if rel.endswith(".py")},
                    **{str(p.relative_to(ROOT)): sha256_file(p) for p in (ROOT / "scripts").glob("s47v2_*.py")}}
    commands = {"orchestrator": [str(SCORE_PY), "-B", "scripts/s47v2_run.py"],
                "A0": [str(SCORE_PY), "-B", "scripts/s47v2_stage_a0.py"],
                "A1": [str(SAM_PY), "-B", "scripts/s47v2_worker.py", "A1", "1", "<preflight UUID>"],
                "B": [str(SAM_PY), "-B", "scripts/s47v2_worker.py", "B", "<physical>", "<preflight UUID>", "<queue JSON>"],
                "C": [str(SCORE_PY), "-B", "scripts/s47v2_stage_c.py"],
                "replay": [str(SCORE_PY), "-B", "scripts/s47v2_report.py"]}
    write_json(st_a0 / "stage_a0_lock.json", {
        "protocol_sha256": sha256_file(PROTOCOL), "mot_git": git_info(ROOT, st_a0 / "git_dirty.diff"),
        "env_versions": env_versions, "sam2_weights_sha256": sam_sha, "detector_ckpt_sha256": det_sha,
        "mix_fit_sha256": mix_sha, "per_seq_locks_8": per_seq_locks, "resolved_commands": commands,
        "repo_locks": locks, "parent_locks": parent, "amendment_locks": amendment,
        "execution_source_hashes": source_files, "previous_artifact_hashes": historic_artifacts,
        "trackeval_untracked_non_source": te_changed.splitlines(),
        "pre_registration": {"frozen_at": spec["design_frozen_at"], "known": spec["lineage"]["known"]},
    })
    summary = {"stage": "A0", "decision": "PASS_TO_A1", "started_at": started_at, "at": now(),
               "passed": True, "gt_read": False, "gpu_probed": False, "wall_seconds": time.monotonic() - t0,
               "gpu_seconds": 0, "new_disk_gib": check_wall_disk("A0", c_reserved=True), "max_rss_mib": max_rss_mib(),
               "repo_locks": len(locks), "parent_locks": len(parent), "amendment_locks": len(amendment),
               "images_hashed": len(ordered_img_rows), "historical_hashes": hist_res["verified_hashes_count"],
               "timings_valid": timings.get("valid"), "planned_rollouts": len(plan_rows)}
    write_json(st_a0 / "stage_a0_summary.json", summary)
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
