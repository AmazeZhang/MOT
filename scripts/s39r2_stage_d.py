#!/usr/bin/env python3
"""S39-rev2 Stage D: Conditional blind DanceTrack test35 CodaBench 4-ZIP packaging (NEVER auto-uploads)."""

import json
import math
from pathlib import Path
import zipfile

import torch

from s39r2_amodal import AmodalRefinerMLP
from s39r2_common import (
    DANCE_ROOT,
    RUN,
    S27,
    S36_M3_TRAIN40_S73_CKPT,
    SUB_DIR,
    TEST35_SEED,
    command,
    freeze,
    guard,
    next_guard_id,
    now,
    read,
    sha,
    split_sequences,
    write,
)
from s39r2_sam31_engine import emit_arm_from_cache, write_mot_txt
from s39r2_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s39r2_stage_c import _emit_from_npz_slice, _filter_rows_le_frame, _rows_diff


def frame_weight_test(seq: str) -> int:
    return int(read(S27 / "test_features" / seq / "summary.json")["frames"])


def verify_test35_zip(txt_dir: Path, seqs: list[str], zip_path: Path) -> dict:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    row_counts = {}
    expected_frames = {s: frame_weight_test(s) for s in seqs}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for seq in sorted(seqs):
            src = txt_dir / f"{seq}.txt"
            if not src.exists():
                raise FileNotFoundError(f"Missing test35 prediction: {src}")
            max_fr_expected = expected_frames[seq]
            lines = [l for l in src.read_text().splitlines() if l.strip()]
            for line in lines:
                parts = line.split(",")
                assert len(parts) == 10
                fr, tid = int(parts[0]), int(parts[1])
                x, y, w, h, sc = map(float, parts[2:7])
                assert 1 <= fr <= max_fr_expected and tid >= 1 and w > 0.0 and h > 0.0
                assert all(math.isfinite(v) for v in (x, y, w, h, sc))
            row_counts[seq] = len(lines)
            zf.write(src, arcname=f"{seq}.txt")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        if names != sorted(f"{s}.txt" for s in seqs) or len(names) != 35:
            raise RuntimeError(f"ZIP entry mismatch in {zip_path}: count={len(names)}")

    return dict(
        zip_path=str(zip_path),
        zip_bytes=zip_path.stat().st_size,
        zip_sha256=sha(zip_path),
        sequences=len(seqs),
        expected_total_frames=sum(expected_frames.values()),
        total_rows=sum(row_counts.values()),
        gt_read=False,
    )


def main():
    g = guard()
    sc = read(RUN / "stage_c.json")
    if not sc.get("passed"):
        out = dict(at=now(), status="SKIPPED_STAGE_C_GATE_NOT_MET", passed=False, auto_upload_executed=False)
        write(RUN / "stage_d.json", out)
        print("S39-REV2 STAGE D SKIPPED: Stage C gate not met.")
        return

    cal_lock = read(RUN / "st_idc_calibration_lock.json")
    win_th = float(cal_lock["prob_thresh_locked"])
    safe_bs = int(cal_lock["safe_batch_size"])
    s73_ths = cal_lock["by_seed"][str(TEST35_SEED)]
    splits = split_sequences()
    test35 = splits["test35"]
    img_test = DANCE_ROOT / "test"
    det_test = S27 / "test_features"

    best_linked = sc["gates"]["best_linked_arm"]
    arm_spec = [
        ("M31_A0_NATIVE_SAM31", "M31_A0_NATIVE_SAM31"),
        ("M31_A2_M3_ZERO_SHOT_SAM2", "M31_A2_M3_ZERO_SHOT_SAM2"),
        ("M31_A2_M3_INDOMAIN", "M31_A2_M3_INDOMAIN"),
        (best_linked, best_linked),
    ]

    freeze("stage_d", choices={
        "arms": [x[0] for x in arm_spec], "seed": TEST35_SEED,
        "best_linked_arm": best_linked, "prob_thresh": win_th, "safe_batch_size": safe_bs,
    })

    d_dir = RUN / "stage_d"
    t35_rollout_dir = RUN / "rollouts/test35"
    t35_cache = RUN / "cache/test35"

    missing = [s for s in test35 if not (t35_cache / f"{s}.npz").exists()]
    if missing:
        shards = g.distribute(missing, weight_fn=frame_weight_test)
        jobs = []
        for card, sub in shards.items():
            rid = next_guard_id(f"d_t35_sam31_g{card}")
            jobs.append((
                rid, (card,),
                command(
                    "s39r2_worker", "--physical-gpu", str(card),
                    "--img-root", str(img_test), "--det-root", str(det_test),
                    "--arm", "M31_A0_NATIVE_SAM31", "--seqs", ",".join(sub),
                    "--out-dir", str(t35_rollout_dir), "--cache-dir", str(t35_cache),
                    "--prob-thresh", f"{win_th:.2f}", "--batch-size", str(safe_bs),
                    "--skip-existing", mode="sam31",
                ),
                None,
            ))
        g.parallel(jobs)

    total_t35_frames = 0
    vram_t35_max = 0.0
    obj_ptr_found = 0
    obj_ptr_zero = 0
    for seq in test35:
        assert (t35_cache / f"{seq}.npz").exists(), f"Missing test35 cache: {seq}"
        m = read(t35_rollout_dir / "meta/M31_A0_NATIVE_SAM31" / f"{seq}.json")
        assert m.get("gt_read") is False
        total_t35_frames += int(m["frames"])
        vram_t35_max = max(vram_t35_max, float(m["peak_vram_gib"]))
        obj_ptr_found += int(m["telemetry"]["obj_ptr_found_count"])
        obj_ptr_zero += int(m["telemetry"]["obj_ptr_zero_padded_count"])
    assert total_t35_frames == 38551, f"Expected 38551 test35 frames, got {total_t35_frames}"

    s73_m3 = RUN / f"models/m3/m3_train40_s{TEST35_SEED}.pt"
    s73_st = RUN / f"models/st_idc/st_idc_train40_s{TEST35_SEED}.pt"
    ck_m3 = torch.load(s73_m3, map_location="cpu", weights_only=True)
    mlp_73 = AmodalRefinerMLP()
    mlp_73.load_state_dict(ck_m3["state_dict"])
    mlp_73.eval()
    ck_st = torch.load(s73_st, map_location="cpu", weights_only=True)
    st_73 = STIDCNet()
    st_73.load_state_dict(ck_st["state_dict"])
    st_73.eval()

    tr_root = d_dir / "tracks"
    for seq in test35:
        cnpz = t35_cache / f"{seq}.npz"
        write_mot_txt(emit_arm_from_cache(cnpz, "M31_A0_NATIVE_SAM31"), tr_root / "M31_A0_NATIVE_SAM31" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "M31_A2_M3_ZERO_SHOT_SAM2", amodal_ckpt=str(S36_M3_TRAIN40_S73_CKPT)), tr_root / "M31_A2_M3_ZERO_SHOT_SAM2" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "M31_A2_M3_INDOMAIN", amodal_ckpt=str(s73_m3)), tr_root / "M31_A2_M3_INDOMAIN" / f"{seq}.txt")

        trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_73)
        if best_linked == "M31_A3_KIN_LINK_CTRL":
            r_best, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(s73_ths["tau_a3"]))
        elif best_linked == "M31_A4_ST_IDC_LINK":
            r_best, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(s73_ths["tau_a4"]), st_idc_model=st_73)
        else:
            spl, _ = split_tracklets_on_severe_collision(trs)
            r_best, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=float(s73_ths["tau_a5"]), st_idc_model=st_73)
        write_mot_txt(r_best, tr_root / best_linked / f"{seq}.txt")

    packages = {}
    prefix_parity = {}
    dt3_npz = t35_cache / "dancetrack0003.npz"
    for zip_stem, canonical in arm_spec:
        zip_path = SUB_DIR / f"{zip_stem}_test35.zip"
        packages[zip_stem] = verify_test35_zip(tr_root / zip_stem, test35, zip_path)
        trunc_lim = 200 if canonical in ("M31_A0_NATIVE_SAM31", "M31_A2_M3_ZERO_SHOT_SAM2", "M31_A2_M3_INDOMAIN") else 260
        am_ck = str(S36_M3_TRAIN40_S73_CKPT) if canonical == "M31_A2_M3_ZERO_SHOT_SAM2" else str(s73_m3)
        th_val = float(s73_ths["tau_a3"] if canonical == "M31_A3_KIN_LINK_CTRL" else (s73_ths["tau_a4"] if canonical == "M31_A4_ST_IDC_LINK" else s73_ths["tau_a5"]))
        full_r, _ = _emit_from_npz_slice(dt3_npz, canonical, None, amodal_ckpt=am_ck, st_ckpt=str(s73_st), thresh=th_val)
        trunc_r, _ = _emit_from_npz_slice(dt3_npz, canonical, trunc_lim, amodal_ckpt=am_ck, st_ckpt=str(s73_st), thresh=th_val)
        diffs = _rows_diff(_filter_rows_le_frame(full_r, 200), _filter_rows_le_frame(trunc_r, 200))
        assert diffs == 0, f"test35 dt0003 prefix parity failed for {zip_stem}: diffs={diffs}"
        prefix_parity[zip_stem] = {"seq": "dancetrack0003", "trunc_frames": trunc_lim, "prefix_checked": 200, "exact_diffs": diffs, "passed": True}

    out = dict(
        at=now(),
        status="PASS",
        passed=True,
        seed=TEST35_SEED,
        prob_thresh_locked=win_th,
        safe_batch_size=safe_bs,
        best_linked_arm=best_linked,
        sequences=len(test35),
        total_frames=total_t35_frames,
        max_peak_vram_gib_test35=vram_t35_max,
        obj_ptr_found_count=obj_ptr_found,
        obj_ptr_zero_padded_count=obj_ptr_zero,
        gt_read=False,
        auto_upload_executed=False,
        packages=packages,
        dancetrack0003_prefix_parity=prefix_parity,
    )
    write(RUN / "stage_d.json", out)
    write(SUB_DIR / "packaging_manifest.json", out)
    print("S39-REV2 STAGE D PASS:", json.dumps(packages, indent=2))


if __name__ == "__main__":
    main()
