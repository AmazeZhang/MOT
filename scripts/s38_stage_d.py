#!/usr/bin/env python3
"""S38 Stage D: Blind DanceTrack test35 CodaBench 4-ZIP packaging (NEVER auto-uploads!)."""

import json
import math
from pathlib import Path
import zipfile

import torch

from s38_amodal import AmodalRefinerMLP
from s38_common import DANCE_ROOT, RUN, S27, SUB_DIR, command, freeze, guard, next_guard_id, now, read, sha, split_sequences, write
from s38_engine import emit_arm_from_cache, write_mot_txt
from s38_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s38_stage_b import _distribute_run_v2
from s38_stage_c1 import prefix_lines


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
    sb = read(RUN / "stage_b.json")
    sc1 = read(RUN / "stage_c1.json")
    if not (sb.get("passed") and sc1.get("passed")):
        out = dict(at=now(), status="SKIPPED_STAGE_C1_GATE_NOT_MET", passed=False, auto_upload_executed=False)
        write(RUN / "stage_d.json", out)
        print("S38 STAGE D SKIPPED: Stage C1 gate not met.")
        return

    win_name = sb["winner_name"]
    splits = split_sequences()
    test35 = splits["test35"]
    img_test = DANCE_ROOT / "test"
    det_t35 = S27 / "test_features"
    best_st = sc1["gates"]["best_st_idc_arm"]  # V2_A4_TMS_COI_ST_IDC or V2_A5_TMS_COI_SPLIT_LINK
    arms4 = [
        "V2_A0_TMS_COI_SAM2",
        "V2_A2_TMS_COI_M3_ONLINE",
        "V2_A3_TMS_COI_KIN_LINK",
        best_st,
    ]

    freeze("stage_d", choices={"winner_v2": win_name, "arms": arms4, "seed": 73, "tau_det": 0.50})
    d_dir = RUN / "stage_d"
    t35_cache = RUN / "cache/dance_v2/test35"
    _distribute_run_v2(g, "d_v2_t35", img_test, det_t35, test35, d_dir / "s0_out", t35_cache, win_name, 0.50, frame_weight_test)

    for seq in test35:
        if read(d_dir / "s0_out/meta/V2_A0_TMS_COI_SAM2" / f"{seq}.json").get("gt_read") is not False:
            raise RuntimeError(f"gt_read != False on {seq}")

    s73_dir = RUN / "stage_c1/seed73"
    m3_40_ckpt = s73_dir / "m3_train40.pt"
    st_40_ckpt = s73_dir / "st_idc_train40.pt"
    ths = sc1["calibration_by_seed"]["73"]["locked_thresholds"]

    mlp_40 = AmodalRefinerMLP()
    mlp_40.load_state_dict(torch.load(m3_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
    mlp_40.eval()
    st_40 = STIDCNet()
    st_40.load_state_dict(torch.load(st_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
    st_40.eval()

    for seq in test35:
        cnpz = t35_cache / f"{seq}.npz"
        write_mot_txt(emit_arm_from_cache(cnpz, "V2_A0_TMS_COI_SAM2"), d_dir / "tracks/V2_A0_TMS_COI_SAM2" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "V2_A2_TMS_COI_M3_ONLINE", amodal_ckpt=str(m3_40_ckpt)), d_dir / "tracks/V2_A2_TMS_COI_M3_ONLINE" / f"{seq}.txt")
        trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_40)
        r3, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["V2_A3_TMS_COI_KIN_LINK"]))
        write_mot_txt(r3, d_dir / "tracks/V2_A3_TMS_COI_KIN_LINK" / f"{seq}.txt")
        st_trs = trs if best_st == "V2_A4_TMS_COI_ST_IDC" else split_tracklets_on_severe_collision(trs)[0]
        rst, _ = link_tracklets_bounded(st_trs, mode="st_idc", threshold=float(ths[best_st]), st_idc_model=st_40)
        write_mot_txt(rst, d_dir / "tracks" / best_st / f"{seq}.txt")

    zips = {}
    for arm in arms4:
        zpath = SUB_DIR / f"{arm}_test35.zip"
        zips[arm] = verify_test35_zip(d_dir / "tracks" / arm, test35, zpath)

    # Causality truncation verification on dancetrack0003
    c_seq = "dancetrack0003"
    c_dir = d_dir / "causality_0003"
    causality_0003 = {}
    for arm in arms4:
        lim = 200 if arm in ("V2_A0_TMS_COI_SAM2", "V2_A2_TMS_COI_M3_ONLINE") else 260
        w_args = [
            "s38_worker", "--physical-gpu", "1", "--img-root", str(img_test), "--det-root", str(det_t35),
            "--arm", arm, "--seqs", c_seq, "--out-dir", str(c_dir),
            "--v2-config-name", win_name, "--tau-det", "0.50", "--max-frames", str(lim), "--skip-existing",
        ]
        if arm != "V2_A0_TMS_COI_SAM2":
            w_args += ["--amodal-ckpt", str(m3_40_ckpt)]
        if arm in ("V2_A3_TMS_COI_KIN_LINK", best_st):
            w_args += ["--st-thresh", str(ths[arm])]
        if arm == best_st:
            w_args += ["--st-idc-ckpt", str(st_40_ckpt)]
        if not (c_dir / "meta" / arm / f"{c_seq}.json").exists():
            g.launch(next_guard_id(f"d_causal_{arm.lower()}"), (1,), command(*w_args, mode="sam"))

        f200 = prefix_lines(d_dir / "tracks" / arm / f"{c_seq}.txt", 200)
        t200 = prefix_lines(c_dir / "tracks" / arm / f"{c_seq}.txt", 200)
        diffs = sum(1 for a, b in zip(f200, t200) if a != b) + abs(len(f200) - len(t200))
        cmeta = read(c_dir / "meta" / arm / f"{c_seq}.json")
        look = int(cmeta["telemetry"].get("max_lookahead_verified", 0))
        causality_0003[arm] = dict(sequence=c_seq, trunc_frames=lim, full_rows_le_200=len(f200), trunc_rows_le_200=len(t200), exact_diffs=diffs, max_lookahead_verified=look, passed=(diffs == 0 and look <= 60))

    passed = (len(zips) == 4) and all(v["passed"] for v in causality_0003.values())
    out = dict(
        at=now(),
        status="PASS" if passed else "FAILED",
        winner_v2=win_name,
        best_st_idc_arm=best_st,
        locked_seed=73,
        zips=zips,
        causality_0003=causality_0003,
        auto_upload_executed=False,
        passed=passed,
    )
    write(RUN / "stage_d.json", out)
    print("S38 STAGE D TEST35 PACKAGING PASS:", json.dumps({k: {"rows": v["total_rows"], "sha256": v["zip_sha256"][:16]} for k, v in zips.items()}, indent=2))


if __name__ == "__main__":
    main()
