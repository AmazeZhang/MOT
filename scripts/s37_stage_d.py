#!/usr/bin/env python3
"""S37 Stage D (Pillar 2): Blind DanceTrack test35 CodaBench 4-ZIP packaging (NEVER auto-uploads)."""

import json
import math
from pathlib import Path
import zipfile

import torch

from s37_amodal import AmodalRefinerMLP
from s37_common import DANCE_ROOT, RUN, S27, SUB_DIR, command, freeze, guard, next_guard_id, now, read, sha, split_sequences, write
from s37_engine import emit_arm_from_cache, write_mot_txt
from s37_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s37_stage_a1 import run_parallel_dfine_infer
from s37_stage_c1 import run_parallel_s0


def frame_weight_test(seq: str) -> int:
    return int(read(S27 / "test_features" / seq / "summary.json")["frames"])


def prefix_lines(txt_path: Path, max_fr: int) -> list[str]:
    return [l for l in txt_path.read_text().splitlines() if l.strip() and int(l.split(",")[0]) <= max_fr]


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
    a1 = read(RUN / "stage_a1.json")
    sc1 = read(RUN / "stage_c1.json")
    if not (a1.get("passed") and sc1.get("passed")):
        out = dict(at=now(), status="SKIPPED_STAGE_C1_GATE_NOT_MET", passed=False, auto_upload_executed=False)
        write(RUN / "stage_d.json", out)
        print("S37 STAGE D SKIPPED: Stage C1 gate not met.")
        return

    splits = split_sequences()
    test35 = splits["test35"]
    img_test = DANCE_ROOT / "test"
    best_st = sc1["gates"]["best_st_idc_arm"]  # A4_ST_IDC_LINK or A5_ST_IDC_SPLIT_LINK
    best_st_zip_name = "A4_DFINE_ST_IDC_LINK" if best_st == "A4_ST_IDC_LINK" else "A5_DFINE_ST_IDC_SPLIT_LINK"

    arm_spec = [
        ("A0_DFINE_PERSISTENT_SAM2", "A0_S0_PERSISTENT_SAM2"),
        ("A2_DFINE_M3_ONLINE", "A2_S0_M3_ONLINE"),
        ("A3_DFINE_KIN_LINK_CTRL", "A3_KIN_LINK_CTRL"),
        (best_st_zip_name, best_st),
    ]

    freeze("stage_d", choices={"arms": [x[0] for x in arm_spec], "seed": 73, "tau_det": sc1["best_tau_det"]})
    d_dir = RUN / "stage_d"
    win_model = Path(a1["winner_model_final"])
    win_res = int(a1["winner"]["res"])
    det_t35 = RUN / "dfine_det/dance_test35_winner"
    t35_cache = RUN / "cache/dfine_dance/test35"

    # 1. Run winning D-FINE-X inference on test35 (gt_read=False)
    run_parallel_dfine_infer(g, "d_dfine_t35", win_model, img_test, test35, det_t35, win_res, frame_weight_test)

    # 2. Run persistent SAM 2.1 Large ONCE on blind test35
    tau_det = float(sc1["best_tau_det"])
    run_parallel_s0(g, "d_s0_t35", img_test, det_t35, test35, d_dir / "s0_out", t35_cache, tau_det, frame_weight_test)

    # Verify gt_read=False
    for seq in test35:
        if read(d_dir / "s0_out/meta/A0_S0_PERSISTENT_SAM2" / f"{seq}.json").get("gt_read") is not False:
            raise RuntimeError(f"gt_read != False on {seq}")

    # 3. Materialize 4 arms using locked seed=73 checkpoints & thresholds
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
        write_mot_txt(emit_arm_from_cache(cnpz, "A0_S0_PERSISTENT_SAM2"), d_dir / "tracks/A0_DFINE_PERSISTENT_SAM2" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "A2_S0_M3_ONLINE", amodal_ckpt=str(m3_40_ckpt)), d_dir / "tracks/A2_DFINE_M3_ONLINE" / f"{seq}.txt")

        trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_40)
        r3, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["A3_KIN_LINK_CTRL"]))
        write_mot_txt(r3, d_dir / "tracks/A3_DFINE_KIN_LINK_CTRL" / f"{seq}.txt")

        st_trs = trs if best_st == "A4_ST_IDC_LINK" else split_tracklets_on_severe_collision(trs)[0]
        rst, _ = link_tracklets_bounded(st_trs, mode="st_idc", threshold=float(ths[best_st]), st_idc_model=st_40)
        write_mot_txt(rst, d_dir / "tracks" / best_st_zip_name / f"{seq}.txt")

    # 4. Package verified ZIPs + same-pipeline live & cache causality check on dancetrack0003
    zip_records = {}
    test_causality = {}
    live_full = d_dir / "live_0003_full"
    live_trunc = d_dir / "causality_0003"

    for zip_arm, base_arm in arm_spec:
        zip_records[zip_arm] = verify_test35_zip(d_dir / "tracks" / zip_arm, test35, SUB_DIR / f"{zip_arm}_test35.zip")
        trunc_lim = 200 if base_arm in ("A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE") else 260
        base_args = [
            "s37_worker", "--physical-gpu", "1", "--img-root", str(img_test), "--det-root", str(det_t35),
            "--arm", base_arm, "--seqs", "dancetrack0003", "--tau-det", str(tau_det), "--skip-existing",
        ]
        if base_arm != "A0_S0_PERSISTENT_SAM2":
            base_args += ["--amodal-ckpt", str(m3_40_ckpt)]
        if base_arm in ("A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
            base_args += ["--st-thresh", str(float(ths[base_arm]))]
        if base_arm in ("A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
            base_args += ["--st-idc-ckpt", str(st_40_ckpt)]

        if not (live_full / "tracks" / base_arm / "dancetrack0003.txt").exists():
            g.launch(next_guard_id(f"d_full03_{zip_arm.lower()}"), (1,), command(*base_args, "--out-dir", str(live_full), mode="sam"))
        if not (live_trunc / "tracks" / base_arm / "dancetrack0003.txt").exists():
            g.launch(next_guard_id(f"d_causal_{zip_arm.lower()}"), (1,), command(*base_args, "--out-dir", str(live_trunc), "--max-frames", str(trunc_lim), mode="sam"))

        lf200 = prefix_lines(live_full / "tracks" / base_arm / "dancetrack0003.txt", 200)
        lt200 = prefix_lines(live_trunc / "tracks" / base_arm / "dancetrack0003.txt", 200)
        live_diffs = sum(1 for a, b in zip(lf200, lt200) if a != b) + abs(len(lf200) - len(lt200))

        # Cache full vs truncated parity matching ZIP
        zip_200 = prefix_lines(d_dir / "tracks" / zip_arm / "dancetrack0003.txt", 200)
        if base_arm in ("A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE"):
            c_rows = emit_arm_from_cache(t35_cache / "dancetrack0003.npz", base_arm, amodal_ckpt=str(m3_40_ckpt) if base_arm == "A2_S0_M3_ONLINE" else "")
            c_tmp = d_dir / "_tmp_cache_trunc_0003.txt"
            write_mot_txt([r for r in c_rows if int(r[0]) <= trunc_lim], c_tmp)
        else:
            trs_tr, _ = build_a2_tracklets_from_cache(t35_cache / "dancetrack0003.npz", amodal_mlp=mlp_40, max_frame=trunc_lim)
            if base_arm == "A5_ST_IDC_SPLIT_LINK":
                trs_tr, _ = split_tracklets_on_severe_collision(trs_tr)
            mode_str = "kinematic" if base_arm == "A3_KIN_LINK_CTRL" else "st_idc"
            c_rows, _ = link_tracklets_bounded(trs_tr, mode=mode_str, threshold=float(ths[base_arm]), st_idc_model=st_40 if mode_str == "st_idc" else None)
            c_tmp = d_dir / "_tmp_cache_trunc_0003.txt"
            write_mot_txt(c_rows, c_tmp)
        ct200 = prefix_lines(c_tmp, 200)
        c_tmp.unlink()
        cache_diffs = sum(1 for a, b in zip(zip_200, ct200) if a != b) + abs(len(zip_200) - len(ct200))

        test_causality[zip_arm] = dict(
            sequence="dancetrack0003", trunc_frames=trunc_lim, prefix_checked=200,
            live_diffs_le_200=live_diffs, cache_trunc_diffs_le_200=cache_diffs,
            gt_read=False, passed=(live_diffs == 0 and cache_diffs == 0),
        )
        if not test_causality[zip_arm]["passed"]:
            raise RuntimeError(f"test35 dancetrack0003 causality FAILED for {zip_arm}: {test_causality[zip_arm]}")

    verif = dict(
        at=now(), status="PASS", passed=True,
        packaged_arms=[x[0] for x in arm_spec], zips=zip_records,
        causality_0003=test_causality, gt_read=False, auto_upload_executed=False,
    )
    write(d_dir / "test35_packaging_verification.json", verif)
    write(RUN / "stage_d.json", verif)
    print("S37 STAGE D PASS:", json.dumps(zip_records, indent=2))


if __name__ == "__main__":
    main()
