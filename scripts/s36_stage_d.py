#!/usr/bin/env python3
"""S36 Stage D: Conditional blind DanceTrack test35 CodaBench ZIP packaging (NEVER auto-uploads)."""

import json
from pathlib import Path
import zipfile

import torch

from s36_amodal import AmodalRefinerMLP
from s36_common import RUN, S27, SUB_DIR, command, freeze, guard, next_guard_id, now, read, sha, split_sequences, write
from s36_engine import emit_arm_from_cache, write_mot_txt
from s36_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision


def frame_weight_test(seq: str) -> int:
    return int(read(S27 / "test_features" / seq / "summary.json")["frames"])


def prefix_lines(txt_path: Path, max_fr: int) -> list[str]:
    out = []
    for line in txt_path.read_text().splitlines():
        if not line.strip():
            continue
        if int(line.split(",")[0]) <= max_fr:
            out.append(line)
    return out


def verify_test35_zip(txt_dir: Path, seqs: list[str], zip_path: Path) -> dict:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    row_counts = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for seq in sorted(seqs):
            src = txt_dir / f"{seq}.txt"
            if not src.exists():
                raise FileNotFoundError(f"Missing test35 prediction: {src}")
            lines = [l for l in src.read_text().splitlines() if l.strip()]
            row_counts[seq] = len(lines)
            zf.write(src, arcname=f"{seq}.txt")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        if names != sorted(f"{s}.txt" for s in seqs):
            raise RuntimeError(f"ZIP entry mismatch in {zip_path}: count={len(names)}")
    return dict(
        zip_path=str(zip_path),
        zip_bytes=zip_path.stat().st_size,
        zip_sha256=sha(zip_path),
        sequences=len(seqs),
        total_rows=sum(row_counts.values()),
    )


def main():
    g = guard()
    splits = split_sequences()
    test35 = splits["test35"]

    a1 = read(RUN / "stage_a1.json")
    sc = read(RUN / "stage_c.json") if (RUN / "stage_c.json").exists() else None
    trigger = bool(a1.get("passed")) or bool(sc and sc["gates"]["stage_c_st_idc_passed"])
    if not trigger:
        write(RUN / "stage_d.json", dict(at=now(), status="SKIPPED_NO_PROMOTION_GATE_PASSED", trigger=False))
        return

    cal = read(RUN / "calibration_lock.json") if (RUN / "calibration_lock.json").exists() else None
    ths = cal["locked_thresholds"] if cal else {}
    test_arms = ["A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE"]
    if sc is not None:
        win_st = sc["gates"]["best_st_idc_arm"]
        if sc["combined"][win_st]["HOTA"] > sc["combined"]["A2_S0_M3_ONLINE"]["HOTA"]:
            test_arms.append(win_st)

    freeze("stage_d", choices={"arms": test_arms})
    d_dir = RUN / "stage_d"
    t35_cache = RUN / "cache/test35"
    m3_40_ckpt = RUN / "models/m3/m3_train40.pt"
    st_40_ckpt = RUN / "models/st_idc/st_idc_train40.pt"

    # 1. Run clean S0 persistent SAM 2.1 Large ONCE on blind test35 (gt_read=false)
    shards = g.distribute(test35, weight_fn=frame_weight_test)
    jobs = []
    for card, sub_seqs in shards.items():
        rid = next_guard_id(f"d_t35_s0_g{card}")
        args = [
            "s36_worker", "--physical-gpu", str(card), "--split", "test",
            "--arm", "A0_S0_PERSISTENT_SAM2", "--seqs", ",".join(sub_seqs),
            "--out-dir", str(d_dir), "--cache-dir", str(t35_cache), "--skip-existing",
        ]
        jobs.append((rid, (card,), command(*args, mode="sam"), None))
    g.parallel(jobs)

    # 2. Materialize A2_S0_M3_ONLINE and (if qualified) winning ST-IDC arm from test35 cache
    for seq in test35:
        write_mot_txt(
            emit_arm_from_cache(t35_cache / f"{seq}.npz", "A2_S0_M3_ONLINE", amodal_ckpt=str(m3_40_ckpt)),
            d_dir / "tracks/A2_S0_M3_ONLINE" / f"{seq}.txt",
        )

    if len(test_arms) > 2:
        win_st = test_arms[2]
        mlp_40 = AmodalRefinerMLP()
        mlp_40.load_state_dict(torch.load(m3_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
        mlp_40.eval()
        st_40 = STIDCNet()
        st_40.load_state_dict(torch.load(st_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
        st_40.eval()
        for seq in test35:
            trs, _ = build_a2_tracklets_from_cache(t35_cache / f"{seq}.npz", amodal_mlp=mlp_40)
            if win_st == "A5_ST_IDC_SPLIT_LINK":
                trs, _ = split_tracklets_on_severe_collision(
                    trs, miou_thresh=float(ths["a5_split_miou"]), nu_thresh=float(ths["a5_split_nu"]), min_run_frames=int(ths["a5_min_run"])
                )
            rows, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths[win_st]), st_idc_model=st_40)
            write_mot_txt(rows, d_dir / "tracks" / win_st / f"{seq}.txt")

    # 3. Package verified ZIPs + run live dancetrack0003 causal prefix check on GPU 1
    zip_records = {}
    test_causality = {}
    for arm in test_arms:
        zip_records[arm] = verify_test35_zip(
            d_dir / "tracks" / arm,
            test35,
            SUB_DIR / f"{arm}_test35.zip",
        )
        trunc_lim = 200 if arm in ("A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE") else 260
        t3_dir = d_dir / "causality_0003"
        args_t3 = [
            "s36_worker", "--physical-gpu", "1", "--split", "test", "--arm", arm,
            "--seqs", "dancetrack0003", "--out-dir", str(t3_dir),
            "--max-frames", str(trunc_lim), "--skip-existing",
        ]
        if arm != "A0_S0_PERSISTENT_SAM2":
            args_t3 += ["--amodal-ckpt", str(m3_40_ckpt)]
        if arm in ("A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
            args_t3 += ["--st-idc-ckpt", str(st_40_ckpt), "--st-thresh", str(float(ths[arm]))]
        if not (t3_dir / "tracks" / arm / "dancetrack0003.txt").exists():
            g.launch(next_guard_id(f"d_causal_{arm.lower()}"), (1,), command(*args_t3, mode="sam"))
        f200 = prefix_lines(d_dir / "tracks" / arm / "dancetrack0003.txt", 200)
        t200 = prefix_lines(t3_dir / "tracks" / arm / "dancetrack0003.txt", 200)
        diffs = sum(1 for a, b in zip(f200, t200) if a != b) + abs(len(f200) - len(t200))
        test_causality[arm] = dict(sequence="dancetrack0003", trunc_frames=trunc_lim, diffs_le_200=diffs, gt_read=False, passed=(diffs == 0))

    write(RUN / "stage_d.json", dict(at=now(), status="PASS", zips=zip_records, causality_0003=test_causality, gt_read=False))
    print("STAGE D PASS:", json.dumps(zip_records, indent=2))


if __name__ == "__main__":
    main()
