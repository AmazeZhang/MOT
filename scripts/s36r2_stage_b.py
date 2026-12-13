#!/usr/bin/env python3
"""S36-rev2 Stage B: Read-only reuse S36 v1 cache/train40 & M3 ckpts, train ST-IDC on motion_train32 -> calibrate dev8 -> final train40."""

import csv
import json
from pathlib import Path

import torch

from s36_amodal import AmodalRefinerMLP
from s36_engine import emit_arm_from_cache, write_mot_txt
from s36_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s36r2_common import RUN, S26, S36_V1, command, freeze, guard, next_guard_id, now, read, split_sequences, write


def _load_amodal_mlp(ckpt_path: Path) -> AmodalRefinerMLP:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = AmodalRefinerMLP()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def _load_st_idc(ckpt_path: Path, device: torch.device) -> STIDCNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = STIDCNet()
    m.load_state_dict(ck["state_dict"])
    m.to(device).eval()
    return m


def main():
    g = guard()
    assert read(RUN / "stage_a0.json").get("status") == "PASS", "Stage A0 must PASS before Stage B."

    splits = split_sequences()
    dev8 = splits["motion_dev8"]
    freeze(
        "stage_b",
        choices={
            "internal_train": "motion_train32",
            "internal_cal": "motion_dev8",
            "final_train": "train40",
            "reused_s36_v1_train40_cache": str(S36_V1 / "cache/train40"),
        },
    )

    # STRICT READ-ONLY inputs from verified S36 v1
    t40_cache = S36_V1 / "cache/train40"
    m3_32_ckpt = S36_V1 / "models/m3/m3_train32.pt"
    m3_40_ckpt = S36_V1 / "models/m3/m3_train40.pt"

    st_dir = RUN / "models/st_idc"
    st_32_ckpt = st_dir / "st_idc_train32.pt"
    st_40_ckpt = st_dir / "st_idc_train40.pt"

    # 1. Train internal ST-IDC strictly on motion_train32 (GPU 1 via guard, zero dev8/val25 access!)
    if not st_32_ckpt.exists():
        g.launch(
            next_guard_id("b_train_st_idc_m32_g1"),
            (1,),
            command(
                "s36_st_idc",
                "--physical-gpu", "1",
                "--cache-dir", str(t40_cache),
                "--amodal-ckpt", str(m3_32_ckpt),
                "--train-split", "motion_train32",
                "--out-ckpt", str(st_32_ckpt),
                "--curve-csv", str(st_dir / "st_idc_train32_curve.csv"),
                "--epochs", "24",
                "--seed", "73",
                mode="sam",
            ),
        )
    st_32_summary = read(st_32_ckpt.with_suffix(".json"))

    # 2. Internal calibration strictly on motion_dev8 (ZERO val25 access!)
    b_dir = RUN / "stage_b/dev8_calibration"
    tr_root = b_dir / "tracks"
    mlp_32 = _load_amodal_mlp(m3_32_ckpt)
    st_32 = _load_st_idc(st_32_ckpt, torch.device("cpu"))

    dev_tracklets = {}
    for seq in dev8:
        cnpz = t40_cache / f"{seq}.npz"
        write_mot_txt(emit_arm_from_cache(cnpz, "A2_S0_M3_ONLINE", amodal_ckpt=str(m3_32_ckpt)), tr_root / "A2_S0_M3_ONLINE" / f"{seq}.txt")
        trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_32)
        dev_tracklets[seq] = trs

    kin_grid = [0.35, 0.42, 0.50, 0.58, 0.65]
    a4_grid = [0.40, 0.50, 0.60, 0.68, 0.75]
    a5_grid = [0.45, 0.55, 0.65, 0.72]

    cand_names = ["A2_S0_M3_ONLINE"]
    for th in kin_grid:
        cname = f"A3_kin_{int(th*100):03d}"
        cand_names.append(cname)
        for seq in dev8:
            rows, _ = link_tracklets_bounded(dev_tracklets[seq], mode="kinematic", threshold=th)
            write_mot_txt(rows, tr_root / cname / f"{seq}.txt")

    for th in a4_grid:
        cname = f"A4_link_{int(th*100):03d}"
        cand_names.append(cname)
        for seq in dev8:
            rows, _ = link_tracklets_bounded(dev_tracklets[seq], mode="st_idc", threshold=th, st_idc_model=st_32)
            write_mot_txt(rows, tr_root / cname / f"{seq}.txt")

    for th in a5_grid:
        cname = f"A5_split_{int(th*100):03d}"
        cand_names.append(cname)
        for seq in dev8:
            spl_trs, _ = split_tracklets_on_severe_collision(dev_tracklets[seq])
            rows, _ = link_tracklets_bounded(spl_trs, mode="st_idc", threshold=th, st_idc_model=st_32)
            write_mot_txt(rows, tr_root / cname / f"{seq}.txt")

    g.cpu(
        "stage_b_dev8_cal_score",
        command(
            "s36_score",
            "--tracker-root", str(tr_root),
            "--conditions", ",".join(cand_names),
            "--seqs", ",".join(dev8),
            "--gt-split", "train",
            "--out-dir", str(b_dir / "official"),
            "--with-clear",
            mode="scorer",
        ),
    )
    cal_scores = read(b_dir / "official/metrics_summary.json")["scores"]

    best_a3_name = max([f"A3_kin_{int(th*100):03d}" for th in kin_grid], key=lambda c: (cal_scores[c]["COMBINED_SEQ"]["HOTA"], cal_scores[c]["COMBINED_SEQ"]["AssA"]))
    best_a4_name = max([f"A4_link_{int(th*100):03d}" for th in a4_grid], key=lambda c: (cal_scores[c]["COMBINED_SEQ"]["HOTA"], cal_scores[c]["COMBINED_SEQ"]["AssA"]))
    best_a5_name = max([f"A5_split_{int(th*100):03d}" for th in a5_grid], key=lambda c: (cal_scores[c]["COMBINED_SEQ"]["HOTA"], cal_scores[c]["COMBINED_SEQ"]["AssA"]))

    tau_a3 = int(best_a3_name.split("_")[-1]) / 100.0
    tau_a4 = int(best_a4_name.split("_")[-1]) / 100.0
    tau_a5 = int(best_a5_name.split("_")[-1]) / 100.0

    dev8_frames = sum(int(read(S26 / "detector_features/train" / s / "summary.json")["frames"]) for s in dev8)
    dev8_rows = []
    for cname in cand_names:
        m = cal_scores[cname]["COMBINED_SEQ"]
        dev8_rows.append({
            "condition": cname,
            "frames": dev8_frames,
            **{k: m[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
        })
    dev8_csv = RUN / "stage_b/dev8_internal_metrics.csv"
    with dev8_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "frames", "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag"])
        w.writeheader()
        w.writerows(dev8_rows)

    cal_lock = dict(
        at=now(),
        calibration_split="motion_dev8",
        a3_kin_grid=kin_grid,
        a4_link_grid=a4_grid,
        a5_split_grid=a5_grid,
        chosen={"A3_KIN_LINK_CTRL": best_a3_name, "A4_ST_IDC_LINK": best_a4_name, "A5_ST_IDC_SPLIT_LINK": best_a5_name},
        locked_thresholds={"A3_KIN_LINK_CTRL": tau_a3, "A4_ST_IDC_LINK": tau_a4, "A5_ST_IDC_SPLIT_LINK": tau_a5, "a5_split_miou": 0.55, "a5_split_nu": 0.45, "a5_min_run": 2},
        dev8_summary={
            "A2_S0_M3_ONLINE": cal_scores["A2_S0_M3_ONLINE"]["COMBINED_SEQ"],
            "A3_KIN_LINK_CTRL": cal_scores[best_a3_name]["COMBINED_SEQ"],
            "A4_ST_IDC_LINK": cal_scores[best_a4_name]["COMBINED_SEQ"],
            "A5_ST_IDC_SPLIT_LINK": cal_scores[best_a5_name]["COMBINED_SEQ"],
        },
        all_candidates={c: cal_scores[c]["COMBINED_SEQ"] for c in cand_names},
    )
    write(RUN / "calibration_lock.json", cal_lock)

    # 3. Train final ST-IDC on full train40 (seed=73, strictly disjoint from val25 & test35!)
    if not st_40_ckpt.exists():
        g.launch(
            next_guard_id("b_train_st_idc_t40_g1"),
            (1,),
            command(
                "s36_st_idc",
                "--physical-gpu", "1",
                "--cache-dir", str(t40_cache),
                "--amodal-ckpt", str(m3_40_ckpt),
                "--train-split", "train40",
                "--out-ckpt", str(st_40_ckpt),
                "--curve-csv", str(st_dir / "st_idc_train40_curve.csv"),
                "--epochs", "24",
                "--seed", "73",
                mode="sam",
            ),
        )
    st_40_summary = read(st_40_ckpt.with_suffix(".json"))

    import math
    assert all(math.isfinite(float(st_32_summary[k])) for k in ("ep1_loss", "final_loss"))
    assert all(math.isfinite(float(st_40_summary[k])) for k in ("ep1_loss", "final_loss"))

    stage_b = dict(
        at=now(),
        passed=True,
        st_idc_train32=st_32_summary,
        st_idc_train40=st_40_summary,
        locked_thresholds=cal_lock["locked_thresholds"],
        dev8_comparison=cal_lock["dev8_summary"],
    )
    write(RUN / "stage_b.json", stage_b)
    print("S36-REV2 STAGE B INTERNAL DEV8:", json.dumps(cal_lock["dev8_summary"], indent=2))
    print("S36-REV2 LOCKED THRESHOLDS:", cal_lock["locked_thresholds"])


if __name__ == "__main__":
    main()
