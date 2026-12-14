#!/usr/bin/env python3
"""S39 Stage B: 6-GPU SAM 3.1 train40 rollout cache + 3-seed {13,37,73} train32->dev8 calibration & final train40 fit."""

import csv
import json
from pathlib import Path

import torch

from s39_amodal import AmodalRefinerMLP
from s39_common import DANCE_ROOT, RUN, S26, SEEDS, command, freeze, guard, next_guard_id, now, read, split_sequences, write
from s39_sam31_engine import emit_arm_from_cache, write_mot_txt
from s39_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision


def _load_amodal_mlp(ckpt_path: Path) -> AmodalRefinerMLP:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = AmodalRefinerMLP()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def _load_st_idc(ckpt_path: Path) -> STIDCNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = STIDCNet()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def main():
    g = guard()
    assert read(RUN / "stage_a1.json").get("passed") is True, "Stage A1 gate must PASS before Stage B"

    splits = split_sequences()
    train40 = splits["train40"]
    train32 = splits["motion_train32"]
    dev8 = splits["motion_dev8"]
    img_train = DANCE_ROOT / "train"
    det_train = S26 / "detector_features/train"
    w_train = lambda s: int(read(det_train / s / "summary.json")["frames"])

    freeze("stage_b", choices={
        "train40_rollout": "6-GPU SAM 3.1 Object Multiplex (gt_read=False)",
        "internal_train": "motion_train32",
        "internal_cal": "motion_dev8",
        "final_train": "train40",
        "seeds": list(SEEDS),
        "zero_val25_access": True,
    })

    # 1. Run SAM 3.1 Object Multiplex once across 6 GPUs on train40 (40 seqs, 41,796 frames, gt_read=False)
    t40_rollout_dir = RUN / "rollouts/train40"
    t40_cache = RUN / "cache/train40"
    missing_cache = [s for s in train40 if not (t40_cache / f"{s}.npz").exists()]
    if missing_cache:
        shards = g.distribute(missing_cache, weight_fn=w_train)
        jobs = []
        for card, sub in shards.items():
            rid = next_guard_id(f"b_t40_sam31_g{card}")
            args = [
                "s39_worker",
                "--physical-gpu", str(card),
                "--img-root", str(img_train),
                "--det-root", str(det_train),
                "--arm", "M31_A0_NATIVE_SAM31",
                "--seqs", ",".join(sub),
                "--out-dir", str(t40_rollout_dir),
                "--cache-dir", str(t40_cache),
                "--skip-existing",
            ]
            jobs.append((rid, (card,), command(*args, mode="sam31"), None))
        g.parallel(jobs)

    total_t40_frames = 0
    for seq in train40:
        assert (t40_cache / f"{seq}.npz").exists(), f"Missing train40 cache: {seq}"
        m = read(t40_rollout_dir / "meta/M31_A0_NATIVE_SAM31" / f"{seq}.json")
        assert m.get("gt_read") is False
        total_t40_frames += int(m["frames"])
    assert total_t40_frames == 41796, f"Expected 41796 train40 frames, got {total_t40_frames}"

    # 2. Per-seed (13, 37, 73): internal motion_train32 -> motion_dev8 calibration -> final train40 fit
    kin_grid = [0.35, 0.42, 0.50, 0.58, 0.65]
    a4_grid = [0.40, 0.50, 0.60, 0.68, 0.75]
    a5_grid = [0.45, 0.55, 0.65, 0.72]

    dev8_frames = sum(w_train(s) for s in dev8)
    dev8_rows = []
    cal_by_seed = {}
    models_by_seed = {}

    for seed in SEEDS:
        m3_32 = RUN / f"models/m3/m3_train32_s{seed}.pt"
        st_32 = RUN / f"models/st_idc/st_idc_train32_s{seed}.pt"
        m3_40 = RUN / f"models/m3/m3_train40_s{seed}.pt"
        st_40 = RUN / f"models/st_idc/st_idc_train40_s{seed}.pt"

        if not m3_32.exists():
            g.launch(
                next_guard_id(f"b_m3_t32_s{seed}_g1"),
                (1,),
                command(
                    "s39_amodal", "--physical-gpu", "1", "--cache-dir", str(t40_cache),
                    "--gt-root", str(img_train), "--train-split", "motion_train32",
                    "--out-ckpt", str(m3_32), "--curve-csv", str(m3_32.with_name(f"m3_train32_s{seed}_curve.csv")),
                    "--epochs", "16", "--seed", str(seed), mode="sam31",
                ),
            )
        if not st_32.exists():
            g.launch(
                next_guard_id(f"b_stidc_t32_s{seed}_g1"),
                (1,),
                command(
                    "s39_st_idc", "--physical-gpu", "1", "--cache-dir", str(t40_cache),
                    "--gt-root", str(img_train), "--amodal-ckpt", str(m3_32),
                    "--train-split", "motion_train32", "--out-ckpt", str(st_32),
                    "--curve-csv", str(st_32.with_name(f"st_idc_train32_s{seed}_curve.csv")),
                    "--epochs", "24", "--seed", str(seed), mode="sam31",
                ),
            )

        # Calibration on motion_dev8 (strictly internal!)
        b_seed_dir = RUN / f"stage_b/dev8_cal_s{seed}"
        tr_root = b_seed_dir / "tracks"
        if not (b_seed_dir / "official/metrics_summary.json").exists():
            mlp_32 = _load_amodal_mlp(m3_32)
            st_32_net = _load_st_idc(st_32)
            dev_trs = {}
            for seq in dev8:
                cnpz = t40_cache / f"{seq}.npz"
                write_mot_txt(emit_arm_from_cache(cnpz, "M31_A0_NATIVE_SAM31"), tr_root / "M31_A0_NATIVE_SAM31" / f"{seq}.txt")
                write_mot_txt(emit_arm_from_cache(cnpz, "M31_A2_M3_INDOMAIN", amodal_ckpt=str(m3_32)), tr_root / "M31_A2_M3_INDOMAIN" / f"{seq}.txt")
                trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_32)
                dev_trs[seq] = trs

            cand_names = ["M31_A0_NATIVE_SAM31", "M31_A2_M3_INDOMAIN"]
            for th in kin_grid:
                cn = f"M31_A3_kin_{int(th*100):03d}"
                cand_names.append(cn)
                for seq in dev8:
                    rows, _ = link_tracklets_bounded(dev_trs[seq], mode="kinematic", threshold=th)
                    write_mot_txt(rows, tr_root / cn / f"{seq}.txt")
            for th in a4_grid:
                cn = f"M31_A4_link_{int(th*100):03d}"
                cand_names.append(cn)
                for seq in dev8:
                    rows, _ = link_tracklets_bounded(dev_trs[seq], mode="st_idc", threshold=th, st_idc_model=st_32_net)
                    write_mot_txt(rows, tr_root / cn / f"{seq}.txt")
            for th in a5_grid:
                cn = f"M31_A5_split_{int(th*100):03d}"
                cand_names.append(cn)
                for seq in dev8:
                    spl_trs, _ = split_tracklets_on_severe_collision(dev_trs[seq])
                    rows, _ = link_tracklets_bounded(spl_trs, mode="st_idc", threshold=th, st_idc_model=st_32_net)
                    write_mot_txt(rows, tr_root / cn / f"{seq}.txt")

            g.cpu(
                f"b_dev8_cal_s{seed}",
                command(
                    "s39_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "train",
                    "--tracker-root", str(tr_root), "--conditions", ",".join(cand_names),
                    "--seqs", ",".join(dev8), "--out-dir", str(b_seed_dir / "official"), "--with-clear", mode="scorer",
                ),
            )

        cal_scores = read(b_seed_dir / "official/metrics_summary.json")["scores"]
        cand_names_sorted = ["M31_A0_NATIVE_SAM31", "M31_A2_M3_INDOMAIN"] + [
            f"M31_A3_kin_{int(th*100):03d}" for th in kin_grid
        ] + [
            f"M31_A4_link_{int(th*100):03d}" for th in a4_grid
        ] + [
            f"M31_A5_split_{int(th*100):03d}" for th in a5_grid
        ]
        for cn in cand_names_sorted:
            m = cal_scores[cn]["COMBINED_SEQ"]
            dev8_rows.append({
                "seed": seed,
                "condition": cn,
                "frames": dev8_frames,
                **{k: m[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")},
            })

        best_a3 = max([f"M31_A3_kin_{int(th*100):03d}" for th in kin_grid], key=lambda c: (cal_scores[c]["COMBINED_SEQ"]["HOTA"], cal_scores[c]["COMBINED_SEQ"]["AssA"]))
        best_a4 = max([f"M31_A4_link_{int(th*100):03d}" for th in a4_grid], key=lambda c: (cal_scores[c]["COMBINED_SEQ"]["HOTA"], cal_scores[c]["COMBINED_SEQ"]["AssA"]))
        best_a5 = max([f"M31_A5_split_{int(th*100):03d}" for th in a5_grid], key=lambda c: (cal_scores[c]["COMBINED_SEQ"]["HOTA"], cal_scores[c]["COMBINED_SEQ"]["AssA"]))

        cal_by_seed[str(seed)] = {
            "tau_a3": int(best_a3.split("_")[-1]) / 100.0,
            "tau_a4": int(best_a4.split("_")[-1]) / 100.0,
            "tau_a5": int(best_a5.split("_")[-1]) / 100.0,
            "best_a3_cond": best_a3,
            "best_a4_cond": best_a4,
            "best_a5_cond": best_a5,
            "dev8_a0": cal_scores["M31_A0_NATIVE_SAM31"]["COMBINED_SEQ"],
            "dev8_a2_indomain": cal_scores["M31_A2_M3_INDOMAIN"]["COMBINED_SEQ"],
            "dev8_best_a3": cal_scores[best_a3]["COMBINED_SEQ"],
            "dev8_best_a4": cal_scores[best_a4]["COMBINED_SEQ"],
            "dev8_best_a5": cal_scores[best_a5]["COMBINED_SEQ"],
        }

        # Final train40 models per seed
        if not m3_40.exists():
            g.launch(
                next_guard_id(f"b_m3_t40_s{seed}_g1"),
                (1,),
                command(
                    "s39_amodal", "--physical-gpu", "1", "--cache-dir", str(t40_cache),
                    "--gt-root", str(img_train), "--train-split", "train40",
                    "--out-ckpt", str(m3_40), "--curve-csv", str(m3_40.with_name(f"m3_train40_s{seed}_curve.csv")),
                    "--epochs", "16", "--seed", str(seed), mode="sam31",
                ),
            )
        if not st_40.exists():
            g.launch(
                next_guard_id(f"b_stidc_t40_s{seed}_g1"),
                (1,),
                command(
                    "s39_st_idc", "--physical-gpu", "1", "--cache-dir", str(t40_cache),
                    "--gt-root", str(img_train), "--amodal-ckpt", str(m3_40),
                    "--train-split", "train40", "--out-ckpt", str(st_40),
                    "--curve-csv", str(st_40.with_name(f"st_idc_train40_s{seed}_curve.csv")),
                    "--epochs", "24", "--seed", str(seed), mode="sam31",
                ),
            )
        models_by_seed[str(seed)] = {
            "m3_train32_ckpt": str(m3_32),
            "m3_train32_summary": read(m3_32.with_suffix(".json")),
            "st_idc_train32_ckpt": str(st_32),
            "st_idc_train32_summary": read(st_32.with_suffix(".json")),
            "m3_train40_ckpt": str(m3_40),
            "m3_train40_summary": read(m3_40.with_suffix(".json")),
            "st_idc_train40_ckpt": str(st_40),
            "st_idc_train40_summary": read(st_40.with_suffix(".json")),
        }

    csv_path = RUN / "stage_b/dev8_internal_metrics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dev8_rows[0].keys()))
        w.writeheader()
        w.writerows(dev8_rows)

    cal_lock = {
        "at": now(),
        "calibration_split": "motion_dev8",
        "internal_train_split": "motion_train32",
        "final_train_split": "train40",
        "zero_val25_access": True,
        "a3_kin_grid": kin_grid,
        "a4_link_grid": a4_grid,
        "a5_split_grid": a5_grid,
        "by_seed": cal_by_seed,
        "models_by_seed": models_by_seed,
    }
    write(RUN / "calibration_lock.json", cal_lock)
    write(RUN / "stage_b.json", {
        "at": now(),
        "status": "PASS",
        "passed": True,
        "train40_seqs": len(train40),
        "train40_frames": total_t40_frames,
        "seeds": list(SEEDS),
        "calibration_by_seed": {
            s: {"tau_a3": v["tau_a3"], "tau_a4": v["tau_a4"], "tau_a5": v["tau_a5"]}
            for s, v in cal_by_seed.items()
        },
        "zero_val25_access": True,
    })
    print("S39 STAGE B PASS:", json.dumps(cal_lock["by_seed"], indent=2))


if __name__ == "__main__":
    main()
