#!/usr/bin/env python3
"""S37 Stage B0 (Pillar 1): DanceTrack val25 3-seed confirmation {13, 37, 73} reusing S36 v1 caches (parallel GPUs 1,2)."""

import json
from pathlib import Path
import statistics

import torch

from s37_amodal import AmodalRefinerMLP, train_amodal_model
from s37_common import ARMS, DANCE_ROOT, RUN, S36_REV2, S36_V1, SEEDS, command, freeze, guard, next_guard_id, now, read, split_sequences, write
from s37_engine import emit_arm_from_cache, write_mot_txt
from s37_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision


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
    assert read(RUN / "stage_a0.json").get("status") == "PASS", "Stage A0 must PASS before Stage B0."

    splits = split_sequences()
    train32 = splits["motion_train32"]
    dev8 = splits["motion_dev8"]
    train40 = splits["train40"]
    val25 = splits["val25"]
    gt_train = DANCE_ROOT / "train"

    freeze("stage_b0", choices={"seeds": list(SEEDS), "reused_s36_v1": True, "zero_new_sam2": True})

    t40_cache = S36_V1 / "cache/train40"
    v25_cache = S36_V1 / "cache/val25"
    b0_dir = RUN / "stage_b0"
    tr_root = b0_dir / "tracks"

    for arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL"):
        dst_dir = tr_root / arm
        dst_dir.mkdir(parents=True, exist_ok=True)
        for seq in val25:
            src = S36_V1 / "stage_a1/tracks" / arm / f"{seq}.txt"
            dst = dst_dir / f"{seq}.txt"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)

    cal_by_seed = {}
    training_records = {}
    eval_conds = ["A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL"]

    kin_grid = [0.30, 0.35, 0.42, 0.50]
    a4_grid = [0.35, 0.40, 0.50, 0.60]
    a5_grid = [0.40, 0.45, 0.55, 0.65]
    seed_gpu = {13: 1, 37: 2}

    # 1. Seed 73 read-only anchor from S36 v1 + S36-rev2
    cal_by_seed["73"] = read(S36_REV2 / "calibration_lock.json")
    training_records["73"] = {
        "reused_from": "S36_V1_and_S36_REV2",
        "m3_train32": read(S36_V1 / "models/m3/m3_train32.json"),
        "m3_train40": read(S36_V1 / "models/m3/m3_train40.json"),
        "st_idc_train32": read(S36_REV2 / "models/st_idc/st_idc_train32.json"),
        "st_idc_train40": read(S36_REV2 / "models/st_idc/st_idc_train40.json"),
    }
    for arm in ("A2_S0_M3_ONLINE", "A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
        cname = f"{arm}_s73"
        eval_conds.append(cname)
        dst_dir = tr_root / cname
        dst_dir.mkdir(parents=True, exist_ok=True)
        for seq in val25:
            src = S36_REV2 / "stage_c/tracks" / arm / f"{seq}.txt"
            dst = dst_dir / f"{seq}.txt"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)

    # 2. Seeds 13 & 37: M3 fit (16 ep matching S36 anchor) + parallel st_idc_train32 on GPUs {1, 2}
    st32_jobs = []
    for seed in (13, 37):
        sdir = b0_dir / f"seed{seed}"
        m3_32_ckpt = sdir / "m3_train32.pt"
        m3_40_ckpt = sdir / "m3_train40.pt"
        if not m3_32_ckpt.exists():
            train_amodal_model(t40_cache, gt_train, train32, m3_32_ckpt, sdir / "m3_train32_curve.csv", seed=seed, epochs=16, device="cpu")
        if not m3_40_ckpt.exists():
            train_amodal_model(t40_cache, gt_train, train40, m3_40_ckpt, sdir / "m3_train40_curve.csv", seed=seed, epochs=16, device="cpu")
        st_32_ckpt = sdir / "st_idc_train32.pt"
        if not st_32_ckpt.exists():
            card = seed_gpu[seed]
            st32_jobs.append((
                next_guard_id(f"b0_st32_s{seed}_g{card}"),
                (card,),
                command(
                    "s37_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t40_cache), "--gt-root", str(gt_train),
                    "--amodal-ckpt", str(m3_32_ckpt), "--train-split", "motion_train32",
                    "--out-ckpt", str(st_32_ckpt), "--curve-csv", str(sdir / "st_idc_train32_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st32_jobs:
        g.parallel(st32_jobs)

    # 3. Calibrate dev8 per seed & parallel st_idc_train40 on GPUs {1, 2}
    st40_jobs = []
    for seed in (13, 37):
        sdir = b0_dir / f"seed{seed}"
        m3_32_ckpt = sdir / "m3_train32.pt"
        m3_40_ckpt = sdir / "m3_train40.pt"
        st_32_ckpt = sdir / "st_idc_train32.pt"

        cal_tr = sdir / "dev8_cal/tracks"
        mlp_32 = _load_amodal_mlp(m3_32_ckpt)
        st_32 = _load_st_idc(st_32_ckpt)
        dev_trs = {seq: build_a2_tracklets_from_cache(t40_cache / f"{seq}.npz", amodal_mlp=mlp_32)[0] for seq in dev8}

        cands = []
        for th in kin_grid:
            cn = f"A3_kin_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in dev8:
                rows, _ = link_tracklets_bounded(dev_trs[seq], mode="kinematic", threshold=th)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")
        for th in a4_grid:
            cn = f"A4_link_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in dev8:
                rows, _ = link_tracklets_bounded(dev_trs[seq], mode="st_idc", threshold=th, st_idc_model=st_32)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")
        for th in a5_grid:
            cn = f"A5_split_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in dev8:
                spl, _ = split_tracklets_on_severe_collision(dev_trs[seq])
                rows, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=th, st_idc_model=st_32)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")

        if not (sdir / "dev8_cal/official/metrics_summary.json").exists():
            g.cpu(
                f"b0_dev8_cal_s{seed}",
                command(
                    "s37_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "train",
                    "--tracker-root", str(cal_tr), "--conditions", ",".join(cands),
                    "--seqs", ",".join(dev8), "--out-dir", str(sdir / "dev8_cal/official"), mode="scorer",
                ),
            )
        cs = read(sdir / "dev8_cal/official/metrics_summary.json")["scores"]
        best_a3 = max([f"A3_kin_{int(round(th * 100)):03d}" for th in kin_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a4 = max([f"A4_link_{int(round(th * 100)):03d}" for th in a4_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a5 = max([f"A5_split_{int(round(th * 100)):03d}" for th in a5_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        ths = {
            "A3_KIN_LINK_CTRL": int(best_a3.split("_")[-1]) / 100.0,
            "A4_ST_IDC_LINK": int(best_a4.split("_")[-1]) / 100.0,
            "A5_ST_IDC_SPLIT_LINK": int(best_a5.split("_")[-1]) / 100.0,
            "a5_split_miou": 0.55,
            "a5_split_nu": 0.45,
            "a5_min_run": 2,
        }
        cal_by_seed[str(seed)] = {"chosen": {"A3": best_a3, "A4": best_a4, "A5": best_a5}, "locked_thresholds": ths}

        st_40_ckpt = sdir / "st_idc_train40.pt"
        if not st_40_ckpt.exists():
            card = seed_gpu[seed]
            st40_jobs.append((
                next_guard_id(f"b0_st40_s{seed}_g{card}"),
                (card,),
                command(
                    "s37_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t40_cache), "--gt-root", str(gt_train),
                    "--amodal-ckpt", str(m3_40_ckpt), "--train-split", "train40",
                    "--out-ckpt", str(st_40_ckpt), "--curve-csv", str(sdir / "st_idc_train40_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st40_jobs:
        g.parallel(st40_jobs)

    # 4. Materialize val25 tracks for seeds 13 & 37
    for seed in (13, 37):
        sdir = b0_dir / f"seed{seed}"
        m3_32_ckpt = sdir / "m3_train32.pt"
        m3_40_ckpt = sdir / "m3_train40.pt"
        st_32_ckpt = sdir / "st_idc_train32.pt"
        st_40_ckpt = sdir / "st_idc_train40.pt"
        ths = cal_by_seed[str(seed)]["locked_thresholds"]
        training_records[str(seed)] = {
            "m3_train32": read(m3_32_ckpt.with_suffix(".json")),
            "m3_train40": read(m3_40_ckpt.with_suffix(".json")),
            "st_idc_train32": read(st_32_ckpt.with_suffix(".json")),
            "st_idc_train40": read(st_40_ckpt.with_suffix(".json")),
        }
        mlp_40 = _load_amodal_mlp(m3_40_ckpt)
        st_40 = _load_st_idc(st_40_ckpt)
        for arm in ("A2_S0_M3_ONLINE", "A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
            eval_conds.append(f"{arm}_s{seed}")
        for seq in val25:
            cnpz = v25_cache / f"{seq}.npz"
            write_mot_txt(emit_arm_from_cache(cnpz, "A2_S0_M3_ONLINE", amodal_ckpt=str(m3_40_ckpt)), tr_root / f"A2_S0_M3_ONLINE_s{seed}" / f"{seq}.txt")
            trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_40)
            r3, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["A3_KIN_LINK_CTRL"]))
            write_mot_txt(r3, tr_root / f"A3_KIN_LINK_CTRL_s{seed}" / f"{seq}.txt")
            r4, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths["A4_ST_IDC_LINK"]), st_idc_model=st_40)
            write_mot_txt(r4, tr_root / f"A4_ST_IDC_LINK_s{seed}" / f"{seq}.txt")
            spl, _ = split_tracklets_on_severe_collision(trs)
            r5, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=float(ths["A5_ST_IDC_SPLIT_LINK"]), st_idc_model=st_40)
            write_mot_txt(r5, tr_root / f"A5_ST_IDC_SPLIT_LINK_s{seed}" / f"{seq}.txt")

    g.cpu(
        "stage_b0_val25_3seed_score",
        command(
            "s37_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "val",
            "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
            "--seqs", ",".join(val25), "--out-dir", str(b0_dir / "official"), "--with-clear", mode="scorer",
        ),
    )
    sc = read(b0_dir / "official/metrics_summary.json")["scores"]

    anchors = {
        "A0_S0_PERSISTENT_SAM2": 64.057457447052,
        "A1_S0_RULE_CTRL": 64.31041955947876,
        "A2_S0_M3_ONLINE_s73": 66.97162389755249,
    }
    for k, exp in anchors.items():
        got = float(sc[k]["COMBINED_SEQ"]["HOTA"])
        if abs(got - exp) > 1e-9:
            raise RuntimeError(f"Seed 73 parity drift on {k}: {got} vs {exp}")

    summary = {}
    for arm in ARMS:
        vals = [sc[arm]["COMBINED_SEQ"]] * 3 if arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL") else [sc[f"{arm}_s{s}"]["COMBINED_SEQ"] for s in SEEDS]
        agg = {}
        for mk in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW"):
            arr = [float(v[mk]) for v in vals]
            agg[f"{mk}_mean"] = statistics.mean(arr)
            agg[f"{mk}_std"] = statistics.stdev(arr) if len(set(arr)) > 1 else 0.0
            agg[f"{mk}_by_seed"] = {str(s): float(v[mk]) for s, v in zip(SEEDS, vals)}
        summary[arm] = agg

    a2_wins = sum(1 for s in SEEDS if summary["A2_S0_M3_ONLINE"]["HOTA_by_seed"][str(s)] > summary["A0_S0_PERSISTENT_SAM2"]["HOTA_mean"])
    out = dict(
        at=now(),
        scope="val25_unseen_yolox_3seed",
        seeds=list(SEEDS),
        a2_wins_over_a0=a2_wins,
        calibration_by_seed=cal_by_seed,
        training=training_records,
        summary_3seed=summary,
        passed=(a2_wins == 3),
    )
    write(RUN / "stage_b0.json", out)
    print("S37 STAGE B0 (YOLOX 3-SEED VAL25):", json.dumps({k: {"HOTA": f"{v['HOTA_mean']:.3f}+/-{v['HOTA_std']:.3f}", "AssA": f"{v['AssA_mean']:.3f}", "IDF1": f"{v['IDF1_mean']:.3f}"} for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
