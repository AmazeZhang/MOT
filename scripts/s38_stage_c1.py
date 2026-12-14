#!/usr/bin/env python3
"""S38 Stage C1: DanceTrack val25 S0_V2_TMS_COI 6-arm 3-seed {13, 37, 73} evaluation (ZERO val25 tuning)."""

import json
from pathlib import Path
import statistics

import torch

from s38_amodal import AmodalRefinerMLP, train_amodal_model
from s38_common import DANCE_ARMS, DANCE_ROOT, RUN, S26, SEEDS, command, freeze, guard, next_guard_id, now, read, split_sequences, write
from s38_engine import emit_arm_from_cache, write_mot_txt
from s38_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s38_stage_b import _distribute_run_v2


def _load_mlp(ckpt: Path) -> AmodalRefinerMLP:
    m = AmodalRefinerMLP()
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"])
    m.eval()
    return m


def _load_st(ckpt: Path) -> STIDCNet:
    m = STIDCNet()
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"])
    m.eval()
    return m


def prefix_lines(txt_path: Path, max_fr: int) -> list[str]:
    return [l for l in txt_path.read_text().splitlines() if l.strip() and int(l.split(",")[0]) <= max_fr]


def main():
    g = guard()
    sb = read(RUN / "stage_b.json")
    if not sb.get("passed"):
        out = {"at": now(), "status": "SKIPPED_STAGE_B_NEGATIVE_GATE", "passed": False}
        write(RUN / "stage_c1.json", out)
        print("S38 STAGE C1 SKIPPED: Stage B dev8 gate failed.")
        return

    win_name = sb["winner_name"]
    splits = split_sequences()
    train32 = splits["motion_train32"]
    dev8 = splits["motion_dev8"]
    train40 = splits["train40"]
    val25 = splits["val25"]
    img_train = DANCE_ROOT / "train"
    img_val = DANCE_ROOT / "val"
    det_t40 = S26 / "detector_features/train"
    det_v25 = S26 / "detector_features/val"
    w_train = lambda s: int(read(det_t40 / s / "summary.json")["frames"])
    w_val = lambda s: int(read(det_v25 / s / "summary.json")["frames"])

    c1_dir = RUN / "stage_c1"
    freeze("stage_c1", choices={"winner_v2": win_name, "tau_det": 0.50, "seeds": list(SEEDS), "zero_val25_tuning": True})

    # 1. Cache S0_V2 rollout telemetry ONCE on train40 & val25
    t40_cache = RUN / "cache/dance_v2/train40"
    v25_cache = RUN / "cache/dance_v2/val25"
    _distribute_run_v2(g, "c1_v2_t40", img_train, det_t40, train40, c1_dir / "train40_s0", t40_cache, win_name, 0.50, w_train)
    _distribute_run_v2(g, "c1_v2_v25", img_val, det_v25, val25, c1_dir / "val25_s0", v25_cache, win_name, 0.50, w_val)

    tr_root = c1_dir / "tracks"
    for arm in ("V2_A0_TMS_COI_SAM2", "V2_A1_RULE_CTRL"):
        for seq in val25:
            write_mot_txt(emit_arm_from_cache(v25_cache / f"{seq}.npz", arm), tr_root / arm / f"{seq}.txt")

    # 2. Train 3-seed M3 (16 ep, matching S36/S37 B0) & 3-seed ST-IDC (24 ep) in parallel on GPUs 1,2,3
    kin_grid = [0.30, 0.35, 0.42, 0.50]
    a4_grid = [0.35, 0.40, 0.50, 0.60]
    a5_grid = [0.40, 0.45, 0.55, 0.65]
    eval_conds = ["V2_A0_TMS_COI_SAM2", "V2_A1_RULE_CTRL"]
    cal_by_seed = {}
    training_records = {}
    seed_gpu = {13: 1, 37: 2, 73: 3}

    st32_jobs = []
    for seed in SEEDS:
        sdir = c1_dir / f"seed{seed}"
        m3_32_ckpt = sdir / "m3_train32.pt"
        m3_40_ckpt = sdir / "m3_train40.pt"
        if not m3_32_ckpt.exists():
            train_amodal_model(t40_cache, img_train, train32, m3_32_ckpt, sdir / "m3_train32_curve.csv", seed=seed, epochs=16, device="cpu")
        if not m3_40_ckpt.exists():
            train_amodal_model(t40_cache, img_train, train40, m3_40_ckpt, sdir / "m3_train40_curve.csv", seed=seed, epochs=16, device="cpu")
        st_32_ckpt = sdir / "st_idc_train32.pt"
        if not st_32_ckpt.exists():
            card = seed_gpu[seed]
            st32_jobs.append((
                next_guard_id(f"c1_st32_s{seed}_g{card}"),
                (card,),
                command(
                    "s38_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t40_cache), "--gt-root", str(img_train),
                    "--amodal-ckpt", str(m3_32_ckpt), "--train-split", "motion_train32",
                    "--out-ckpt", str(st_32_ckpt), "--curve-csv", str(sdir / "st_idc_train32_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st32_jobs:
        g.parallel(st32_jobs)

    st40_jobs = []
    for seed in SEEDS:
        sdir = c1_dir / f"seed{seed}"
        m3_32_ckpt = sdir / "m3_train32.pt"
        st_32_ckpt = sdir / "st_idc_train32.pt"

        # Strictly calibrate thresholds on motion_dev8
        cal_tr = sdir / "dev8_cal/tracks"
        mlp_32 = _load_mlp(m3_32_ckpt)
        st_32 = _load_st(st_32_ckpt)
        dev8_trs = {seq: build_a2_tracklets_from_cache(t40_cache / f"{seq}.npz", amodal_mlp=mlp_32)[0] for seq in dev8}
        cands = []
        for th in kin_grid:
            cn = f"A3_kin_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in dev8:
                rows, _ = link_tracklets_bounded(dev8_trs[seq], mode="kinematic", threshold=th)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")
        for th in a4_grid:
            cn = f"A4_link_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in dev8:
                rows, _ = link_tracklets_bounded(dev8_trs[seq], mode="st_idc", threshold=th, st_idc_model=st_32)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")
        for th in a5_grid:
            cn = f"A5_split_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in dev8:
                spl, _ = split_tracklets_on_severe_collision(dev8_trs[seq])
                rows, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=th, st_idc_model=st_32)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")

        if not (sdir / "dev8_cal/official/metrics_summary.json").exists():
            g.cpu(
                f"c1_dev8_cal_s{seed}",
                command(
                    "s38_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "train",
                    "--tracker-root", str(cal_tr), "--conditions", ",".join(cands),
                    "--seqs", ",".join(dev8), "--out-dir", str(sdir / "dev8_cal/official"), mode="scorer",
                ),
            )
        cs = read(sdir / "dev8_cal/official/metrics_summary.json")["scores"]
        best_a3 = max([f"A3_kin_{int(round(th * 100)):03d}" for th in kin_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a4 = max([f"A4_link_{int(round(th * 100)):03d}" for th in a4_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a5 = max([f"A5_split_{int(round(th * 100)):03d}" for th in a5_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        ths = {
            "V2_A3_TMS_COI_KIN_LINK": int(best_a3.split("_")[-1]) / 100.0,
            "V2_A4_TMS_COI_ST_IDC": int(best_a4.split("_")[-1]) / 100.0,
            "V2_A5_TMS_COI_SPLIT_LINK": int(best_a5.split("_")[-1]) / 100.0,
        }
        cal_by_seed[str(seed)] = {"chosen": {"A3": best_a3, "A4": best_a4, "A5": best_a5}, "locked_thresholds": ths}

        m3_40_ckpt = sdir / "m3_train40.pt"
        st_40_ckpt = sdir / "st_idc_train40.pt"
        if not st_40_ckpt.exists():
            card = seed_gpu[seed]
            st40_jobs.append((
                next_guard_id(f"c1_st40_s{seed}_g{card}"),
                (card,),
                command(
                    "s38_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t40_cache), "--gt-root", str(img_train),
                    "--amodal-ckpt", str(m3_40_ckpt), "--train-split", "train40",
                    "--out-ckpt", str(st_40_ckpt), "--curve-csv", str(sdir / "st_idc_train40_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st40_jobs:
        g.parallel(st40_jobs)

    for seed in SEEDS:
        sdir = c1_dir / f"seed{seed}"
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

        mlp_40 = _load_mlp(m3_40_ckpt)
        st_40 = _load_st(st_40_ckpt)
        for arm in ("V2_A2_TMS_COI_M3_ONLINE", "V2_A3_TMS_COI_KIN_LINK", "V2_A4_TMS_COI_ST_IDC", "V2_A5_TMS_COI_SPLIT_LINK"):
            eval_conds.append(f"{arm}_s{seed}")
        for seq in val25:
            cnpz = v25_cache / f"{seq}.npz"
            write_mot_txt(emit_arm_from_cache(cnpz, "V2_A2_TMS_COI_M3_ONLINE", amodal_ckpt=str(m3_40_ckpt)), tr_root / f"V2_A2_TMS_COI_M3_ONLINE_s{seed}" / f"{seq}.txt")
            trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_40)
            r3, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["V2_A3_TMS_COI_KIN_LINK"]))
            write_mot_txt(r3, tr_root / f"V2_A3_TMS_COI_KIN_LINK_s{seed}" / f"{seq}.txt")
            r4, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths["V2_A4_TMS_COI_ST_IDC"]), st_idc_model=st_40)
            write_mot_txt(r4, tr_root / f"V2_A4_TMS_COI_ST_IDC_s{seed}" / f"{seq}.txt")
            spl, _ = split_tracklets_on_severe_collision(trs)
            r5, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=float(ths["V2_A5_TMS_COI_SPLIT_LINK"]), st_idc_model=st_40)
            write_mot_txt(r5, tr_root / f"V2_A5_TMS_COI_SPLIT_LINK_s{seed}" / f"{seq}.txt")

    if not (c1_dir / "official/metrics_summary.json").exists():
        g.cpu(
            "c1_val25_6arm_3seed_score",
            command(
                "s38_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "val",
                "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
                "--seqs", ",".join(val25), "--out-dir", str(c1_dir / "official"), "--with-clear", mode="scorer",
            ),
        )
    sc = read(c1_dir / "official/metrics_summary.json")["scores"]

    # GPU 1 live FPS/VRAM + causality check on dancetrack0004 (locked seed=73)
    prof_seq = "dancetrack0004"
    s73_dir = c1_dir / "seed73"
    s73_ths = cal_by_seed["73"]["locked_thresholds"]
    prof_dir = c1_dir / "gpu1_profile_dt0004"
    trunc_dir = c1_dir / "causality_dt0004"
    prof_summary = {}
    causality = {}
    for arm in DANCE_ARMS:
        trunc_lim = 200 if arm in ("V2_A0_TMS_COI_SAM2", "V2_A1_RULE_CTRL", "V2_A2_TMS_COI_M3_ONLINE") else 260
        base_args = [
            "s38_worker", "--physical-gpu", "1", "--img-root", str(img_val), "--det-root", str(det_v25),
            "--arm", arm, "--seqs", prof_seq, "--v2-config-name", win_name, "--tau-det", "0.50", "--skip-existing",
        ]
        if arm not in ("V2_A0_TMS_COI_SAM2", "V2_A1_RULE_CTRL"):
            base_args += ["--amodal-ckpt", str(s73_dir / "m3_train40.pt")]
        if arm in ("V2_A3_TMS_COI_KIN_LINK", "V2_A4_TMS_COI_ST_IDC", "V2_A5_TMS_COI_SPLIT_LINK"):
            base_args += ["--st-thresh", str(s73_ths[arm])]
        if arm in ("V2_A4_TMS_COI_ST_IDC", "V2_A5_TMS_COI_SPLIT_LINK"):
            base_args += ["--st-idc-ckpt", str(s73_dir / "st_idc_train40.pt")]

        if not (prof_dir / "meta" / arm / f"{prof_seq}.json").exists():
            g.launch(next_guard_id(f"c1_prof_{arm.lower()}"), (1,), command(*base_args, "--out-dir", str(prof_dir), mode="sam"))
        if not (trunc_dir / "meta" / arm / f"{prof_seq}.json").exists():
            g.launch(next_guard_id(f"c1_causal_{arm.lower()}"), (1,), command(*base_args, "--out-dir", str(trunc_dir), "--max-frames", str(trunc_lim), mode="sam"))

        pmeta = read(prof_dir / "meta" / arm / f"{prof_seq}.json")
        prof_summary[arm] = dict(frames=pmeta["frames"], elapsed_seconds=pmeta["elapsed_seconds"], fps=pmeta["fps"], peak_vram_gib=pmeta["peak_vram_gib"])
        f200 = prefix_lines(prof_dir / "tracks" / arm / f"{prof_seq}.txt", 200)
        t200 = prefix_lines(trunc_dir / "tracks" / arm / f"{prof_seq}.txt", 200)
        diffs = sum(1 for a, b in zip(f200, t200) if a != b) + abs(len(f200) - len(t200))
        look = int(pmeta["telemetry"].get("max_lookahead_verified", 0))
        causality[arm] = dict(sequence=prof_seq, trunc_frames=trunc_lim, prefix_checked=200, full_rows_le_200=len(f200), trunc_rows_le_200=len(t200), exact_diffs=diffs, max_lookahead_verified=look, passed=(diffs == 0 and look <= 60))

    summary = {}
    for arm in DANCE_ARMS:
        if arm in ("V2_A0_TMS_COI_SAM2", "V2_A1_RULE_CTRL"):
            vals = [sc[arm]["COMBINED_SEQ"]] * 3
        else:
            vals = [sc[f"{arm}_s{s}"]["COMBINED_SEQ"] for s in SEEDS]
        agg = {}
        for mk in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW"):
            arr = [float(v[mk]) for v in vals]
            agg[f"{mk}_mean"] = statistics.mean(arr)
            agg[f"{mk}_std"] = statistics.stdev(arr) if len(set(arr)) > 1 else 0.0
            agg[f"{mk}_by_seed"] = {str(s): float(v[mk]) for s, v in zip(SEEDS, vals)}
        summary[arm] = agg

    a0_m = summary["V2_A0_TMS_COI_SAM2"]["HOTA_mean"]
    a2_m = summary["V2_A2_TMS_COI_M3_ONLINE"]["HOTA_mean"]
    best_all = max(summary[a]["HOTA_mean"] for a in DANCE_ARMS[2:])
    best_st = max(["V2_A4_TMS_COI_ST_IDC", "V2_A5_TMS_COI_SPLIT_LINK"], key=lambda a: summary[a]["HOTA_mean"])
    causal_ok = all(v["passed"] for v in causality.values())
    passed = (a2_m > a0_m + 1.50) and (best_all >= 69.50 or a2_m >= 68.00) and causal_ok

    out = dict(
        at=now(),
        status="PASS" if passed else "GATE_NOT_MET",
        winner_v2=win_name,
        calibration_by_seed=cal_by_seed,
        training=training_records,
        summary_3seed=summary,
        gpu1_profile_dt0004=prof_summary,
        causality_dt0004=causality,
        gates=dict(
            v2_a2_minus_v2_a0=a2_m - a0_m,
            v2_a2_online_mean=a2_m,
            max_v2_a2_to_a5=best_all,
            best_st_idc_arm=best_st,
            causal_ok=causal_ok,
            passed=passed,
        ),
        passed=passed,
    )
    write(RUN / "stage_c1.json", out)
    print("S38 STAGE C1 VAL25:", json.dumps({k: f"{v['HOTA_mean']:.3f} ± {v['HOTA_std']:.3f} (AssA {v['AssA_mean']:.3f})" for k, v in summary.items()}, indent=2))
    print("S38 STAGE C1 GATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
