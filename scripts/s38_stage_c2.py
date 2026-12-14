#!/usr/bin/env python3
"""S38 Stage C2: SportsMOT val45 S0_V2_TMS_COI 7-arm 3-seed evaluation reusing S37 clean D-FINE-X caches."""

import json
from pathlib import Path
import statistics

import torch

from s38_amodal import AmodalRefinerMLP, train_amodal_model
from s38_common import (
    RUN,
    SEEDS,
    SPORTS_ARMS,
    SPORTS_DET_T45,
    SPORTS_DET_V45,
    SPORTS_ROOT,
    command,
    freeze,
    guard,
    next_guard_id,
    now,
    read,
    split_sequences,
    write,
)
from s38_engine import emit_arm_from_cache, write_mot_txt
from s38_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s38_stage_b import _distribute_run_v2
from s38_stage_c1 import prefix_lines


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


def main():
    g = guard()
    sb = read(RUN / "stage_b.json")
    if not sb.get("passed"):
        out = {"at": now(), "status": "SKIPPED_STAGE_B_NEGATIVE_GATE", "passed": False}
        write(RUN / "stage_c2.json", out)
        print("S38 STAGE C2 SKIPPED: Stage B dev8 gate failed.")
        return

    win_name = sb["winner_name"]
    splits = split_sequences()
    sp_cal40 = splits["sports_cal_train40"]
    sp_hold5 = splits["sports_cal_holdout5"]
    sp_train45 = splits["sports_train45"]
    sp_val45 = splits["sports_val45"]
    sp_strata = splits["sports_val_strata"]
    sp_meta = splits["sports_meta"]

    img_train = SPORTS_ROOT / "train"
    img_val = SPORTS_ROOT / "val"
    w_train = lambda s: int(sp_meta["sports_train"][s]["frames"])
    w_val = lambda s: int(sp_meta["sports_val"][s]["frames"])

    c2_dir = RUN / "stage_c2"
    tau_det = 0.55  # Locked from S37 sports_cal_holdout5 (zero val45 peeking!)
    freeze("stage_c2", choices={"winner_v2": win_name, "tau_det": tau_det, "sports_train": len(sp_train45), "sports_val": len(sp_val45), "seeds": list(SEEDS), "reused_s37_dfine_det": True})

    # 1. Cache S0_V2 rollout telemetry ONCE on SportsMOT train45 & val45
    t45_cache = RUN / "cache/sportsmot_v2/train45"
    v45_cache = RUN / "cache/sportsmot_v2/val45"
    _distribute_run_v2(g, "c2_v2_t45", img_train, SPORTS_DET_T45, sp_train45, c2_dir / "train45_s0", t45_cache, win_name, tau_det, w_train)
    _distribute_run_v2(g, "c2_v2_v45", img_val, SPORTS_DET_V45, sp_val45, c2_dir / "val45_s0", v45_cache, win_name, tau_det, w_val)

    tr_root = c2_dir / "tracks"
    dance_v2_m3_ckpt = RUN / "stage_c1/seed73/m3_train40.pt"
    assert dance_v2_m3_ckpt.is_file(), f"Missing DanceTrack V2 M3 ckpt: {dance_v2_m3_ckpt}"
    for seq in sp_val45:
        cnpz = v45_cache / f"{seq}.npz"
        write_mot_txt(emit_arm_from_cache(cnpz, "SP_V2_A0_PERSISTENT_SAM2"), tr_root / "SP_V2_A0_PERSISTENT_SAM2" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "SP_V2_A1_RULE_CTRL"), tr_root / "SP_V2_A1_RULE_CTRL" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "SP_V2_A2_M3_ZERO_SHOT_DANCE", amodal_ckpt=str(dance_v2_m3_ckpt)), tr_root / "SP_V2_A2_M3_ZERO_SHOT_DANCE" / f"{seq}.txt")

    # 2. 3-seed in-domain SportsMOT M3 (20 ep) & ST-IDC (24 ep) parallel on GPUs 1,2,3
    kin_grid = [0.30, 0.35, 0.42, 0.50]
    a4_grid = [0.35, 0.40, 0.50, 0.60]
    a5_grid = [0.40, 0.45, 0.55, 0.65]
    eval_conds = ["SP_V2_A0_PERSISTENT_SAM2", "SP_V2_A1_RULE_CTRL", "SP_V2_A2_M3_ZERO_SHOT_DANCE"]
    cal_by_seed = {}
    training_records = {}
    seed_gpu = {13: 1, 37: 2, 73: 3}

    st40_jobs = []
    for seed in SEEDS:
        sdir = c2_dir / f"seed{seed}"
        m3_40_ckpt = sdir / "m3_cal40.pt"
        m3_45_ckpt = sdir / "m3_train45.pt"
        if not m3_40_ckpt.exists():
            train_amodal_model(t45_cache, img_train, sp_cal40, m3_40_ckpt, sdir / "m3_cal40_curve.csv", seed=seed, epochs=20, device="cpu")
        if not m3_45_ckpt.exists():
            train_amodal_model(t45_cache, img_train, sp_train45, m3_45_ckpt, sdir / "m3_train45_curve.csv", seed=seed, epochs=20, device="cpu")
        st_40_ckpt = sdir / "st_idc_cal40.pt"
        if not st_40_ckpt.exists():
            card = seed_gpu[seed]
            st40_jobs.append((
                next_guard_id(f"c2_st40_s{seed}_g{card}"),
                (card,),
                command(
                    "s38_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t45_cache), "--gt-root", str(img_train),
                    "--amodal-ckpt", str(m3_40_ckpt), "--train-split", "sports_cal_train40",
                    "--out-ckpt", str(st_40_ckpt), "--curve-csv", str(sdir / "st_idc_cal40_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st40_jobs:
        g.parallel(st40_jobs)

    st45_jobs = []
    for seed in SEEDS:
        sdir = c2_dir / f"seed{seed}"
        m3_40_ckpt = sdir / "m3_cal40.pt"
        st_40_ckpt = sdir / "st_idc_cal40.pt"
        cal_tr = sdir / "hold5_cal/tracks"
        mlp_40 = _load_mlp(m3_40_ckpt)
        st_40 = _load_st(st_40_ckpt)
        h5_trs = {seq: build_a2_tracklets_from_cache(t45_cache / f"{seq}.npz", amodal_mlp=mlp_40)[0] for seq in sp_hold5}
        cands = []
        for th in kin_grid:
            cn = f"A3_kin_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in sp_hold5:
                rows, _ = link_tracklets_bounded(h5_trs[seq], mode="kinematic", threshold=th)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")
        for th in a4_grid:
            cn = f"A4_link_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in sp_hold5:
                rows, _ = link_tracklets_bounded(h5_trs[seq], mode="st_idc", threshold=th, st_idc_model=st_40)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")
        for th in a5_grid:
            cn = f"A5_split_{int(round(th * 100)):03d}"
            cands.append(cn)
            for seq in sp_hold5:
                spl, _ = split_tracklets_on_severe_collision(h5_trs[seq])
                rows, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=th, st_idc_model=st_40)
                write_mot_txt(rows, cal_tr / cn / f"{seq}.txt")

        if not (sdir / "hold5_cal/official/metrics_summary.json").exists():
            g.cpu(
                f"c2_hold5_cal_s{seed}",
                command(
                    "s38_score", "--mode", "tracker", "--dataset", "sportsmot", "--gt-split", "train",
                    "--tracker-root", str(cal_tr), "--conditions", ",".join(cands),
                    "--seqs", ",".join(sp_hold5), "--out-dir", str(sdir / "hold5_cal/official"), mode="scorer",
                ),
            )
        cs = read(sdir / "hold5_cal/official/metrics_summary.json")["scores"]
        best_a3 = max([f"A3_kin_{int(round(th * 100)):03d}" for th in kin_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a4 = max([f"A4_link_{int(round(th * 100)):03d}" for th in a4_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a5 = max([f"A5_split_{int(round(th * 100)):03d}" for th in a5_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        ths = {
            "SP_V2_A3_KIN_LINK_CTRL": int(best_a3.split("_")[-1]) / 100.0,
            "SP_V2_A4_ST_IDC_LINK": int(best_a4.split("_")[-1]) / 100.0,
            "SP_V2_A5_ST_IDC_SPLIT_LINK": int(best_a5.split("_")[-1]) / 100.0,
        }
        cal_by_seed[str(seed)] = {"chosen": {"A3": best_a3, "A4": best_a4, "A5": best_a5}, "locked_thresholds": ths}

        m3_45_ckpt = sdir / "m3_train45.pt"
        st_45_ckpt = sdir / "st_idc_train45.pt"
        if not st_45_ckpt.exists():
            card = seed_gpu[seed]
            st45_jobs.append((
                next_guard_id(f"c2_st45_s{seed}_g{card}"),
                (card,),
                command(
                    "s38_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t45_cache), "--gt-root", str(img_train),
                    "--amodal-ckpt", str(m3_45_ckpt), "--train-split", "sports_train45",
                    "--out-ckpt", str(st_45_ckpt), "--curve-csv", str(sdir / "st_idc_train45_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st45_jobs:
        g.parallel(st45_jobs)

    for seed in SEEDS:
        sdir = c2_dir / f"seed{seed}"
        m3_40_ckpt = sdir / "m3_cal40.pt"
        m3_45_ckpt = sdir / "m3_train45.pt"
        st_40_ckpt = sdir / "st_idc_cal40.pt"
        st_45_ckpt = sdir / "st_idc_train45.pt"
        ths = cal_by_seed[str(seed)]["locked_thresholds"]
        training_records[str(seed)] = {
            "m3_cal40": read(m3_40_ckpt.with_suffix(".json")),
            "m3_train45": read(m3_45_ckpt.with_suffix(".json")),
            "st_idc_cal40": read(st_40_ckpt.with_suffix(".json")),
            "st_idc_train45": read(st_45_ckpt.with_suffix(".json")),
        }

        mlp_45 = _load_mlp(m3_45_ckpt)
        st_45 = _load_st(st_45_ckpt)
        for arm in ("SP_V2_A2_M3_INDOMAIN", "SP_V2_A3_KIN_LINK_CTRL", "SP_V2_A4_ST_IDC_LINK", "SP_V2_A5_ST_IDC_SPLIT_LINK"):
            eval_conds.append(f"{arm}_s{seed}")
        for seq in sp_val45:
            cnpz = v45_cache / f"{seq}.npz"
            write_mot_txt(emit_arm_from_cache(cnpz, "SP_V2_A2_M3_INDOMAIN", amodal_ckpt=str(m3_45_ckpt)), tr_root / f"SP_V2_A2_M3_INDOMAIN_s{seed}" / f"{seq}.txt")
            trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_45)
            r3, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["SP_V2_A3_KIN_LINK_CTRL"]))
            write_mot_txt(r3, tr_root / f"SP_V2_A3_KIN_LINK_CTRL_s{seed}" / f"{seq}.txt")
            r4, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths["SP_V2_A4_ST_IDC_LINK"]), st_idc_model=st_45)
            write_mot_txt(r4, tr_root / f"SP_V2_A4_ST_IDC_LINK_s{seed}" / f"{seq}.txt")
            spl, _ = split_tracklets_on_severe_collision(trs)
            r5, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=float(ths["SP_V2_A5_ST_IDC_SPLIT_LINK"]), st_idc_model=st_45)
            write_mot_txt(r5, tr_root / f"SP_V2_A5_ST_IDC_SPLIT_LINK_s{seed}" / f"{seq}.txt")

    strata_path = c2_dir / "sports_val_strata.json"
    write(strata_path, sp_strata)
    if not (c2_dir / "official/metrics_summary.json").exists():
        g.cpu(
            "c2_val45_7arm_3seed_score",
            command(
                "s38_score", "--mode", "tracker", "--dataset", "sportsmot", "--gt-split", "val",
                "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
                "--seqs", ",".join(sp_val45), "--strata-json", str(strata_path),
                "--out-dir", str(c2_dir / "official"), "--with-clear", mode="scorer",
            ),
        )
    sc = read(c2_dir / "official/metrics_summary.json")["scores"]

    # GPU 1 live FPS/VRAM + causality on v_00HRwkvvjtQ_c011
    prof_seq = "v_00HRwkvvjtQ_c011"
    s73_dir = c2_dir / "seed73"
    s73_ths = cal_by_seed["73"]["locked_thresholds"]
    prof_dir = c2_dir / "gpu1_profile_c011"
    trunc_dir = c2_dir / "causality_c011"
    prof_summary = {}
    causality = {}
    for arm in SPORTS_ARMS:
        trunc_lim = 200 if arm in ("SP_V2_A0_PERSISTENT_SAM2", "SP_V2_A1_RULE_CTRL", "SP_V2_A2_M3_ZERO_SHOT_DANCE", "SP_V2_A2_M3_INDOMAIN") else 260
        base_args = [
            "s38_worker", "--physical-gpu", "1", "--img-root", str(img_val), "--det-root", str(SPORTS_DET_V45),
            "--arm", arm, "--seqs", prof_seq, "--v2-config-name", win_name, "--tau-det", str(tau_det), "--skip-existing",
        ]
        if arm == "SP_V2_A2_M3_ZERO_SHOT_DANCE":
            base_args += ["--amodal-ckpt", str(dance_v2_m3_ckpt)]
        elif arm not in ("SP_V2_A0_PERSISTENT_SAM2", "SP_V2_A1_RULE_CTRL"):
            base_args += ["--amodal-ckpt", str(s73_dir / "m3_train45.pt")]
        if arm in ("SP_V2_A3_KIN_LINK_CTRL", "SP_V2_A4_ST_IDC_LINK", "SP_V2_A5_ST_IDC_SPLIT_LINK"):
            base_args += ["--st-thresh", str(s73_ths[arm])]
        if arm in ("SP_V2_A4_ST_IDC_LINK", "SP_V2_A5_ST_IDC_SPLIT_LINK"):
            base_args += ["--st-idc-ckpt", str(s73_dir / "st_idc_train45.pt")]

        if not (prof_dir / "meta" / arm / f"{prof_seq}.json").exists():
            g.launch(next_guard_id(f"c2_prof_{arm.lower()}"), (1,), command(*base_args, "--out-dir", str(prof_dir), mode="sam"))
        if not (trunc_dir / "meta" / arm / f"{prof_seq}.json").exists():
            g.launch(next_guard_id(f"c2_causal_{arm.lower()}"), (1,), command(*base_args, "--out-dir", str(trunc_dir), "--max-frames", str(trunc_lim), mode="sam"))

        pmeta = read(prof_dir / "meta" / arm / f"{prof_seq}.json")
        prof_summary[arm] = dict(frames=pmeta["frames"], elapsed_seconds=pmeta["elapsed_seconds"], fps=pmeta["fps"], peak_vram_gib=pmeta["peak_vram_gib"])
        f200 = prefix_lines(prof_dir / "tracks" / arm / f"{prof_seq}.txt", 200)
        t200 = prefix_lines(trunc_dir / "tracks" / arm / f"{prof_seq}.txt", 200)
        diffs = sum(1 for a, b in zip(f200, t200) if a != b) + abs(len(f200) - len(t200))
        look = int(pmeta["telemetry"].get("max_lookahead_verified", 0))
        causality[arm] = dict(sequence=prof_seq, trunc_frames=trunc_lim, prefix_checked=200, full_rows_le_200=len(f200), trunc_rows_le_200=len(t200), exact_diffs=diffs, max_lookahead_verified=look, passed=(diffs == 0 and look <= 60))

    summary = {}
    for arm in SPORTS_ARMS:
        summary[arm] = {}
        for scope_key, path_fn in (
            ("overall", lambda c: sc[c]["COMBINED_SEQ"]),
            ("basketball", lambda c: sc[c]["strata"]["basketball"]),
            ("football", lambda c: sc[c]["strata"]["football"]),
            ("volleyball", lambda c: sc[c]["strata"]["volleyball"]),
        ):
            if arm in ("SP_V2_A0_PERSISTENT_SAM2", "SP_V2_A1_RULE_CTRL", "SP_V2_A2_M3_ZERO_SHOT_DANCE"):
                vals = [path_fn(arm)] * 3
            else:
                vals = [path_fn(f"{arm}_s{s}") for s in SEEDS]
            agg = {}
            for mk in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW"):
                arr = [float(v[mk]) for v in vals]
                agg[f"{mk}_mean"] = statistics.mean(arr)
                agg[f"{mk}_std"] = statistics.stdev(arr) if len(set(arr)) > 1 else 0.0
                agg[f"{mk}_by_seed"] = {str(s): float(v[mk]) for s, v in zip(SEEDS, vals)}
            summary[arm][scope_key] = agg

    causal_ok = all(v["passed"] for v in causality.values())
    sp_test_status = read(RUN / "stage_a0.json").get("sportsmot_test_status", "SPORTSMOT_TEST_NOT_LOCAL")
    out = dict(
        at=now(),
        status="PASS" if causal_ok else "CAUSALITY_FAIL",
        winner_v2=win_name,
        tau_det=tau_det,
        sportsmot_test_status=sp_test_status,
        calibration_by_seed=cal_by_seed,
        training=training_records,
        summary_3seed=summary,
        gpu1_profile_c011=prof_summary,
        causality_c011=causality,
        causal_ok=causal_ok,
        passed=causal_ok,
    )
    write(RUN / "stage_c2.json", out)
    print("S38 STAGE C2 (SPORTSMOT VAL45):", json.dumps({k: {sk: f"{v[sk]['HOTA_mean']:.3f}" for sk in ("overall", "basketball", "football", "volleyball")} for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
