#!/usr/bin/env python3
"""S37 Stage C2 (Pillar 3): SportsMOT val45 7-arm 3-seed cross-benchmark evaluation (Basketball/Football/Volleyball)."""

import json
from pathlib import Path
import statistics

import torch

from s37_amodal import AmodalRefinerMLP, train_amodal_model
from s37_common import DFINE_WEIGHTS, GPU, RUN, S36_V1, SEEDS, SPORTS_ARMS, SPORTS_ROOT, command, freeze, guard, next_guard_id, now, read, split_sequences, write
from s37_engine import emit_arm_from_cache, write_mot_txt
from s37_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s37_stage_a1 import run_parallel_dfine_infer
from s37_stage_c1 import prefix_lines, run_parallel_s0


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
    assert read(RUN / "stage_a0.json").get("status") == "PASS", "Stage A0 must PASS before Stage C2."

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
    freeze("stage_c2", choices={"sports_train": len(sp_train45), "sports_val": len(sp_val45), "seeds": list(SEEDS), "zero_external_mot": True})

    # 1. Clean SportsMOT-only D-FINE-X fine-tuning from Objects365+COCO init (ZERO external MOT datasets!)
    # 1a. Internal 40-seq model for 5-seq holdout calibration (640x640, 6 ep, stride=2)
    dfine_cal40 = RUN / "models/dfine/sp_dfine_cal40_640"
    if not (dfine_cal40 / "model.safetensors").exists():
        g.launch(
            next_guard_id("c2_dfine_cal40_ft"),
            GPU,
            command(
                "s37_dfine_train",
                "--init-dir", str(DFINE_WEIGHTS), "--img-root", str(img_train), "--gt-root", str(img_train),
                "--seqs", ",".join(sp_cal40), "--out-dir", str(dfine_cal40),
                "--curve-csv", str(dfine_cal40 / "curve.csv"), "--summary-json", str(dfine_cal40 / "train_summary.json"),
                "--resolution", "640", "--epochs", "6", "--stride", "2", "--batch-size", "4", "--grad-accum", "1", "--seed", "73",
                mode="dfine",
            ),
        )
    det_hold5 = RUN / "dfine_det/sports_holdout5_cal"
    run_parallel_dfine_infer(g, "c2_inf_h5", dfine_cal40, img_train, sp_hold5, det_hold5, 640, w_train)

    h5_eval = c2_dir / "eval_holdout5_deta"
    if not (h5_eval / "detector_static_eval.json").exists():
        g.cpu(
            "c2_hold5_static_deta",
            command(
                "s37_score", "--mode", "detector", "--gt-root", str(img_train),
                "--det-root", str(det_hold5), "--seqs", ",".join(sp_hold5), "--out-dir", str(h5_eval), mode="scorer",
            ),
        )
    h5_deta = float(read(h5_eval / "detector_static_eval.json")["best_static_DetA"])
    assert h5_deta >= 72.0, f"SportsMOT 5-seq holdout static DetA below 72.0: {h5_deta}"

    # Calibrate tau_det strictly on 5-seq SportsMOT holdout (ZERO val45 peeking!)
    tau_grid = [0.40, 0.45, 0.50, 0.55]
    tau_dir = c2_dir / "tau_det_holdout5"
    tau_conds = []
    for td in tau_grid:
        cn = f"SP_A0_td_{int(round(td * 100)):03d}"
        tau_conds.append(cn)
        td_out = tau_dir / cn
        run_parallel_s0(g, f"c2_td{int(round(td*100))}", img_train, det_hold5, sp_hold5, td_out, tau_dir / "cache" / cn, td, w_train)
        dst_arm = tau_dir / "tracks" / cn
        dst_arm.mkdir(parents=True, exist_ok=True)
        for seq in sp_hold5:
            dst = dst_arm / f"{seq}.txt"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(td_out / "tracks/A0_S0_PERSISTENT_SAM2" / f"{seq}.txt")
    if not (tau_dir / "official/metrics_summary.json").exists():
        g.cpu(
            "c2_tau_hold5_score",
            command(
                "s37_score", "--mode", "tracker", "--dataset", "sportsmot", "--gt-split", "train",
                "--tracker-root", str(tau_dir / "tracks"), "--conditions", ",".join(tau_conds),
                "--seqs", ",".join(sp_hold5), "--out-dir", str(tau_dir / "official"), mode="scorer",
            ),
        )
    tau_scores = read(tau_dir / "official/metrics_summary.json")["scores"]
    best_tau_name = max(tau_conds, key=lambda c: (tau_scores[c]["COMBINED_SEQ"]["HOTA"], tau_scores[c]["COMBINED_SEQ"]["AssA"]))
    best_tau_det = int(best_tau_name.split("_")[-1]) / 100.0

    # 1b. Final SportsMOT train45 D-FINE-X fine-tuning (Objects365+COCO init, zero val45/DanceTrack!)
    dfine_t45 = RUN / "models/dfine/sp_dfine_train45_640"
    if not (dfine_t45 / "model.safetensors").exists():
        g.launch(
            next_guard_id("c2_dfine_t45_ft"),
            GPU,
            command(
                "s37_dfine_train",
                "--init-dir", str(DFINE_WEIGHTS), "--img-root", str(img_train), "--gt-root", str(img_train),
                "--seqs", ",".join(sp_train45), "--out-dir", str(dfine_t45),
                "--curve-csv", str(dfine_t45 / "curve.csv"), "--summary-json", str(dfine_t45 / "train_summary.json"),
                "--resolution", "640", "--epochs", "6", "--stride", "2", "--batch-size", "4", "--grad-accum", "1", "--seed", "73",
                mode="dfine",
            ),
        )
    det_t45 = RUN / "dfine_det/sports_train45"
    det_v45 = RUN / "dfine_det/sports_val45"
    run_parallel_dfine_infer(g, "c2_inf_t45", dfine_t45, img_train, sp_train45, det_t45, 640, w_train)
    run_parallel_dfine_infer(g, "c2_inf_v45", dfine_t45, img_val, sp_val45, det_v45, 640, w_val)

    # 2. Persistent SAM 2.1 Large caching ONCE on SportsMOT train45 & val45
    t45_cache = RUN / "cache/sportsmot/train45"
    v45_cache = RUN / "cache/sportsmot/val45"
    run_parallel_s0(g, "c2_s0_t45", img_train, det_t45, sp_train45, c2_dir / "train45_s0", t45_cache, best_tau_det, w_train)
    run_parallel_s0(g, "c2_s0_v45", img_val, det_v45, sp_val45, c2_dir / "val45_s0", v45_cache, best_tau_det, w_val)

    tr_root = c2_dir / "tracks"
    dance_m3_ckpt = S36_V1 / "models/m3/m3_train40.pt"
    for seq in sp_val45:
        cnpz = v45_cache / f"{seq}.npz"
        write_mot_txt(emit_arm_from_cache(cnpz, "A0_S0_PERSISTENT_SAM2"), tr_root / "SP_A0_PERSISTENT_SAM2" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "A1_S0_RULE_CTRL"), tr_root / "SP_A1_RULE_CTRL" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "A2_S0_M3_ONLINE", amodal_ckpt=str(dance_m3_ckpt)), tr_root / "SP_A2_M3_ZERO_SHOT_DANCE" / f"{seq}.txt")

    # 3. 3-seed in-domain SportsMOT M3 (20 ep) & ST-IDC (24 ep) training (parallel across GPUs 1,2,3), 5-seq holdout cal, & val45 materialization
    kin_grid = [0.30, 0.35, 0.42, 0.50]
    a4_grid = [0.35, 0.40, 0.50, 0.60]
    a5_grid = [0.40, 0.45, 0.55, 0.65]
    eval_conds = ["SP_A0_PERSISTENT_SAM2", "SP_A1_RULE_CTRL", "SP_A2_M3_ZERO_SHOT_DANCE"]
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
                    "s37_st_idc",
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
        m3_45_ckpt = sdir / "m3_train45.pt"
        st_40_ckpt = sdir / "st_idc_cal40.pt"

        # Calibrate strictly on 5-seq SportsMOT holdout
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
                    "s37_score", "--mode", "tracker", "--dataset", "sportsmot", "--gt-split", "train",
                    "--tracker-root", str(cal_tr), "--conditions", ",".join(cands),
                    "--seqs", ",".join(sp_hold5), "--out-dir", str(sdir / "hold5_cal/official"), mode="scorer",
                ),
            )
        cs = read(sdir / "hold5_cal/official/metrics_summary.json")["scores"]
        best_a3 = max([f"A3_kin_{int(round(th * 100)):03d}" for th in kin_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a4 = max([f"A4_link_{int(round(th * 100)):03d}" for th in a4_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        best_a5 = max([f"A5_split_{int(round(th * 100)):03d}" for th in a5_grid], key=lambda c: (cs[c]["COMBINED_SEQ"]["HOTA"], cs[c]["COMBINED_SEQ"]["AssA"]))
        ths = {
            "SP_A3_KIN_LINK_CTRL": int(best_a3.split("_")[-1]) / 100.0,
            "SP_A4_ST_IDC_LINK": int(best_a4.split("_")[-1]) / 100.0,
            "SP_A5_ST_IDC_SPLIT_LINK": int(best_a5.split("_")[-1]) / 100.0,
            "a5_split_miou": 0.55,
            "a5_split_nu": 0.45,
            "a5_min_run": 2,
        }
        cal_by_seed[str(seed)] = {"chosen": {"A3": best_a3, "A4": best_a4, "A5": best_a5}, "locked_thresholds": ths}

        st_45_ckpt = sdir / "st_idc_train45.pt"
        if not st_45_ckpt.exists():
            card = seed_gpu[seed]
            st45_jobs.append((
                next_guard_id(f"c2_st45_s{seed}_g{card}"),
                (card,),
                command(
                    "s37_st_idc",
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
        for arm in ("SP_A2_M3_INDOMAIN", "SP_A3_KIN_LINK_CTRL", "SP_A4_ST_IDC_LINK", "SP_A5_ST_IDC_SPLIT_LINK"):
            eval_conds.append(f"{arm}_s{seed}")
        for seq in sp_val45:
            cnpz = v45_cache / f"{seq}.npz"
            write_mot_txt(emit_arm_from_cache(cnpz, "A2_S0_M3_ONLINE", amodal_ckpt=str(m3_45_ckpt)), tr_root / f"SP_A2_M3_INDOMAIN_s{seed}" / f"{seq}.txt")
            trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_45)
            r3, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["SP_A3_KIN_LINK_CTRL"]))
            write_mot_txt(r3, tr_root / f"SP_A3_KIN_LINK_CTRL_s{seed}" / f"{seq}.txt")
            r4, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths["SP_A4_ST_IDC_LINK"]), st_idc_model=st_45)
            write_mot_txt(r4, tr_root / f"SP_A4_ST_IDC_LINK_s{seed}" / f"{seq}.txt")
            spl, _ = split_tracklets_on_severe_collision(trs)
            r5, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=float(ths["SP_A5_ST_IDC_SPLIT_LINK"]), st_idc_model=st_45)
            write_mot_txt(r5, tr_root / f"SP_A5_ST_IDC_SPLIT_LINK_s{seed}" / f"{seq}.txt")

    # 4. Official CPU TrackEval + CLEAR on SportsMOT val45 across Overall + 3 sport strata
    strata_path = c2_dir / "sports_val_strata.json"
    write(strata_path, sp_strata)
    g.cpu(
        "c2_val45_7arm_3seed_score",
        command(
            "s37_score", "--mode", "tracker", "--dataset", "sportsmot", "--gt-split", "val",
            "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
            "--seqs", ",".join(sp_val45), "--strata-json", str(strata_path),
            "--out-dir", str(c2_dir / "official"), "--with-clear", mode="scorer",
        ),
    )
    sc = read(c2_dir / "official/metrics_summary.json")["scores"]

    # 5. Live GPU 1 FPS/VRAM + 200f / 260f->200f causality on v_00HRwkvvjtQ_c011 (locked seed=73)
    prof_seq = "v_00HRwkvvjtQ_c011"
    s73_dir = c2_dir / "seed73"
    s73_ths = cal_by_seed["73"]["locked_thresholds"]
    prof_dir = c2_dir / "gpu1_profile_c011"
    trunc_dir = c2_dir / "causality_c011"
    prof_summary = {}
    causality = {}
    for arm in SPORTS_ARMS:
        trunc_lim = 200 if arm in ("SP_A0_PERSISTENT_SAM2", "SP_A1_RULE_CTRL", "SP_A2_M3_ZERO_SHOT_DANCE", "SP_A2_M3_INDOMAIN") else 260
        base_args = [
            "s37_worker", "--physical-gpu", "1", "--img-root", str(img_val), "--det-root", str(det_v45),
            "--arm", arm, "--seqs", prof_seq, "--tau-det", str(best_tau_det), "--skip-existing",
        ]
        if arm == "SP_A2_M3_ZERO_SHOT_DANCE":
            base_args += ["--amodal-ckpt", str(dance_m3_ckpt)]
        elif arm not in ("SP_A0_PERSISTENT_SAM2", "SP_A1_RULE_CTRL"):
            base_args += ["--amodal-ckpt", str(s73_dir / "m3_train45.pt")]
        if arm in ("SP_A3_KIN_LINK_CTRL", "SP_A4_ST_IDC_LINK", "SP_A5_ST_IDC_SPLIT_LINK"):
            base_args += ["--st-thresh", str(s73_ths[arm])]
        if arm in ("SP_A4_ST_IDC_LINK", "SP_A5_ST_IDC_SPLIT_LINK"):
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

    # 6. Build 3-seed x 4-scope summary (overall + basketball + football + volleyball)
    summary = {}
    for arm in SPORTS_ARMS:
        summary[arm] = {}
        for scope_key, path_fn in (
            ("overall", lambda c: sc[c]["COMBINED_SEQ"]),
            ("basketball", lambda c: sc[c]["strata"]["basketball"]),
            ("football", lambda c: sc[c]["strata"]["football"]),
            ("volleyball", lambda c: sc[c]["strata"]["volleyball"]),
        ):
            if arm in ("SP_A0_PERSISTENT_SAM2", "SP_A1_RULE_CTRL", "SP_A2_M3_ZERO_SHOT_DANCE"):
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

    a0_ov = summary["SP_A0_PERSISTENT_SAM2"]["overall"]["HOTA_mean"]
    a1_ov = summary["SP_A1_RULE_CTRL"]["overall"]["HOTA_mean"]
    a2_ind = summary["SP_A2_M3_INDOMAIN"]["overall"]["HOTA_by_seed"]
    a0_vb = summary["SP_A0_PERSISTENT_SAM2"]["volleyball"]["HOTA_mean"]
    a2_vb = summary["SP_A2_M3_INDOMAIN"]["volleyball"]["HOTA_mean"]
    zs_ov = summary["SP_A2_M3_ZERO_SHOT_DANCE"]["overall"]["HOTA_mean"]
    wins_3 = sum(1 for s in SEEDS if a2_ind[str(s)] > a0_ov)
    causal_ok = all(v["passed"] for v in causality.values())
    passed = (
        wins_3 == 3
        and summary["SP_A2_M3_INDOMAIN"]["overall"]["HOTA_mean"] > a1_ov
        and a2_vb > a0_vb
        and causal_ok
    )

    out = dict(
        at=now(),
        status="PASS" if passed else "GATE_NOT_MET",
        scope="sportsmot_val45_unseen",
        holdout5_static_DetA=h5_deta,
        best_tau_det=best_tau_det,
        tau_det_hold5_scores={k: tau_scores[k]["COMBINED_SEQ"] for k in tau_conds},
        calibration_by_seed=cal_by_seed,
        training=training_records,
        summary_3seed=summary,
        gpu1_profile_c011=prof_summary,
        causality_c011=causality,
        gates=dict(
            indomain_a2_wins_over_a0_seeds=wins_3,
            overall_a2_indomain_minus_a0=summary["SP_A2_M3_INDOMAIN"]["overall"]["HOTA_mean"] - a0_ov,
            volleyball_a2_indomain_minus_a0=a2_vb - a0_vb,
            zero_shot_dance_m3_minus_a0=zs_ov - a0_ov,
            causal_ok=causal_ok,
            passed=passed,
        ),
        passed=passed,
    )
    write(RUN / "stage_c2.json", out)
    print("S37 STAGE C2 (SPORTSMOT VAL45):", json.dumps({k: {sc_k: f"{v[sc_k]['HOTA_mean']:.3f}" for sc_k in ("overall", "basketball", "football", "volleyball")} for k, v in summary.items()}, indent=2))
    print("S37 STAGE C2 GATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
