#!/usr/bin/env python3
"""S37 Stage C1 (Pillar 2): D-FINE-X + persistent SAM 2.1 + M3 + ST-IDC 6-arm 3-seed on unseen DanceTrack val25."""

import json
from pathlib import Path
import statistics

import torch

from s37_amodal import AmodalRefinerMLP, train_amodal_model
from s37_common import ARMS, DANCE_ROOT, RUN, S26, SEEDS, command, freeze, guard, next_guard_id, now, read, split_sequences, write
from s37_engine import emit_arm_from_cache, write_mot_txt
from s37_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision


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


def run_parallel_s0(g, prefix: str, img_root: Path, det_root: Path, seqs: list[str], out_dir: Path, cache_dir: Path, tau_det: float, w_fn):
    shards = g.distribute(seqs, weight_fn=w_fn)
    jobs = []
    for card, sub in shards.items():
        rid = next_guard_id(f"{prefix}_g{card}")
        args = [
            "s37_worker", "--physical-gpu", str(card),
            "--img-root", str(img_root), "--det-root", str(det_root),
            "--arm", "A0_S0_PERSISTENT_SAM2", "--seqs", ",".join(sub),
            "--out-dir", str(out_dir), "--cache-dir", str(cache_dir),
            "--tau-det", str(tau_det), "--skip-existing",
        ]
        jobs.append((rid, (card,), command(*args, mode="sam"), None))
    g.parallel(jobs)


def main():
    g = guard()
    a1 = read(RUN / "stage_a1.json")
    if not a1.get("passed"):
        out = {"at": now(), "status": "SKIPPED_STAGE_A1_NEGATIVE_GATE", "passed": False}
        write(RUN / "stage_c1.json", out)
        print("S37 STAGE C1 SKIPPED: Stage A1 detector shootout failed gate.")
        return

    splits = split_sequences()
    train32 = splits["motion_train32"]
    dev8 = splits["motion_dev8"]
    train40 = splits["train40"]
    val25 = splits["val25"]
    img_train = DANCE_ROOT / "train"
    img_val = DANCE_ROOT / "val"

    w_train = lambda s: int(read(S26 / "detector_features/train" / s / "summary.json")["frames"])
    w_val = lambda s: int(read(S26 / "detector_features/val" / s / "summary.json")["frames"])

    det_dev8_cal = Path(a1["winner_dev8_cal_det"])
    det_t40 = Path(a1["winner_train40_det"])
    det_v25 = Path(a1["winner_val25_det"])

    c1_dir = RUN / "stage_c1"
    freeze("stage_c1", choices={"winner_det": a1["winner_name"], "seeds": list(SEEDS), "zero_val25_tuning": True})

    # 1. Calibrate tau_det in [0.40, 0.45, 0.50, 0.55] strictly on motion_dev8 (ZERO val25 peeking!)
    tau_grid = [0.40, 0.45, 0.50, 0.55]
    tau_cal_dir = c1_dir / "tau_det_dev8"
    tau_conds = []
    for td in tau_grid:
        cname = f"A0_td_{int(round(td * 100)):03d}"
        tau_conds.append(cname)
        td_out = tau_cal_dir / cname
        run_parallel_s0(g, f"c1_td{int(round(td*100))}", img_train, det_dev8_cal, dev8, td_out, tau_cal_dir / "cache" / cname, td, w_train)
        dst_arm = tau_cal_dir / "tracks" / cname
        dst_arm.mkdir(parents=True, exist_ok=True)
        for seq in dev8:
            dst = dst_arm / f"{seq}.txt"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(td_out / "tracks/A0_S0_PERSISTENT_SAM2" / f"{seq}.txt")

    if not (tau_cal_dir / "official/metrics_summary.json").exists():
        g.cpu(
            "c1_tau_det_dev8_score",
            command(
                "s37_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "train",
                "--tracker-root", str(tau_cal_dir / "tracks"), "--conditions", ",".join(tau_conds),
                "--seqs", ",".join(dev8), "--out-dir", str(tau_cal_dir / "official"), mode="scorer",
            ),
        )
    tau_scores = read(tau_cal_dir / "official/metrics_summary.json")["scores"]
    best_tau_name = max(tau_conds, key=lambda c: (tau_scores[c]["COMBINED_SEQ"]["HOTA"], tau_scores[c]["COMBINED_SEQ"]["AssA"]))
    best_tau_det = int(best_tau_name.split("_")[-1]) / 100.0

    # 2. Run persistent SAM 2.1 Large ONCE on train40 & unseen val25 with locked best_tau_det
    t40_cache = RUN / "cache/dfine_dance/train40"
    v25_cache = RUN / "cache/dfine_dance/val25"
    run_parallel_s0(g, "c1_s0_t40", img_train, det_t40, train40, c1_dir / "train40_s0", t40_cache, best_tau_det, w_train)
    run_parallel_s0(g, "c1_s0_v25", img_val, det_v25, val25, c1_dir / "val25_s0", v25_cache, best_tau_det, w_val)

    tr_root = c1_dir / "tracks"
    for arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL"):
        for seq in val25:
            write_mot_txt(emit_arm_from_cache(v25_cache / f"{seq}.npz", arm), tr_root / arm / f"{seq}.txt")

    # 3. 3-seed M3 (20 ep) & ST-IDC (24 ep) training (parallel across GPUs 1,2,3), dev8 calibration, & val25 evaluation
    kin_grid = [0.30, 0.35, 0.42, 0.50]
    a4_grid = [0.35, 0.40, 0.50, 0.60]
    a5_grid = [0.40, 0.45, 0.55, 0.65]

    eval_conds = ["A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL"]
    cal_by_seed = {}
    training_records = {}
    seed_gpu = {13: 1, 37: 2, 73: 3}

    # 3a. Fit M3 on motion_train32 & train40 for all 3 seeds, then launch st_idc_train32 in parallel across GPUs 1,2,3
    st32_jobs = []
    for seed in SEEDS:
        sdir = c1_dir / f"seed{seed}"
        m3_32_ckpt = sdir / "m3_train32.pt"
        m3_40_ckpt = sdir / "m3_train40.pt"
        if not m3_32_ckpt.exists():
            train_amodal_model(t40_cache, img_train, train32, m3_32_ckpt, sdir / "m3_train32_curve.csv", seed=seed, epochs=20, device="cpu")
        if not m3_40_ckpt.exists():
            train_amodal_model(t40_cache, img_train, train40, m3_40_ckpt, sdir / "m3_train40_curve.csv", seed=seed, epochs=20, device="cpu")
        st_32_ckpt = sdir / "st_idc_train32.pt"
        if not st_32_ckpt.exists():
            card = seed_gpu[seed]
            st32_jobs.append((
                next_guard_id(f"c1_st32_s{seed}_g{card}"),
                (card,),
                command(
                    "s37_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t40_cache), "--gt-root", str(img_train),
                    "--amodal-ckpt", str(m3_32_ckpt), "--train-split", "motion_train32",
                    "--out-ckpt", str(st_32_ckpt), "--curve-csv", str(sdir / "st_idc_train32_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st32_jobs:
        g.parallel(st32_jobs)

    # 3b. Calibrate ST-IDC strictly on motion_dev8 per seed, then launch st_idc_train40 in parallel across GPUs 1,2,3
    st40_jobs = []
    for seed in SEEDS:
        sdir = c1_dir / f"seed{seed}"
        m3_32_ckpt = sdir / "m3_train32.pt"
        m3_40_ckpt = sdir / "m3_train40.pt"
        st_32_ckpt = sdir / "st_idc_train32.pt"

        cal_tr = sdir / "dev8_cal/tracks"
        mlp_32 = _load_mlp(m3_32_ckpt)
        st_32 = _load_st(st_32_ckpt)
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
                f"c1_dev8_cal_s{seed}",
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
                next_guard_id(f"c1_st40_s{seed}_g{card}"),
                (card,),
                command(
                    "s37_st_idc",
                    "--physical-gpu", str(card), "--cache-dir", str(t40_cache), "--gt-root", str(img_train),
                    "--amodal-ckpt", str(m3_40_ckpt), "--train-split", "train40",
                    "--out-ckpt", str(st_40_ckpt), "--curve-csv", str(sdir / "st_idc_train40_curve.csv"),
                    "--epochs", "24", "--seed", str(seed), mode="sam",
                ),
                None,
            ))
    if st40_jobs:
        g.parallel(st40_jobs)

    # 3c. Materialize val25 tracks for all 3 seeds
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

    # 4. Authoritative CPU TrackEval + CLEAR on val25
    g.cpu(
        "c1_val25_3seed_score",
        command(
            "s37_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "val",
            "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
            "--seqs", ",".join(val25), "--out-dir", str(c1_dir / "official"), "--with-clear", mode="scorer",
        ),
    )
    sc = read(c1_dir / "official/metrics_summary.json")["scores"]

    # 5. Live GPU 1 dt0004 FPS/VRAM + 200f / 260f->200f causality checks for locked seed=73
    s73_dir = c1_dir / "seed73"
    s73_ths = cal_by_seed["73"]["locked_thresholds"]
    prof_dir = c1_dir / "gpu1_profile_0004"
    trunc_dir = c1_dir / "causality_0004"
    prof_summary = {}
    causality = {}
    for arm in ARMS:
        trunc_lim = 200 if arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL", "A2_S0_M3_ONLINE") else 260
        base_args = [
            "s37_worker", "--physical-gpu", "1", "--img-root", str(img_val), "--det-root", str(det_v25),
            "--arm", arm, "--seqs", "dancetrack0004", "--tau-det", str(best_tau_det), "--skip-existing",
        ]
        if arm not in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL"):
            base_args += ["--amodal-ckpt", str(s73_dir / "m3_train40.pt")]
        if arm in ("A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
            base_args += ["--st-thresh", str(s73_ths[arm])]
        if arm in ("A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
            base_args += ["--st-idc-ckpt", str(s73_dir / "st_idc_train40.pt")]

        if not (prof_dir / "meta" / arm / "dancetrack0004.json").exists():
            g.launch(next_guard_id(f"c1_prof_{arm.lower()}"), (1,), command(*base_args, "--out-dir", str(prof_dir), mode="sam"))
        if not (trunc_dir / "meta" / arm / "dancetrack0004.json").exists():
            g.launch(next_guard_id(f"c1_causal_{arm.lower()}"), (1,), command(*base_args, "--out-dir", str(trunc_dir), "--max-frames", str(trunc_lim), mode="sam"))

        pmeta = read(prof_dir / "meta" / arm / "dancetrack0004.json")
        prof_summary[arm] = dict(frames=pmeta["frames"], elapsed_seconds=pmeta["elapsed_seconds"], fps=pmeta["fps"], peak_vram_gib=pmeta["peak_vram_gib"])
        f200 = prefix_lines(prof_dir / "tracks" / arm / "dancetrack0004.txt", 200)
        t200 = prefix_lines(trunc_dir / "tracks" / arm / "dancetrack0004.txt", 200)
        diffs = sum(1 for a, b in zip(f200, t200) if a != b) + abs(len(f200) - len(t200))
        look = int(pmeta["telemetry"].get("max_lookahead_verified", 0))
        causality[arm] = dict(trunc_frames=trunc_lim, prefix_checked=200, full_rows_le_200=len(f200), trunc_rows_le_200=len(t200), exact_diffs=diffs, max_lookahead_verified=look, passed=(diffs == 0 and look <= 60))

    # 6. Aggregate 3-seed stats & Stage C1 promotion gate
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

    a0_m = summary["A0_S0_PERSISTENT_SAM2"]["HOTA_mean"]
    a1_m = summary["A1_S0_RULE_CTRL"]["HOTA_mean"]
    a2_m = summary["A2_S0_M3_ONLINE"]["HOTA_mean"]
    best_arm = max(("A2_S0_M3_ONLINE", "A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"), key=lambda a: summary[a]["HOTA_mean"])
    best_st_arm = max(("A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"), key=lambda a: (summary[a]["HOTA_mean"], summary[a]["AssA_mean"]))
    causal_ok = all(v["passed"] for v in causality.values())
    passed = (
        (a2_m - a0_m) >= 1.50
        and a2_m > a1_m
        and summary[best_arm]["HOTA_mean"] >= 70.50
        and causal_ok
    )

    out = dict(
        at=now(),
        status="PASS" if passed else "GATE_NOT_MET",
        scope="val25_unseen_dfine_3seed",
        winner_detector=a1["winner_name"],
        best_tau_det=best_tau_det,
        tau_det_dev8_scores={k: tau_scores[k]["COMBINED_SEQ"] for k in tau_conds},
        calibration_by_seed=cal_by_seed,
        training=training_records,
        summary_3seed=summary,
        gpu1_profile_dancetrack0004=prof_summary,
        causality_dancetrack0004=causality,
        gates=dict(
            a2_minus_a0_hota=a2_m - a0_m,
            a2_beats_a1=(a2_m > a1_m),
            best_arm=best_arm,
            best_hota=summary[best_arm]["HOTA_mean"],
            best_st_idc_arm=best_st_arm,
            causal_ok=causal_ok,
            passed=passed,
        ),
        passed=passed,
    )
    write(RUN / "stage_c1.json", out)
    print("S37 STAGE C1 (D-FINE VAL25 3-SEED):", json.dumps({k: {"HOTA": f"{v['HOTA_mean']:.3f}+/-{v['HOTA_std']:.3f}", "DetA": f"{v['DetA_mean']:.3f}", "AssA": f"{v['AssA_mean']:.3f}"} for k, v in summary.items()}, indent=2))
    print("S37 STAGE C1 GATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
