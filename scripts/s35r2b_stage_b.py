#!/usr/bin/env python3
"""S35-rev2b Stage B: Zero-overlap cal6 discrete calibration, motion_train32 M3 fit, & 6-arm motion_dev8 gate."""

import json
from pathlib import Path

from s35r2b_amodal import train_amodal_model
from s35r2b_common import ARMS, RUN, S26, command, freeze, guard, next_guard_id, now, read, spec, split_sequences, write


def frame_weight_train(seq: str) -> int:
    return int(read(S26 / "detector_features/train" / seq / "summary.json")["frames"])


def run_parallel_arm(
    g,
    prefix: str,
    split: str,
    arm: str,
    seqs: list[str],
    out_dir: Path,
    cfg_dict: dict,
    amodal_ckpt: str = "",
    collect_amodal: bool = False,
):
    shards = g.distribute(seqs, weight_fn=frame_weight_train if split == "train" else None)
    cfg_json = json.dumps(cfg_dict) if cfg_dict else ""
    jobs = []
    for card, sub_seqs in shards.items():
        rid = next_guard_id(f"{prefix}_{arm.lower()}_g{card}")
        args = [
            "s35r2b_worker",
            "--physical-gpu", str(card),
            "--split", split,
            "--arm", arm,
            "--seqs", ",".join(sub_seqs),
            "--out-dir", str(out_dir),
            "--skip-existing",
        ]
        if amodal_ckpt:
            args += ["--amodal-ckpt", amodal_ckpt]
        if cfg_json:
            args += ["--cfg-json", cfg_json]
        if collect_amodal:
            args += ["--collect-amodal"]
        jobs.append((rid, (card,), command(*args, mode="sam"), None))
    g.parallel(jobs)


def run_cal_grid(g, cal_dir: Path, name: str, arm: str, seqs: list[str], grid: dict[str, dict]) -> tuple[str, dict, dict]:
    flat_root = cal_dir / f"{name}_trackers"
    for cond, cdict in grid.items():
        run_parallel_arm(g, f"cal_{cond.lower()}", "train", arm, seqs, cal_dir / cond, cdict)
        flat = flat_root / cond
        flat.mkdir(parents=True, exist_ok=True)
        for seq in seqs:
            dst = flat / f"{seq}.txt"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(cal_dir / cond / "tracks" / arm / f"{seq}.txt")

    g.cpu(
        f"stage_b_cal_{name}_score",
        command(
            "s35r2b_score",
            "--tracker-root", str(flat_root),
            "--conditions", ",".join(sorted(grid)),
            "--seqs", ",".join(seqs),
            "--gt-split", "train",
            "--out-dir", str(cal_dir / f"{name}_official"),
            mode="scorer",
        ),
    )
    scores = read(cal_dir / f"{name}_official/metrics_summary.json")["scores"]
    best_k = max(sorted(grid), key=lambda k: (scores[k]["COMBINED_SEQ"]["HOTA"], scores[k]["COMBINED_SEQ"]["AssA"]))
    return best_k, {k: scores[k]["COMBINED_SEQ"] for k in sorted(grid)}, dict(grid[best_k])


def main():
    g = guard()
    proto = spec()
    splits = split_sequences()
    cal6 = splits["cal6"]
    train40 = splits["train40"]
    train32 = splits["motion_train32"]
    dev8 = splits["motion_dev8"]

    assert not (set(cal6) & set(dev8))
    assert not (set(cal6) & set(splits["val25"]))
    assert not (set(train32) & set(dev8))
    assert read(RUN / "stage_a1.json").get("passed"), "Stage A1 gate must PASS before Stage B."

    freeze("stage_b", choices={"calibration_split": cal6, "amodal_train_split": "motion_train32", "gate_split": "motion_dev8"})

    cal_dir = RUN / "stage_b/calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zero-overlap cal6 calibration
    s0_grid = {
        f"S0_td{int(td*100):03d}_tn{int(tn*100):03d}": {"tau_det": td, "tau_new": tn}
        for td in (0.40, 0.50, 0.60)
        for tn in (0.30, 0.35)
    }
    best_s0_k, s0_cand, locked_base = run_cal_grid(g, cal_dir, "s0", "S0_SAM2_NATIVE_BASE", cal6, s0_grid)

    s1_grid = {
        f"S1_nu{int(nu*100):03d}_r{int(tr*100):03d}": {**locked_base, "theta_nu": nu, "tau_reid": tr}
        for nu in (0.55, 0.65)
        for tr in (0.55, 0.62, 0.70)
    }
    best_s1_k, s1_cand, locked_m1 = run_cal_grid(g, cal_dir, "s1", "S1_CA_MEM_ONLINE", cal6, s1_grid)

    s2_grid_swap = {
        f"S2_ds{int(ds*100):03d}_st052": {**locked_m1, "delta_swap": ds, "tau_stitch": 0.52}
        for ds in (0.05, 0.08, 0.12)
    }
    best_s2a_k, s2a_cand, locked_m2_a = run_cal_grid(g, cal_dir, "s2_swap", "S2_CA_BI_ISLAND", cal6, s2_grid_swap)

    s2_grid_stitch = {
        f"S2_ds{int(locked_m2_a['delta_swap']*100):03d}_st{int(st*100):03d}": {**locked_m2_a, "tau_stitch": st}
        for st in (0.45, 0.52, 0.60)
    }
    best_s2_k, s2b_cand, locked_m2 = run_cal_grid(g, cal_dir, "s2_stitch", "S2_CA_BI_ISLAND", cal6, s2_grid_stitch)

    cal_lock = dict(
        at=now(),
        calibration_seqs=cal6,
        s0_candidates=s0_cand,
        s1_candidates=s1_cand,
        s2_swap_candidates=s2a_cand,
        s2_stitch_candidates=s2b_cand,
        chosen_s0=best_s0_k,
        chosen_s1=best_s1_k,
        chosen_s2=best_s2_k,
        locked_base=locked_base,
        locked_m1=locked_m1,
        locked_m2=locked_m2,
    )
    write(RUN / "calibration_lock.json", cal_lock)

    # 2. Extract S2 telemetry on train40 & train Stage-B M3 MLP strictly on motion_train32
    t40_dir = RUN / "train40_amodal_extract"
    run_parallel_arm(g, "b_t40_s2", "train", "S2_CA_BI_ISLAND", train40, t40_dir, locked_m2, collect_amodal=True)

    b_dir = RUN / "stage_b/dev8"
    b_ckpt = RUN / "stage_b/m3_train32.pt"
    b_curve = RUN / "stage_b/m3_train32_curve.csv"
    m3_b_summary = train_amodal_model(
        telemetry_dir=t40_dir / "amodal_samples",
        train_seqs=train32,
        out_ckpt=b_ckpt,
        curve_csv=b_curve,
        seed=73,
        epochs=16,
        device="cpu",
    )

    # 3. Evaluate all 6 symmetric arms on motion_dev8 (S1_M3_ONLINE & S3_CA_BI_AMODAL share b_ckpt)
    arm_cfgs = {
        "S0_SAM2_NATIVE_BASE": (locked_base, ""),
        "S1_CA_MEM_ONLINE": (locked_m1, ""),
        "S1_M3_ONLINE": (locked_m1, str(b_ckpt)),
        "S2_CA_BI_ISLAND": (locked_m2, ""),
        "S3_RULE_CTRL": (locked_m2, ""),
        "S3_CA_BI_AMODAL": (locked_m2, str(b_ckpt)),
    }
    for arm in ARMS:
        cdict, ackpt = arm_cfgs[arm]
        run_parallel_arm(g, "b_dev8", "train", arm, dev8, b_dir, cdict, amodal_ckpt=ackpt)

    g.cpu(
        "stage_b_dev8_score",
        command(
            "s35r2b_score",
            "--tracker-root", str(b_dir / "tracks"),
            "--conditions", ",".join(ARMS),
            "--seqs", ",".join(dev8),
            "--gt-split", "train",
            "--out-dir", str(b_dir / "official"),
            "--with-clear",
            mode="scorer",
        ),
    )
    dev_scores = read(b_dir / "official/metrics_summary.json")
    s0_m = dev_scores["scores"]["S0_SAM2_NATIVE_BASE"]["COMBINED_SEQ"]
    best_arm = max(ARMS, key=lambda a: dev_scores["scores"][a]["COMBINED_SEQ"]["HOTA"])
    best_m = dev_scores["scores"][best_arm]["COMBINED_SEQ"]

    gate = proto["gates"]["stage_b_motion_dev8"]
    dh = float(best_m["HOTA"] - s0_m["HOTA"])
    da = float(best_m["AssA"] - s0_m["AssA"])
    passed = (
        float(best_m["HOTA"]) >= float(gate["best_arm_min_hota"])
        and (dh >= float(gate["min_delta_over_s0_hota"]) or da >= float(gate["or_min_delta_over_s0_assa"]))
    )

    stage_b_summary = dict(
        at=now(),
        scope="motion_dev8",
        calibration_chosen={"s0": best_s0_k, "s1": best_s1_k, "s2": best_s2_k},
        m3_train32=m3_b_summary,
        gate=gate,
        best_arm=best_arm,
        delta_hota_vs_s0=dh,
        delta_assa_vs_s0=da,
        passed=passed,
        combined={a: dev_scores["scores"][a]["COMBINED_SEQ"] for a in ARMS},
        clear_overlap=dev_scores["clear_overlap"],
    )
    write(RUN / "stage_b.json", stage_b_summary)
    print("STAGE B SUMMARY:", json.dumps(stage_b_summary["combined"], indent=2))
    if not passed:
        raise RuntimeError(f"Stage B gate FAILED: best={best_arm} HOTA={best_m['HOTA']:.3f}, dH={dh:.3f}, dA={da:.3f}")


if __name__ == "__main__":
    main()
