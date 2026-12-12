#!/usr/bin/env python3
"""S35 Stage B: Discrete calibration on train40[::8], Stage-B M3 fit on motion_train32, and 5-arm gate on motion_dev8."""

import json
from pathlib import Path

from s35_amodal import train_amodal_model
from s35_common import ARMS, RUN, S26, command, freeze, guard, next_guard_id, now, read, spec, split_sequences, write


def frame_weight_train(seq: str) -> int:
    return int(read(S26 / "detector_features/train" / seq / "summary.json")["frames"])


def run_parallel_arm(g, prefix: str, split: str, arm: str, seqs: list[str], out_dir: Path, cfg_dict: dict, amodal_ckpt: str = "", collect_amodal: bool = False):
    shards = g.distribute(seqs, weight_fn=frame_weight_train if split == "train" else None)
    cfg_json = json.dumps(cfg_dict) if cfg_dict else ""
    jobs = []
    for card, sub_seqs in shards.items():
        rid = next_guard_id(f"{prefix}_{arm.lower()}_g{card}")
        args = [
            "s35_worker",
            "--physical-gpu", str(card),
            "--split", split,
            "--arm", arm,
            "--seqs", ",".join(sub_seqs),
            "--out-dir", str(out_dir),
        ]
        if amodal_ckpt:
            args += ["--amodal-ckpt", amodal_ckpt]
        if cfg_json:
            args += ["--cfg-json", cfg_json]
        if collect_amodal:
            args += ["--collect-amodal"]
        jobs.append((rid, (card,), command(*args, mode="sam"), None))
    g.parallel(jobs)


def main():
    g = guard()
    proto = spec()
    splits = split_sequences()
    cal5 = splits["calibration5"]
    train40 = splits["train40"]
    train32 = splits["motion_train32"]
    dev8 = splits["motion_dev8"]

    # Double-check zero val25 overlap
    assert not (set(cal5) & set(splits["val25"]))
    assert not (set(train32) & set(dev8))

    freeze("stage_b", choices={"calibration_split": cal5, "amodal_train_split": "motion_train32", "gate_split": "motion_dev8"})

    cal_dir = RUN / "stage_b/calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step B1.1: S0 calibration on train40[::8] (3 discrete candidates)
    # ------------------------------------------------------------------
    s0_grid = {
        "S0_C0_td045_tn035": {"tau_det": 0.45, "tau_new": 0.35},
        "S0_C1_td055_tn035": {"tau_det": 0.55, "tau_new": 0.35},
        "S0_C2_td065_tn030": {"tau_det": 0.65, "tau_new": 0.30},
    }
    for cond, cdict in s0_grid.items():
        run_parallel_arm(g, f"cal_{cond.lower()}", "train", "S0_SAM2_NATIVE_BASE", cal5, cal_dir / cond, cdict)
        # Symlink or materialize under flat tracker root
        flat = cal_dir / "s0_trackers" / cond
        flat.mkdir(parents=True, exist_ok=True)
        for seq in cal5:
            dst = flat / f"{seq}.txt"
            if dst.exists():
                dst.unlink()
            dst.symlink_to(cal_dir / cond / "tracks/S0_SAM2_NATIVE_BASE" / f"{seq}.txt")

    g.cpu(
        "stage_b_cal_s0_score",
        command(
            "s35_score",
            "--tracker-root", str(cal_dir / "s0_trackers"),
            "--conditions", ",".join(sorted(s0_grid)),
            "--seqs", ",".join(cal5),
            "--gt-split", "train",
            "--out-dir", str(cal_dir / "s0_official"),
            mode="scorer",
        ),
    )
    s0_scores = read(cal_dir / "s0_official/metrics_summary.json")["scores"]
    best_s0_key = max(sorted(s0_grid), key=lambda k: (s0_scores[k]["COMBINED_SEQ"]["HOTA"], s0_scores[k]["COMBINED_SEQ"]["AssA"]))
    locked_base = dict(s0_grid[best_s0_key])

    # ------------------------------------------------------------------
    # Step B1.2: S1 calibration on train40[::8] (3 discrete candidates)
    # ------------------------------------------------------------------
    s1_grid = {
        "S1_C0_nu055_r065": {**locked_base, "theta_nu": 0.55, "tau_reid": 0.65},
        "S1_C1_nu065_r072": {**locked_base, "theta_nu": 0.65, "tau_reid": 0.72},
        "S1_C2_nu072_r078": {**locked_base, "theta_nu": 0.72, "tau_reid": 0.78},
    }
    for cond, cdict in s1_grid.items():
        run_parallel_arm(g, f"cal_{cond.lower()}", "train", "S1_CA_MEM_ONLINE", cal5, cal_dir / cond, cdict)
        flat = cal_dir / "s1_trackers" / cond
        flat.mkdir(parents=True, exist_ok=True)
        for seq in cal5:
            dst = flat / f"{seq}.txt"
            if dst.exists():
                dst.unlink()
            dst.symlink_to(cal_dir / cond / "tracks/S1_CA_MEM_ONLINE" / f"{seq}.txt")

    g.cpu(
        "stage_b_cal_s1_score",
        command(
            "s35_score",
            "--tracker-root", str(cal_dir / "s1_trackers"),
            "--conditions", ",".join(sorted(s1_grid)),
            "--seqs", ",".join(cal5),
            "--gt-split", "train",
            "--out-dir", str(cal_dir / "s1_official"),
            mode="scorer",
        ),
    )
    s1_scores = read(cal_dir / "s1_official/metrics_summary.json")["scores"]
    best_s1_key = max(sorted(s1_grid), key=lambda k: (s1_scores[k]["COMBINED_SEQ"]["HOTA"], s1_scores[k]["COMBINED_SEQ"]["AssA"]))
    locked_m1 = dict(s1_grid[best_s1_key])

    # ------------------------------------------------------------------
    # Step B1.3: S2 calibration on train40[::8] (3 discrete candidates)
    # ------------------------------------------------------------------
    s2_grid = {
        "S2_C0_d08": {**locked_m1, "alpha_f": 0.25, "alpha_b": 0.35, "alpha_a": 0.30, "alpha_m": 0.10, "delta_bi": 0.08},
        "S2_C1_d10": {**locked_m1, "alpha_f": 0.20, "alpha_b": 0.40, "alpha_a": 0.30, "alpha_m": 0.10, "delta_bi": 0.10},
        "S2_C2_d12": {**locked_m1, "alpha_f": 0.30, "alpha_b": 0.30, "alpha_a": 0.30, "alpha_m": 0.10, "delta_bi": 0.12},
    }
    for cond, cdict in s2_grid.items():
        run_parallel_arm(g, f"cal_{cond.lower()}", "train", "S2_CA_BI_ISLAND", cal5, cal_dir / cond, cdict)
        flat = cal_dir / "s2_trackers" / cond
        flat.mkdir(parents=True, exist_ok=True)
        for seq in cal5:
            dst = flat / f"{seq}.txt"
            if dst.exists():
                dst.unlink()
            dst.symlink_to(cal_dir / cond / "tracks/S2_CA_BI_ISLAND" / f"{seq}.txt")

    g.cpu(
        "stage_b_cal_s2_score",
        command(
            "s35_score",
            "--tracker-root", str(cal_dir / "s2_trackers"),
            "--conditions", ",".join(sorted(s2_grid)),
            "--seqs", ",".join(cal5),
            "--gt-split", "train",
            "--out-dir", str(cal_dir / "s2_official"),
            mode="scorer",
        ),
    )
    s2_scores = read(cal_dir / "s2_official/metrics_summary.json")["scores"]
    best_s2_key = max(sorted(s2_grid), key=lambda k: (s2_scores[k]["COMBINED_SEQ"]["HOTA"], s2_scores[k]["COMBINED_SEQ"]["AssA"]))
    locked_m2 = dict(s2_grid[best_s2_key])

    cal_lock = dict(
        at=now(),
        calibration_seqs=cal5,
        s0_candidates={k: s0_scores[k]["COMBINED_SEQ"] for k in sorted(s0_grid)},
        s1_candidates={k: s1_scores[k]["COMBINED_SEQ"] for k in sorted(s1_grid)},
        s2_candidates={k: s2_scores[k]["COMBINED_SEQ"] for k in sorted(s2_grid)},
        chosen_s0=best_s0_key,
        chosen_s1=best_s1_key,
        chosen_s2=best_s2_key,
        locked_base=locked_base,
        locked_m1=locked_m1,
        locked_m2=locked_m2,
    )
    write(RUN / "calibration_lock.json", cal_lock)

    # ------------------------------------------------------------------
    # Step B2: Collect S2 telemetry across train40 & train Stage-B M3 on motion_train32
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Step B3: Evaluate all 5 arms on motion_dev8 & enforce Stage B Gate
    # ------------------------------------------------------------------
    arm_cfgs = {
        "S0_SAM2_NATIVE_BASE": (locked_base, ""),
        "S1_CA_MEM_ONLINE": (locked_m1, ""),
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
            "s35_score",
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
        calibration_chosen={"s0": best_s0_key, "s1": best_s1_key, "s2": best_s2_key},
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
    print("STAGE B SUMMARY:", json.dumps(stage_b_summary, indent=2))
    if not passed:
        raise RuntimeError(f"Stage B gate FAILED: best={best_arm} HOTA={best_m['HOTA']:.3f}, dH={dh:.3f}, dA={da:.3f}")


if __name__ == "__main__":
    main()
