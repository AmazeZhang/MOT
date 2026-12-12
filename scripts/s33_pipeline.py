"""Immutable S33 Stage A0 -> A1 -> B -> C -> D -> E pipeline controller (runs inside tmux session s33)."""

import os
from pathlib import Path
import shutil
import time
import traceback

from s33_common import (
    FDTA_PY,
    GPU,
    MOT,
    PROTOCOL,
    ROOT,
    RUN,
    S26,
    SCORER,
    command,
    freeze,
    guard,
    now,
    read,
    spec,
    write,
)
from s33_report import score_official_trackeval


def _run_cpu(label, argv):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    import subprocess

    log = RUN / f"{label}.log"
    with log.open("wb") as out:
        subprocess.run(argv, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=True)


def _gid(base_id: str) -> str:
    """Return an immutable unused guard run_id, preserving any prior failed attempts."""
    if not (RUN / "guards" / base_id).exists():
        return base_id
    for k in range(1, 12):
        cand = f"{base_id}_r{k}"
        if not (RUN / "guards" / cand).exists():
            return cand
    raise RuntimeError(f"Exceeded repair attempts for {base_id}")


def run_stage_a0(g):
    if (RUN / "stage_a0.json").is_file() and read(RUN / "stage_a0.json").get("status") == "PASS":
        return
    write(RUN / "status.json", dict(stage="A0_PREFLIGHT", at=now()))
    _run_cpu("stage_a0_preflight", command("s33_preflight", mode="mot"))
    # Single-GPU inspect & model-build warmup so any torchvision ResNet50 weights cache cleanly before 6-GPU fan-out.
    g.launch(_gid("s33_a0_fdta_inspect"), (1,), command("s33_fdta", "inspect", 1, mode="fdta"))
    write(RUN / "stage_a0.json", dict(status="PASS", begin=read(RUN / "stage_a0.json")["begin"], end=now(), protocol_sha256=read(RUN / "runtime_lock.json")["protocol_sha256"]))


def run_stage_a1(g):
    if (RUN / "stage_a1_smoke.json").is_file() and (RUN / "part_b1_split_decision.json").is_file():
        return read(RUN / "stage_a1_smoke.json"), read(RUN / "part_b1_split_decision.json")
    write(RUN / "status.json", dict(stage="A1_DUAL_SMOKE_AND_AUDIT", at=now()))
    val_inv = read(S26 / "input_inventory.json")["sequences"]["val"]
    val_seqs = sorted(val_inv)

    # 1) Part A calibration strictly on train40[::8].
    if not (RUN / "part_a/calibration.json").is_file():
        g.launch(_gid("s33_a1_part_a_cal"), (1,), command("s33_part_a", "calibrate", 1, mode="mot"))

    # 2) Part A smoke gate on dancetrack0004 (GPU 1): A0 & A2.
    g.launch(
        _gid("s33_a1_smoke_a0_eval"),
        (1,),
        command("s33_part_a", "eval_shard", 1, "--arm", "A0_B2_PAFPN_RT_FAST", "--out-subdir", "a1_smoke", "--seqs", "dancetrack0004", mode="mot"),
    )
    g.launch(
        _gid("s33_a1_smoke_a2_eval"),
        (1,),
        command("s33_part_a", "eval_shard", 1, "--arm", "A2_B2_VG_FSCA_SAM2L", "--out-subdir", "a1_smoke", "--seqs", "dancetrack0004", mode="mot"),
    )
    g.launch(
        _gid("s33_a1_smoke_a2_prof"),
        (1,),
        command("s33_part_a", "profile", 1, "--arm", "A2_B2_VG_FSCA_SAM2L", mode="mot"),
    )
    # Score dancetrack0004 smoke on CPU TrackEval via SCORER (s01-motip env).
    _run_cpu("stage_a1_score_smoke", command("s33_report", "score", "--stage", "a1_smoke", mode="scorer"))
    smoke_bundle = read(RUN / "official/a1_smoke/bundle.json")
    a0_hota = smoke_bundle["scores"]["A0_B2_PAFPN_RT_FAST"]["COMBINED_SEQ"]["HOTA"]
    a2_hota = smoke_bundle["scores"]["A2_B2_VG_FSCA_SAM2L"]["COMBINED_SEQ"]["HOTA"]
    a2_rec = read(RUN / "a1_smoke/trackers/A2_B2_VG_FSCA_SAM2L/dancetrack0004.json")
    a2_prof = read(RUN / "part_a/profiles/A2_B2_VG_FSCA_SAM2L.json")
    proj_6gpu_hours = (a2_rec["elapsed_seconds"] * (25508.0 / int(val_inv["dancetrack0004"]["frames"])) / 6.0 / 3600.0) * 1.15
    vram_gib = a2_prof["combined_peak_vram_gib"]
    part_a_smoke_pass = (
        vram_gib <= 18.0
        and proj_6gpu_hours <= 1.5
        and a2_hota >= (a0_hota - 0.50)
        and a2_rec.get("prefix") is not None
    )
    smoke_summary = dict(
        at=now(),
        sequence="dancetrack0004",
        a0_hota=a0_hota,
        a2_hota=a2_hota,
        hota_diff=a2_hota - a0_hota,
        combined_peak_vram_gib=vram_gib,
        projected_6gpu_val25_hours=proj_6gpu_hours,
        a2_arbitrator=a2_rec.get("arbitrator"),
        part_a_smoke_pass=part_a_smoke_pass,
    )
    write(RUN / "stage_a1_smoke.json", smoke_summary)

    # 3) Part B1 mandatory zero-leakage split audit: run unmodified FDTA DanceTrack.pth on DanceTrack val25.
    shards = g.distribute(val_seqs, weight_fn=lambda s: int(val_inv[s]["frames"]))
    g.parallel([
        (
            f"s33_a1_fdta_audit_g{card}",
            (card,),
            command("s33_fdta", "eval_shard", card, "--dataset", "DanceTrack", "--split", "val", "--arm", "B0_FDTA_ORIG", "--out-subdir", "a1_fdta_audit", "--check-prefix", "--seqs", *seqs, mode="fdta"),
            None,
        )
        for card, seqs in sorted(shards.items())
    ])
    _run_cpu("stage_a1_score_fdta_audit", command("s33_report", "score", "--stage", "a1_fdta_audit", mode="scorer"))
    audit_bundle = read(RUN / "official/a1_fdta_audit/bundle.json")
    fdta_val25_hota = audit_bundle["scores"]["B0_FDTA_ORIG"]["COMBINED_SEQ"]["HOTA"]
    fdta_val25_assa = audit_bundle["scores"]["B0_FDTA_ORIG"]["COMBINED_SEQ"]["AssA"]
    fdta_val25_deta = audit_bundle["scores"]["B0_FDTA_ORIG"]["COMBINED_SEQ"]["DetA"]

    if fdta_val25_hota > 78.0:
        case = "CASE_2_VAL_LEAKAGE_PIVOT_SPORTSMOT_VAL45"
        leakage_flag = "DANCETRACK_CKPT_INCLUDES_VAL_LEAKAGE"
        primary_dataset = "SportsMOT"
        primary_split = "val"
        primary_scope = "sportsmot_val45"
        claim_val25_unseen = False
    elif 63.0 <= fdta_val25_hota <= 74.5:
        case = "CASE_1_CLEAN_DANCETRACK_VAL25"
        leakage_flag = "CLEAN_TRAIN_ONLY"
        primary_dataset = "DanceTrack"
        primary_split = "val"
        primary_scope = "dancetrack_val25"
        claim_val25_unseen = True
    else:
        # Conservative intermediate band fallback: treat as suspicious above 74.5 -> pivot to clean SportsMOT val45.
        case = "CASE_2_SUSPECT_ABOVE_74_5_PIVOT_SPORTSMOT_VAL45" if fdta_val25_hota > 74.5 else "CASE_1_BELOW_63_STOP"
        leakage_flag = "DANCETRACK_CKPT_INCLUDES_VAL_LEAKAGE" if fdta_val25_hota > 74.5 else "UNEXPECTED_LOW_HOTA"
        primary_dataset = "SportsMOT"
        primary_split = "val"
        primary_scope = "sportsmot_val45"
        claim_val25_unseen = False

    split_decision = dict(
        at=now(),
        case=case,
        leakage_flag=leakage_flag,
        dancetrack_pth_val25_hota=fdta_val25_hota,
        dancetrack_pth_val25_assa=fdta_val25_assa,
        dancetrack_pth_val25_deta=fdta_val25_deta,
        claim_dancetrack_val25_as_unseen=claim_val25_unseen,
        primary_dataset=primary_dataset,
        primary_split=primary_split,
        primary_scope=primary_scope,
        dancetrack_pth_role=("blind_test35_packaging_only_if_clean_sportsmot_passes" if not claim_val25_unseen else "primary_and_test35"),
    )
    write(RUN / "part_b1_split_decision.json", split_decision)
    return smoke_summary, split_decision


def _part_a_arb_fraction(arm: str, seqs: list[str]):
    inv, tot = 0, 0
    for s in seqs:
        d = read(RUN / "part_a/trackers" / arm / f"{s}.json")
        tot += int(d["frames"])
        if d.get("arbitrator"):
            inv += int(d["arbitrator"]["invoked_frames"])
    return inv / max(1, tot)


def run_stage_b_part_a(g):
    write(RUN / "status.json", dict(stage="B_PART_A_VAL25", at=now()))
    smoke = read(RUN / "stage_a1_smoke.json")
    if not smoke["part_a_smoke_pass"]:
        write(RUN / "part_a_decision.json", dict(at=now(), status="STAGE_A1_SMOKE_FAILED", pass_gate=False, promote_test35=False, smoke=smoke))
        return None

    val_inv = read(S26 / "input_inventory.json")["sequences"]["val"]
    val_seqs = sorted(val_inv)
    shards = g.distribute(val_seqs, weight_fn=lambda s: int(val_inv[s]["frames"]))

    # Run all 3 primary Part A arms across 6 GPUs.
    for arm in ("A0_B2_PAFPN_RT_FAST", "A1_SMP_MARGIN_ONLY_CTRL", "A2_B2_VG_FSCA_SAM2L"):
        g.parallel([
            (
                f"s33_b_{arm}_g{card}",
                (card,),
                command("s33_part_a", "eval_shard", card, "--arm", arm, "--seqs", *seqs, mode="mot"),
                None,
            )
            for card, seqs in sorted(shards.items())
        ])

    # Profile A0 and A1 on GPU 1 (A2 already profiled in A1).
    for arm in ("A0_B2_PAFPN_RT_FAST", "A1_SMP_MARGIN_ONLY_CTRL"):
        g.launch(f"s33_b_prof_{arm}", (1,), command("s33_part_a", "profile", 1, "--arm", arm, mode="mot"))

    _run_cpu("stage_b_score_part_a", command("s33_report", "score", "--stage", "part_a", mode="scorer"))
    bundle = read(RUN / "official/part_a/bundle.json")
    sc = bundle["scores"]
    a0_h = sc["A0_B2_PAFPN_RT_FAST"]["COMBINED_SEQ"]["HOTA"]
    a1_h = sc["A1_SMP_MARGIN_ONLY_CTRL"]["COMBINED_SEQ"]["HOTA"]
    a2_h = sc["A2_B2_VG_FSCA_SAM2L"]["COMBINED_SEQ"]["HOTA"]

    # Conditional 5% / 10% Pareto sweep ONLY if A2 beats BOTH A0 and A1 on val25.
    pareto_ran = False
    if a2_h > a0_h and a2_h > a1_h:
        pareto_ran = True
        for btag, folder_name in (("05", "A2_B2_VG_FSCA_SAM2L_B05"), ("10", "A2_B2_VG_FSCA_SAM2L_B10")):
            g.parallel([
                (
                    f"s33_b_pareto_{btag}_g{card}",
                    (card,),
                    command("s33_part_a", "eval_shard", card, "--arm", "A2_B2_VG_FSCA_SAM2L", "--budget", btag, "--arm-dir", folder_name, "--seqs", *seqs, mode="mot"),
                    None,
                )
                for card, seqs in sorted(shards.items())
            ])
        _run_cpu("stage_b_score_part_a_pareto", command("s33_report", "score", "--stage", "part_a", mode="scorer"))
        bundle = read(RUN / "official/part_a/bundle.json")
        sc = bundle["scores"]

    a1_frac = _part_a_arb_fraction("A1_SMP_MARGIN_ONLY_CTRL", val_seqs)
    a2_frac = _part_a_arb_fraction("A2_B2_VG_FSCA_SAM2L", val_seqs)
    a2_fps = read(RUN / "part_a/profiles/A2_B2_VG_FSCA_SAM2L.json")["fps"]

    s = spec()["promotion_gates"]["part_a_standalone_fast_slow"]
    gain_vs_a0 = a2_h - a0_h
    beats_ctrl = (a2_h > a1_h) and (a2_frac <= a1_frac + 1e-6)
    pass_gate = (
        gain_vs_a0 >= float(s["beats_fast_b2_min_hota"])
        and beats_ctrl
        and a2_frac <= float(s["sam2_invoked_frame_fraction_max"])
        and a2_fps >= float(s["gpu1_fps_target_min"])
    )
    promote_test35 = pass_gate and (gain_vs_a0 >= float(s["test35_packaging_min_hota_gain"]))

    decision = dict(
        at=now(),
        status="COMPLETED",
        pareto_sweep_executed=pareto_ran,
        a0_hota=a0_h,
        a1_hota=a1_h,
        a2_hota=a2_h,
        gain_vs_a0=gain_vs_a0,
        gain_vs_a1=a2_h - a1_h,
        a1_sam2_fraction=a1_frac,
        a2_sam2_fraction=a2_frac,
        a2_gpu1_fps=a2_fps,
        pass_gate=pass_gate,
        promote_test35=promote_test35,
    )
    write(RUN / "part_a_decision.json", decision)
    return decision


def _part_b1_arb_fraction(arm: str, seqs: list[str]):
    inv, tot = 0, 0
    for s in seqs:
        d = read(RUN / "part_b1/trackers" / arm / f"{s}.json")
        tot += int(d["frames"])
        if d.get("arbitrator"):
            inv += int(d["arbitrator"]["invoked_frames"])
    return inv / max(1, tot)


def run_stage_c_part_b1(g):
    write(RUN / "status.json", dict(stage="C_PART_B1_FDTA_PLUGINS", at=now()))
    split_dec = read(RUN / "part_b1_split_decision.json")
    dataset_name = split_dec["primary_dataset"]
    split = split_dec["primary_split"]

    if dataset_name == "DanceTrack":
        inv = read(S26 / "input_inventory.json")["sequences"][split]
    else:
        inv = read(RUN / "sportsmot_inventory.json")[split]
    seqs = sorted(inv)
    first_seq = seqs[0]
    shards = g.distribute(seqs, weight_fn=lambda s: int(inv[s]["frames"]))

    # 1) Strictly train-only calibration on 5 train seqs.
    g.launch("s33_c_fdta_cal", (1,), command("s33_fdta", "calibrate", 1, "--dataset", dataset_name, "--out-subdir", "part_b1", mode="fdta"))
    cal_file = str(RUN / "part_b1/calibration.json")

    # 2) B0_FDTA_ORIG on primary unseen split (reuse a1_fdta_audit if Case 1 DanceTrack val25; run fresh if SportsMOT val45).
    if dataset_name == "DanceTrack" and split == "val":
        shutil.copytree(RUN / "a1_fdta_audit/trackers/B0_FDTA_ORIG", RUN / "part_b1/trackers/B0_FDTA_ORIG", dirs_exist_ok=True)
    else:
        g.parallel([
            (
                f"s33_c_B0_FDTA_ORIG_g{card}",
                (card,),
                command("s33_fdta", "eval_shard", card, "--dataset", dataset_name, "--split", split, "--arm", "B0_FDTA_ORIG", "--out-subdir", "part_b1", "--check-prefix", "--seqs", *slist, mode="fdta"),
                None,
            )
            for card, slist in sorted(shards.items())
        ])

    # 3) Run B1_FDTA_HUNGARIAN_CTRL, B2_FDTA_VG_HYGIENE, B3_FDTA_VG_FSCA_SAM2L across 6 GPUs.
    for arm in ("B1_FDTA_HUNGARIAN_CTRL", "B2_FDTA_VG_HYGIENE", "B3_FDTA_VG_FSCA_SAM2L"):
        g.parallel([
            (
                f"s33_c_{arm}_g{card}",
                (card,),
                command("s33_fdta", "eval_shard", card, "--dataset", dataset_name, "--split", split, "--arm", arm, "--out-subdir", "part_b1", "--check-prefix", "--cal", cal_file, "--seqs", *slist, mode="fdta"),
                None,
            )
            for card, slist in sorted(shards.items())
        ])

    # Profile B0, B1, B2, B3 on GPU 1 batch=1.
    for arm in ("B0_FDTA_ORIG", "B1_FDTA_HUNGARIAN_CTRL", "B2_FDTA_VG_HYGIENE", "B3_FDTA_VG_FSCA_SAM2L"):
        g.launch(
            f"s33_c_prof_{arm}",
            (1,),
            command("s33_fdta", "profile", 1, "--dataset", dataset_name, "--split", split, "--arm", arm, "--out-subdir", "part_b1", "--profile-seq", first_seq, "--cal", cal_file, mode="fdta"),
        )

    _run_cpu("stage_c_score_part_b1", command("s33_report", "score", "--stage", "part_b1", mode="scorer"))
    bundle = read(RUN / "official/part_b1/bundle.json")
    sc = bundle["scores"]

    b0_h, b0_a, b0_idsw = sc["B0_FDTA_ORIG"]["COMBINED_SEQ"]["HOTA"], sc["B0_FDTA_ORIG"]["COMBINED_SEQ"]["AssA"], sc["B0_FDTA_ORIG"]["COMBINED_SEQ"]["IDSW"]
    b1_h, b1_a = sc["B1_FDTA_HUNGARIAN_CTRL"]["COMBINED_SEQ"]["HOTA"], sc["B1_FDTA_HUNGARIAN_CTRL"]["COMBINED_SEQ"]["AssA"]
    b2_h, b2_a, b2_idsw = sc["B2_FDTA_VG_HYGIENE"]["COMBINED_SEQ"]["HOTA"], sc["B2_FDTA_VG_HYGIENE"]["COMBINED_SEQ"]["AssA"], sc["B2_FDTA_VG_HYGIENE"]["COMBINED_SEQ"]["IDSW"]
    b3_h, b3_a, b3_idsw = sc["B3_FDTA_VG_FSCA_SAM2L"]["COMBINED_SEQ"]["HOTA"], sc["B3_FDTA_VG_FSCA_SAM2L"]["COMBINED_SEQ"]["AssA"], sc["B3_FDTA_VG_FSCA_SAM2L"]["COMBINED_SEQ"]["IDSW"]

    # Conditional B3_CTRL_FDTA_MARGIN_SAM2L if B3 beats both B2 and B0.
    b3_ctrl_ran = False
    if b3_h > b2_h and b3_h > b0_h:
        b3_ctrl_ran = True
        g.parallel([
            (
                f"s33_c_B3_CTRL_g{card}",
                (card,),
                command("s33_fdta", "eval_shard", card, "--dataset", dataset_name, "--split", split, "--arm", "B3_CTRL_FDTA_MARGIN_SAM2L", "--out-subdir", "part_b1", "--check-prefix", "--cal", cal_file, "--seqs", *slist, mode="fdta"),
                None,
            )
            for card, slist in sorted(shards.items())
        ])
        g.launch(
            "s33_c_prof_B3_CTRL",
            (1,),
            command("s33_fdta", "profile", 1, "--dataset", dataset_name, "--split", split, "--arm", "B3_CTRL_FDTA_MARGIN_SAM2L", "--out-subdir", "part_b1", "--profile-seq", first_seq, "--cal", cal_file, mode="fdta"),
        )
        _run_cpu("stage_c_score_part_b1_ctrl", command("s33_report", "score", "--stage", "part_b1", mode="scorer"))
        bundle = read(RUN / "official/part_b1/bundle.json")
        sc = bundle["scores"]

    b3_frac = _part_b1_arb_fraction("B3_FDTA_VG_FSCA_SAM2L", seqs)
    gate = spec()["promotion_gates"]["part_b1_fdta_sota_plugin"]

    def check_arm_gate(h, a, idsw, frac):
        return (
            ((h - b0_h >= float(gate["beats_b0_fdta_orig_min_hota"])) or (a - b0_a >= float(gate["or_beats_b0_fdta_orig_min_assa"])))
            and (h > b1_h)
            and (idsw <= b0_idsw * (1.0 + float(gate["idsw_not_worse_than_b0_pct_max"]) / 100.0))
            and (frac <= float(gate["sam2_invoked_frame_fraction_max"]))
        )

    b2_pass = check_arm_gate(b2_h, b2_a, b2_idsw, 0.0)
    b3_pass = check_arm_gate(b3_h, b3_a, b3_idsw, b3_frac)
    winner = None
    if b3_pass and b3_h >= b2_h:
        winner = "B3_FDTA_VG_FSCA_SAM2L"
    elif b2_pass:
        winner = "B2_FDTA_VG_HYGIENE"
    elif b3_pass:
        winner = "B3_FDTA_VG_FSCA_SAM2L"

    decision = dict(
        at=now(),
        status="COMPLETED",
        primary_dataset=dataset_name,
        primary_split=split,
        primary_scope=split_dec["primary_scope"],
        b0=dict(hota=b0_h, assa=b0_a, idsw=b0_idsw),
        b1=dict(hota=b1_h, assa=b1_a, idsw=sc["B1_FDTA_HUNGARIAN_CTRL"]["COMBINED_SEQ"]["IDSW"]),
        b2=dict(hota=b2_h, assa=b2_a, idsw=b2_idsw, pass_gate=b2_pass),
        b3=dict(hota=b3_h, assa=b3_a, idsw=b3_idsw, sam2_fraction=b3_frac, pass_gate=b3_pass),
        b3_ctrl_executed=b3_ctrl_ran,
        winner=winner,
        pass_gate=(winner is not None),
        promote_test35=(winner is not None),
    )
    write(RUN / "part_b1_decision.json", decision)
    return decision


def run_stage_d(part_a_dec, part_b1_dec):
    write(RUN / "status.json", dict(stage="D_CONDITIONAL_TEST35", at=now()))
    args = []
    if part_a_dec and part_a_dec.get("promote_test35"):
        args.extend(["--part-a-winner", "A2_B2_VG_FSCA_SAM2L"])
    if part_b1_dec and part_b1_dec.get("promote_test35"):
        arms = ["B0_FDTA_ORIG", part_b1_dec["winner"]]
        if part_b1_dec["b2"]["pass_gate"] and part_b1_dec["b3"]["pass_gate"] and "B2_FDTA_VG_HYGIENE" not in arms:
            arms.append("B2_FDTA_VG_HYGIENE")
        args.extend(["--part-b1-arms", *arms, "--part-b1-cal", str(RUN / "part_b1/calibration.json")])
    _run_cpu("stage_d_test35", command("s33_test35", *args, mode="mot"))


def run_stage_e():
    write(RUN / "status.json", dict(stage="E_REPORT_EXPORT", at=now()))
    _run_cpu("stage_e_report", command("s33_report", "export", mode="scorer"))


def main():
    g = guard()
    try:
        run_stage_a0(g)
        if not (RUN / "runtime_all_lock.json").is_file():
            freeze("runtime_all")
        else:
            freeze("runtime_all_r1")
        smoke_sum, split_dec = run_stage_a1(g)
        part_a_dec = run_stage_b_part_a(g)
        part_b1_dec = run_stage_c_part_b1(g)
        run_stage_d(part_a_dec, part_b1_dec)
        write(
            RUN / "execution_terminal.json",
            dict(
                at=now(),
                status="COMPLETED",
                resources=g.resources(),
                disk=g.disk_usage(fresh=True),
                part_a_smoke_pass=smoke_sum["part_a_smoke_pass"],
                part_b1_split_case=split_dec["case"],
                part_a_pass=bool(part_a_dec and part_a_dec.get("pass_gate")),
                part_b1_pass=bool(part_b1_dec and part_b1_dec.get("pass_gate")),
            ),
        )
        run_stage_e()
        write(RUN / "status.json", dict(stage="COMPLETED", at=now(), resources=g.resources()))
        print("S33 PIPELINE COMPLETED CLEANLY", flush=True)
    except BaseException as e:
        write(RUN / "controller_failure.json", dict(at=now(), reason=str(e), traceback=traceback.format_exc()))
        write(RUN / "status.json", dict(stage="FAILED", at=now(), reason=str(e)))
        raise


if __name__ == "__main__":
    main()
    # Cleanly finalize without touching frozen artifacts.
