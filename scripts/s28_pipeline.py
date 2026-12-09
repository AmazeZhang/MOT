#!/usr/bin/env python3
"""Autonomous S28 Stage A -> B -> C -> D/E orchestrator (stops at Stage E; no commit/push)."""

import argparse
import traceback

import numpy as np

from s28_common import (
    ARMS,
    BASE_V2,
    OUR_V2,
    RUN,
    SCORER,
    SEED,
    SPEC,
    command,
    cpu,
    freeze,
    initialize,
    launch,
    now,
    parallel,
    read,
    resources,
    write,
)


def run_stage_a():
    initialize()
    cpu("stage_a_unit", command("s28_train", "unit_test"))
    unit = read(RUN / "unit_check.json")
    if unit["status"] != "PASS":
        raise RuntimeError(f"Unit check failed: {unit}")

    freeze(
        "runtime",
        ("s28_common", "s28_model", "s28_train", "s28_eval", "s28_scoring", "s28_report", "verify_s28_report", "s28_pipeline"),
        extra=dict(
            seed=SEED,
            arms=list(ARMS),
            fixes=dict(
                fix1="strict track-aligned trajectory columns (t, j) + per-frame shuffled unknown queries",
                fix2="IDDecoder use_aux_loss=True, use_shared_aux_head=True across all 6 layers",
                fix3="G=4 parallel ID permutations, accum=4 clips/rank (48 group-clips/step on 3 DDP ranks), lr=1.5e-4, 5% warmup + cosine decay 24ep",
                fix4="15-point (id_thresh x newborn_thresh) OnlineV2 calibration strictly on 640 train40[::8] suffixes",
            ),
            stage_a_gate="1 full epoch warmed-up lr=1.5e-4; last20 final CE < 1.00, top-1 >= 75%, OnlineV2 suffix matched_idf1_proxy >= 40.0, 200f prefix",
        ),
    )

    write(RUN / "status.json", dict(stage="A_1EPOCH_TRAIN", at=now()))
    parallel(
        [
            ("s28_a_train_base_v1", (1,), command("s28_train", "train", "--arm", BASE_V2, "--stage", "A"), None),
            ("s28_a_train_our_v1", (2,), command("s28_train", "train", "--arm", OUR_V2, "--stage", "A"), None),
        ]
    )

    write(RUN / "status.json", dict(stage="A_ONLINE_PREFIX_CHECK", at=now()))
    parallel(
        [
            ("s28_a_online_base_v1", (1,), command("s28_eval", "stage_a", "--arm", BASE_V2), None),
            ("s28_a_online_our_v1", (2,), command("s28_eval", "stage_a", "--arm", OUR_V2), None),
        ]
    )

    arms_gate = {}
    for arm in ARMS:
        tr = read(RUN / "stage_a" / arm / "summary.json")
        on = read(RUN / "stage_a" / arm / "online_prefix_check.json")
        ce_ok = np.isfinite(tr["tail20_final_identity_ce"]) and float(tr["tail20_final_identity_ce"]) < 1.00
        acc_ok = np.isfinite(tr["tail20_final_top1_acc"]) and float(tr["tail20_final_top1_acc"]) >= 0.75
        proxy_ok = float(on["matched_idf1_proxy"]) >= 40.0
        pref_ok = on["prefix_200f"]["status"] == "PASS"
        reload_ok = tr["reload"] == "EXACT"
        arm_ok = all((ce_ok, acc_ok, proxy_ok, pref_ok, reload_ok))
        arms_gate[arm] = dict(
            tail20_final_identity_ce=tr["tail20_final_identity_ce"],
            tail20_final_top1_acc=tr["tail20_final_top1_acc"],
            matched_idf1_proxy=on["matched_idf1_proxy"],
            prefix_200f=on["prefix_200f"]["status"],
            reload=tr["reload"],
            checks=dict(ce_lt_1=ce_ok, top1_ge_75=acc_ok, proxy_ge_40=proxy_ok, prefix=pref_ok, reload=reload_ok),
            gate_passed=arm_ok,
        )

    passed = unit["status"] == "PASS" and all(v["gate_passed"] for v in arms_gate.values())
    gate = dict(
        status="PASS" if passed else "FAIL",
        stage_b_authorized=passed,
        unit_status=unit["status"],
        arms=arms_gate,
        evaluated_at=now(),
        usage=resources(),
    )
    write(RUN / "stage_a_gate.json", gate)
    print("Stage A gate:", gate["status"], {a: arms_gate[a]["checks"] for a in ARMS}, flush=True)
    return passed


def run_stage_b_to_e():
    gate = read(RUN / "stage_a_gate.json")
    if gate["status"] != "PASS":
        raise RuntimeError("Cannot run Stage B-E because Stage A gate failed")

    write(RUN / "status.json", dict(stage="B_DDP_24EP_TRAIN", at=now()))
    parallel(
        [
            ("s28_b_train_base_v1", (1, 2, 3), command("s28_train", "train", "--arm", BASE_V2, "--stage", "B", ddp=3, master_port=29621), None),
            ("s28_b_train_our_v1", (4, 6, 7), command("s28_train", "train", "--arm", OUR_V2, "--stage", "B", ddp=3, master_port=29622), None),
        ]
    )

    write(RUN / "status.json", dict(stage="C_CALIBRATE_640", at=now()))
    parallel(
        [
            ("s28_c_cal_base_v1", (1,), command("s28_eval", "calibrate", "--arm", BASE_V2), None),
            ("s28_c_cal_our_v1", (2,), command("s28_eval", "calibrate", "--arm", OUR_V2), None),
        ]
    )

    write(RUN / "status.json", dict(stage="C_VAL25_AND_PREFIX", at=now()))
    parallel(
        [
            ("s28_c_val25_base_v1", (1,), command("s28_eval", "val25", "--arm", BASE_V2), None),
            ("s28_c_val25_our_v1", (2,), command("s28_eval", "val25", "--arm", OUR_V2), None),
        ]
    )

    write(RUN / "status.json", dict(stage="C_PROFILE_GPU1", at=now()))
    launch("s28_c_prof_base_v1", (1,), command("s28_eval", "profile", "--arm", BASE_V2, "--physical", 1))
    launch("s28_c_prof_our_v1", (1,), command("s28_eval", "profile", "--arm", OUR_V2, "--physical", 1))

    write(RUN / "status.json", dict(stage="C_OFFICIAL_SCORING", at=now()))
    cpu("stage_c_scoring", command("s28_scoring", python=SCORER))


def run_c_profile_to_e():
    write(RUN / "status.json", dict(stage="C_PROFILE_GPU1", at=now()))
    launch("s28_c_prof_base_v2", (1,), command("s28_eval", "profile", "--arm", BASE_V2, "--physical", 1))
    launch("s28_c_prof_our_v2", (1,), command("s28_eval", "profile", "--arm", OUR_V2, "--physical", 1))

    write(RUN / "status.json", dict(stage="C_OFFICIAL_SCORING", at=now()))
    cpu("stage_c_scoring", command("s28_scoring", python=SCORER))


def export_stage_e(stage_a_passed):
    write(RUN / "status.json", dict(stage="E_REPORT_EXPORT", at=now()))
    write(
        RUN / "terminal.json",
        dict(
            status="COMPLETED" if stage_a_passed else "STOPPED_AT_STAGE_A_GATE",
            stage="E" if stage_a_passed else "A",
            ended_at=now(),
            resources=resources(),
            automatic_commit=False,
            automatic_push=False,
        ),
    )
    cpu("stage_e_report", command("s28_report"))
    cpu("stage_e_verify", command("verify_s28_report"))
    write(RUN / "status.json", dict(stage="E_COMPLETED_STOPPED", at=now(), usage=resources()))


def run_c_score_to_e():
    write(RUN / "status.json", dict(stage="C_OFFICIAL_SCORING", at=now()))
    cpu("stage_c_scoring", command("s28_scoring", python=SCORER))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("stage_a", "run_bce", "run_c_profile_to_e", "run_c_score_to_e", "run_all"))
    args = parser.parse_args()
    try:
        if args.mode == "stage_a":
            run_stage_a()
        elif args.mode == "run_bce":
            run_stage_b_to_e()
            export_stage_e(True)
        elif args.mode == "run_c_profile_to_e":
            run_c_profile_to_e()
            export_stage_e(True)
        elif args.mode == "run_c_score_to_e":
            run_c_score_to_e()
            export_stage_e(True)
        elif args.mode == "run_all":
            ok = run_stage_a()
            if ok:
                run_stage_b_to_e()
            export_stage_e(ok)
    except BaseException as exc:
        write(RUN / "controller_failure.json", dict(at=now(), reason=str(exc), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
