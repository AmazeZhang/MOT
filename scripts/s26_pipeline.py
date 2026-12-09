#!/usr/bin/env python3
"""Master S26 Stages A->E execution controller (stops cleanly at Stage E)."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

from s26_assets import DATA, PROTOCOL, REPORT, ROOT, RUN, SPEC, read, sha, write
from s26_detector import CACHE_CONF, CACHE_NMS, detector_config
from s26_guard import GPU, SCORER, command, cpu, disk_usage, launch, now, parallel, distribute, resources
from s26_trackers import ALL_ARMS, B0, B1_PAFPN, B1_VIT, B2_PAFPN, B2_VIT, MOTIP_BASE, MOTIP_OUR, PAIR_ARMS
from s26_vit import allocate_memfd


def stage_a():
    RUN.mkdir(parents=True, exist_ok=True)
    if not (RUN / "stage_a0.json").is_file():
        write(RUN / "stage_a0.json", dict(status="STARTED", begin=now(), protocol_id=SPEC["protocol_id"], protocol_sha256=sha(PROTOCOL)))

    # 1. CPU source/weight/split verification
    if not (RUN / "input_inventory.json").is_file():
        cpu("stage_a_audit", command("s26_assets", "audit"))
    inv = read(RUN / "input_inventory.json")

    # 2. YOLOX-X 100-step 6-GPU DDP smoke
    if not (RUN / "guards/s26_stage_a_yolox100_v1/result.json").is_file():
        launch("s26_stage_a_yolox100_v1", GPU, command("s26_detector", "train", "s26_stage_a_yolox100_v1", "--smoke", 100, ddp=6, master_port=29601))

    # 3. Paired capacity match, gradient flow, and 200-frame live prefix check for all 7 arms (GPU 1)
    if not (RUN / "stage_a_trackers_smoke.json").is_file():
        launch("s26_stage_a_trackers_v4", (1,), command("s26_trackers", "stage_a_smoke"))

    # 4. Freeze runtime_lock.json
    if not (RUN / "runtime_lock.json").is_file():
        sources = {
            f"scripts/{name}.py": sha(ROOT / "scripts" / f"{name}.py")
            for name in ("s26_assets", "s26_guard", "s26_detector", "s26_vit", "s26_trackers", "s26_scoring", "s26_report", "s26_pipeline")
        }
        write(
            RUN / "runtime_lock.json",
            dict(
                status="PASS",
                locked_at=now(),
                protocol_sha256=sha(PROTOCOL),
                input_inventory_sha256=sha(RUN / "input_inventory.json"),
                stage_a_smoke_sha256=sha(RUN / "stage_a_trackers_smoke.json"),
                detector_training_config=detector_config(),
                source_sha256=sources,
                gpu_whitelist=list(GPU),
            ),
        )
    print("Stage A complete and runtime_lock.json written.", flush=True)


def extract_pafpn_features(split):
    meta = read(RUN / "input_inventory.json")["sequences"][split]
    todo = {seq: item for seq, item in meta.items() if not (RUN / "detector_features" / split / seq / "summary.json").is_file()}
    if not todo:
        return
    shards = distribute(todo, GPU, weight_fn=lambda s: int(todo[s]["frames"]))
    jobs = [
        (f"s26_stage_b_extract_{split}_g{gpu}", (gpu,), command("s26_detector", "extract", split, gpu, *seqs), None)
        for gpu, seqs in shards.items()
    ]
    parallel(jobs)
    for seq, item in meta.items():
        rec = read(RUN / "detector_features" / split / seq / "summary.json")
        if rec["gt_read"] or int(rec["frames"]) != int(item["frames"]):
            raise RuntimeError(f"PAFPN extraction verification failed for {split}/{seq}")


def stage_b():
    # 1. 16-epoch train40 YOLOX-X 6-GPU DDP
    if not (RUN / "detector_training/s26_stage_b_v1/final.json").is_file():
        launch("s26_stage_b_yolox_train_v1", GPU, command("s26_detector", "train", "s26_stage_b_v1", ddp=6, master_port=29602))

    # 2. Extract train40 & val25 detections + single-pass PAFPN 7x7x256 RoIs
    extract_pafpn_features("val")
    extract_pafpn_features("train")

    # 3. GPU 1 pure detector FPS/VRAM profile (with exact-0-diff GPU ValTransform normalization)
    if not (RUN / "guards/s26_stage_b_detector_fps_v2/result.json").is_file():
        launch("s26_stage_b_detector_fps_v2", (1,), command("s26_detector", "profile", 1))

    # 4. CPU TrackEval static DetA gate + B0_OCSORT_USEBYTE native replay & official score
    if not (RUN / "stage_b_detector_gate.json").is_file():
        cpu("stage_b_detector_gate", command("s26_scoring", "detector", python=SCORER))
    if not (RUN / f"{B0}_val_receipt.json").is_file():
        cpu("stage_b_native_replay", command("s26_scoring", "native"))
    if not (RUN / "official/stage_b_motion/bundle.json").is_file():
        cpu("stage_b_motion_official", command("s26_scoring", "motion", python=SCORER))

    gate = read(RUN / "stage_b_detector_gate.json")
    return gate


def stage_c():
    inv = read(RUN / "input_inventory.json")["sequences"]
    val_seqs = sorted(inv["val"])

    # --- Wave 1: Transient ViT memfd + 4 concurrent GPU trainings (B1/B2 PAFPN_RT & B1/B2 VIT_T40) ---
    vit_eval_done = all((RUN / f"{arm}_val_receipt.json").is_file() for arm in (B1_VIT, B2_VIT))
    with ExitStack() as mem_stack:
        if not vit_eval_done:
            allocate_memfd(mem_stack, ("train", "val"))
            for split in ("val", "train"):
                meta = inv[split]
                shards = distribute(meta, GPU, weight_fn=lambda s: int(meta[s]["frames"]))
                jobs = [
                    (f"s26_vit_extract_{split}_g{gpu}", (gpu,), command("s26_vit", "extract", split, gpu, *seqs), None)
                    for gpu, seqs in shards.items()
                ]
                parallel(jobs)

        # Train Wave 1 (GPUs 1, 2, 3, 4 concurrently)
        wave1_jobs = []
        for gpu, arm in zip((1, 2, 3, 4), PAIR_ARMS):
            if not (RUN / "pair_fit" / arm / "summary.json").is_file():
                wave1_jobs.append((f"s26_wave1_fit_{arm.lower()}", (gpu,), command("s26_trackers", "train_pair", arm, gpu), None))
        if wave1_jobs:
            parallel(wave1_jobs)

        # Calibrate Wave 1 strictly on train40[::8] suffixes (GPUs 1, 2, 3, 4 concurrently)
        cal1_jobs = []
        for gpu, arm in zip((1, 2, 3, 4), PAIR_ARMS):
            if not (RUN / "calibration" / arm / "summary.json").is_file():
                cal1_jobs.append((f"s26_wave1_cal_{arm.lower()}", (gpu,), command("s26_trackers", "calibrate", arm, gpu), None))
        if cal1_jobs:
            parallel(cal1_jobs)

        # Eval val25 Wave 1 (each arm split across 6 GPUs or run 4 arms concurrently; using GPUs 1,2,3,4 concurrently takes ~50s total)
        eval1_jobs = []
        for gpu, arm in zip((1, 2, 3, 4), PAIR_ARMS):
            if not (RUN / f"{arm}_val_receipt.json").is_file():
                eval1_jobs.append((f"s26_wave1_eval_{arm.lower()}", (gpu,), command("s26_trackers", "eval", arm, gpu, *val_seqs), None))
        if eval1_jobs:
            parallel(eval1_jobs)
        for arm in PAIR_ARMS:
            if not (RUN / f"{arm}_val_receipt.json").is_file():
                root = RUN / "val_trackers" / arm
                write(
                    RUN / f"{arm}_val_receipt.json",
                    dict(arm=arm, gt_read=False, calibration=read(RUN / "calibration" / arm / "summary.json")["selected"], sequences={s: read(root / f"{s}.json") for s in val_seqs}),
                )
    # mem_stack exits cleanly here, freeing ~42 GiB transient ViT memfd RAM after val25 VIT_T40 results are safely on disk!

    # --- Wave 2: 2 x 3-GPU DDP concurrently (YOLOX_MOTIP_BASE on (1,2,3) and YOLOX_VDA_MOTIP_OUR on (4,6,7)) ---
    wave2_jobs = []
    if not (RUN / "motip_fit" / MOTIP_BASE / "final.json").is_file():
        wave2_jobs.append((f"s26_wave2_fit_base", (1, 2, 3), command("s26_trackers", "train_motip", MOTIP_BASE, "1,2,3", ddp=3, master_port=29611), None))
    if not (RUN / "motip_fit" / MOTIP_OUR / "final.json").is_file():
        wave2_jobs.append((f"s26_wave2_fit_our", (4, 6, 7), command("s26_trackers", "train_motip", MOTIP_OUR, "4,6,7", ddp=3, master_port=29612), None))
    if wave2_jobs:
        parallel(wave2_jobs)

    # Calibrate MOTIP arms (GPUs 1 & 2 concurrently)
    cal2_jobs = []
    for gpu, arm in zip((1, 2), (MOTIP_BASE, MOTIP_OUR)):
        if not (RUN / "calibration" / arm / "summary.json").is_file():
            cal2_jobs.append((f"s26_wave2_cal_{arm.lower()}", (gpu,), command("s26_trackers", "calibrate", arm, gpu), None))
    if cal2_jobs:
        parallel(cal2_jobs)

    # Eval val25 MOTIP arms (GPUs 1 & 2 concurrently)
    eval2_jobs = []
    for gpu, arm in zip((1, 2), (MOTIP_BASE, MOTIP_OUR)):
        if not (RUN / f"{arm}_val_receipt.json").is_file():
            eval2_jobs.append((f"s26_wave2_eval_{arm.lower()}", (gpu,), command("s26_trackers", "eval", arm, gpu, *val_seqs), None))
    if eval2_jobs:
        parallel(eval2_jobs)
    for arm in (MOTIP_BASE, MOTIP_OUR):
        if not (RUN / f"{arm}_val_receipt.json").is_file():
            root = RUN / "val_trackers" / arm
            write(
                RUN / f"{arm}_val_receipt.json",
                dict(arm=arm, gt_read=False, calibration=read(RUN / "calibration" / arm / "summary.json")["selected"], sequences={s: read(root / f"{s}.json") for s in val_seqs}),
            )

    # --- Physical GPU 1 Online Batch=1 End-to-End Frontier Profiling (all 7 arms sequentially on GPU 1) ---
    for arm in ALL_ARMS:
        if not (RUN / "efficiency" / f"{arm}.json").is_file():
            launch(f"s26_profile_{arm.lower()}", (1,), command("s26_trackers", "profile", arm, 1))

    # --- CPU TrackEval + CLEAR + Stage D Gates ---
    if not (RUN / "official/stage_c/bundle.json").is_file():
        cpu("stage_c_official", command("s26_scoring", "stage_c", python=SCORER))
    if not (RUN / "stage_d_gates.json").is_file():
        cpu("stage_d_gates", command("s26_scoring", "gates", python=SCORER))


def main():
    stage_a()
    gate = stage_b()
    if gate["status"] == "DETECTOR_GATE_NOT_MET":
        write(RUN / "terminal.json", dict(outcome="DETECTOR_GATE_NOT_MET", ended_at=now(), resources=resources(), storage=disk_usage(fresh=True), failure=None))
    else:
        stage_c()
        d_gates = read(RUN / "stage_d_gates.json")
        write(RUN / "terminal.json", dict(outcome=f"COMPLETED_{d_gates['status']}", ended_at=now(), resources=resources(), storage=disk_usage(fresh=True), failure=None))
    cpu("stage_e_report", command("s26_report", "finalize"))
    cpu("stage_e_verify", command("verify_s26_report"))
    print("S26 pipeline stopped cleanly at Stage E.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", nargs="?", default="all", choices=("all", "stage_a", "stage_b", "stage_c", "report"))
    s = p.parse_args().stage
    if s == "stage_a":
        stage_a()
    elif s == "stage_b":
        stage_b()
    elif s == "stage_c":
        stage_c()
    elif s == "report":
        cpu("stage_e_report", command("s26_report", "finalize"))
        cpu("stage_e_verify", command("verify_s26_report"))
    else:
        main()
