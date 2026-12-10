"""S30 v2 autonomous controller: Stage A0 -> A1 -> B -> C -> D -> E then stop (no commit/push)."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import threading
import traceback

from s30_v2_common import DATA, GPU, MOT, ROOT, RUN, S26, SCORER, command, freeze, guard, now, read, sha, spec, write
from s30_v2_stage_a import run_a0_and_a1


def status(stage, **extra):
    write(RUN / "status.json", dict(stage=stage, at=now(), status="RUNNING", **extra))


def cpu(label, module, *args, env_type="mot"):
    py = SCORER if env_type == "scorer" else MOT
    # Note: sam=True CPU checks run via SAM python.
    from s30_v2_common import SAM

    if env_type == "sam":
        py = SAM
    argv = [str(py), str(ROOT / "scripts" / f"{module}.py"), *map(str, args)]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=str(ROOT / "scripts"),
    )
    import subprocess

    with (RUN / f"{label}.log").open("xb") as out:
        subprocess.run(argv, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)


def cpu_sam(label, module, *args):
    cpu(label, module, *args, env_type="sam")


def cpu_scorer(label, module, *args):
    cpu(label, module, *args, env_type="scorer")


def prepare_memory(stack):
    pre = read(RUN / "preflight.json")
    s24_root = DATA / "runs/s24_recal_test35_and_sportsmot_20261208"
    bindings, estimated = {}, 0
    for scope in ("sports_train", "sports_val"):
        bindings[scope] = {}
        for seq in sorted(pre["sequences"][scope]):
            old = read(s24_root / "external" / scope / "s21/detections" / seq / "summary.json")
            if old["gt_read"] or old["checkpoint_sha256"] != pre["detector_s21"]["sha256"]:
                raise RuntimeError("Sports feature sizing source mismatch")
            estimated += old["boxes"] * 256 * 49 * 2
            fd = os.memfd_create(f"s30v2-{scope}-{seq}", os.MFD_CLOEXEC)
            stack.callback(os.close, fd)
            bindings[scope][seq] = f"/proc/{os.getpid()}/fd/{fd}"
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    if available < estimated * 1.2 + 128 * (2 ** 30):
        raise RuntimeError(f"Insufficient RAM for transient Sports ROI cache: avail={available}, need={estimated * 1.2}")
    record = dict(
        at=now(),
        bindings=bindings,
        estimated_roi_bytes=estimated,
        available_memory_bytes=available,
        reason="Exact float16 ROI features exceed 35 GiB disk cap; same anonymous-RAM method as S24",
    )
    write(RUN / "sports_feature_memory_lock.json", record)
    return record


def stage_b(g, stack):
    audit = read(RUN / "teacher_mask_audit.json")
    limit = float(spec()["stages"]["A1_teacher_mask_audit"]["gate"]["projected_stage_b_combined_wall_hours_max"])
    budget = dict(
        at=now(),
        mask_hours=audit["projected_mask_stage_b_hours"],
        feature_hours=audit["projected_feature_stage_b_hours"],
        total_hours=audit["projected_combined_stage_b_hours"],
        limit_hours=limit,
        status="PASS" if audit["projected_combined_stage_b_hours"] <= limit else "FAIL",
    )
    write(RUN / "stage_b_budget_gate.json", budget)
    if budget["status"] != "PASS":
        raise RuntimeError("STAGE_B_COMBINED_EXTRACTION_BUDGET_GATE_NOT_MET")

    status("B_OFFLINE_EXTRACTION")
    pre = read(RUN / "preflight.json")
    memory = prepare_memory(stack)
    for scope in ("sports_train", "sports_val"):
        names = pre["sequences"][scope]
        jobs = [
            (f"s30_v2_b_feat_{scope}_gpu{c}_v1", (c,), command("s30_v2_features", "--scope", scope, "--sequences", ",".join(seqs), "--physical", c), None)
            for c, seqs in g.distribute(names, weight_fn=lambda s: names[s]["frames"]).items()
        ]
        g.parallel(jobs)

    total = 0
    for scope in ("sports_train", "sports_val"):
        for seq, meta in pre["sequences"][scope].items():
            folder = RUN / "sports_features" / scope / seq
            rec = read(folder / "summary.json")
            if rec["gt_read"] or rec["frames"] != meta["frames"]:
                raise RuntimeError("Sports feature coverage mismatch")
            for filename, wanted in rec["sha256"].items():
                if sha(folder / filename) != wanted:
                    raise RuntimeError(f"Sports feature SHA mismatch: {scope}/{seq}/{filename}")
            total += rec["boxes"]
    write(RUN / "sports_feature_gate.json", dict(status="PASS", sequences=90, boxes=total, gt_read=False, roi_bytes=total * 256 * 49 * 2))

    masks = []
    for scope in ("dance_train", "sports_train"):
        masks.extend((scope, seq) for seq in pre["sequences"][scope])
    masks += list(map(tuple, pre["alignment_val"]))

    pending = []
    for scope, seq in masks:
        prior = RUN / "a1_masks" / scope / seq
        if scope == "dance_train" and (prior / "summary.json").exists():
            dest = RUN / "masks" / scope / seq
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(prior, target_is_directory=True)
        else:
            pending.append((scope, seq))

    shards = g.distribute(pending, weight_fn=lambda pair: pre["sequences"][pair[0]][pair[1]]["frames"])
    cancel = threading.Event()

    def shard(card, pairs):
        for scope, seq in pairs:
            g.launch(
                f"s30_v2_b_mask_{scope}_{seq}_v1",
                (card,),
                command("s30_v2_masks", "extract", "--physical", card, "--scope", scope, "--sequence", seq, sam=True),
                cancel_event=cancel,
            )

    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        futures = [pool.submit(shard, card, pairs) for card, pairs in shards.items()]
        for fut in futures:
            fut.result()

    for scope, seq in masks:
        rec = read(RUN / "masks" / scope / seq / "summary.json")
        meta = pre["sequences"][scope][seq]
        if rec["frames"] != meta["frames"] or rec["supervised_frames"] != (meta["frames"] + 1) // 2 or rec["peak_vram_gib"] > 18.0:
            raise RuntimeError(f"Full SAM2 mask coverage/memory gate failed on {scope}/{seq}")
        if sha(RUN / "masks" / scope / seq / "masks.npz") != rec["mask_sha256"]:
            raise RuntimeError(f"SAM2 targets checksum mismatch on {scope}/{seq}")
    write(
        RUN / "stage_b_gate.json",
        dict(status="PASS", train_sequences=85, diagnostic_val_sequences=11, feature_sequences=90, masks_coverage="100% supervised odd frames", memory=memory),
    )


def stage_c(g):
    status("C_STUDENT_TRAINING_EVALUATION")
    freeze(
        "c_runtime",
        dict(
            seeds=[13, 37, 73],
            epochs=6,
            student_inference_sam2=False,
            calibration="STRICT_HIGH_EMIT; train-only reserved tails",
            checkpoint="fixed final epoch6 only",
        ),
    )
    conditions = [("sports", target, s) for target in ("B1", "Y2", "SAM2") for s in (13, 37, 73)] + [("dance", "SAM2", s) for s in (13, 37, 73)]
    jobs = []
    for index, (domain, target, seed) in enumerate(conditions):
        card = GPU[index % 6]
        jobs.append(
            (
                f"s30_v2_c_{domain}_{target}_s{seed}_v1",
                (card,),
                command("s30_v2_student", "fit_eval", "--domain", domain, "--target", target, "--seed", seed, "--physical", card),
                None,
            )
        )
        if len(jobs) == 6:
            g.parallel(jobs)
            jobs = []
    if jobs:
        g.parallel(jobs)

    g.launch("s30_v2_c_sports_controls_v1", (1,), command("s30_v2_student", "controls", "--physical", 1))
    for seed in (13, 37, 73):
        g.launch(f"s30_v2_c_dance_profile_s{seed}_v1", (1,), command("s30_v2_student", "profile", "--seed", seed, "--physical", 1))
    cpu_scorer("c_official", "s30_v2_scoring", "students")
    cpu_scorer("c_decision", "s30_v2_scoring", "decisions")


def stage_d(g):
    status("D_ALIGNMENT_TEACHER_AND_CONDITIONAL_TEST35")
    freeze(
        "d_runtime",
        dict(
            auroc_reference="SAM2 soft cell>=0.50",
            teacher="causal 150-frame chunks with previous-frame mask carry; IoU>=0.30, new>=0.60, max_age=30",
            test35="conditional gate only under submissions/s30_v2; never upload",
        ),
    )
    g.launch("s30_v2_d_alignment_v1", (1,), command("s30_v2_alignment", "--physical", 1))
    cpu_scorer("d_decision", "s30_v2_scoring", "decisions")

    pre = read(RUN / "preflight.json")
    first = min(pre["sequences"]["dance_val"])
    g.launch("s30_v2_d_teacher_profile_v1", (1,), command("s30_v2_teacher", "--sequences", first, "--physical", 1, "--profile", sam=True))
    rec = read(RUN / "teacher_profile" / f"{first}.json")
    rate = rec["elapsed_seconds"] / rec["frames"]
    sequences = sorted(pre["sequences"]["dance_val"])
    projected = sum(m["frames"] for m in pre["sequences"]["dance_val"].values()) * rate / 6 / 3600 * 1.15
    if projected > 2.0:
        sequences = sequences[:10]
    write(
        RUN / "teacher_scope_lock.json",
        dict(at=now(), sequences=sequences, full25_projection_hours=projected, rule="full25 unless six-card 15% margin estimate > 2.0h, then first 10", score_seen=False),
    )
    dest = RUN / "teacher_trackers"
    dest.mkdir()
    for ext in ("txt", "json"):
        shutil.copyfile(RUN / "teacher_profile" / f"{first}.{ext}", dest / f"{first}.{ext}")
    shards = g.distribute(sequences[1:], weight_fn=lambda s: pre["sequences"]["dance_val"][s]["frames"])
    g.parallel(
        [
            (f"s30_v2_d_teacher_gpu{c}_v1", (c,), command("s30_v2_teacher", "--sequences", ",".join(names), "--physical", c, sam=True), None)
            for c, names in shards.items()
        ]
    )
    cpu_scorer("d_teacher_official", "s30_v2_scoring", "teacher")

    if read(RUN / "decision.json")["test35_packaging_trigger"]:
        g.parallel(
            [
                (f"s30_v2_d_test35_s{s}_v1", (c,), command("s30_v2_test", "rollout", "--seed", s, "--physical", c), None)
                for s, c in zip((13, 37, 73), GPU)
            ]
        )
        cpu("d_test35_package", "s30_v2_test", "package")
    else:
        write(RUN / "test35_submissions.json", dict(status="NOT_TRIGGERED", reason="val25/repair trigger gate not met", uploaded=False))


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only controller required")
    RUN.mkdir(parents=True, exist_ok=True)
    g = guard()
    failure = None

    def cpu_runner(label, module, *args, sam=False):
        cpu(label, module, *args, env_type="sam" if sam else "mot")

    with ExitStack() as stack:
        try:
            audit = run_a0_and_a1(g, cpu_runner)
            if audit["status"] != "PASS":
                raise RuntimeError("A1_TEACHER_MASK_GATE_NOT_MET")
            freeze(
                "b_runtime",
                dict(
                    mask_audit_sha256=sha(RUN / "teacher_mask_audit.json"),
                    storage="exact float16 anonymous RAM for Sports ROI; persistent compact masks/detection/index/metrics",
                ),
            )
            stage_b(g, stack)
            stage_c(g)
            stage_d(g)
        except BaseException as exc:
            failure = dict(at=now(), error=repr(exc), traceback=traceback.format_exc())
            write(RUN / "pipeline_failure_v1.json", failure)
        finally:
            write(
                RUN / "execution_terminal.json",
                dict(
                    status="STOPPED_GATE_OR_FAILURE" if failure else "COMPLETED",
                    at=now(),
                    failure=failure,
                    usage=g.resources(),
                    disk=g.disk_usage(fresh=True),
                    next="Stage E report export and fresh semantic audit then stop; no automatic commit/push",
                ),
            )
            cpu("e_report", "s30_v2_report")
    write(RUN / "status.json", dict(stage="E_EXPORTED_STOPPED", status="PARTIAL" if failure else "COMPLETED", at=now()))


if __name__ == "__main__":
    main()
