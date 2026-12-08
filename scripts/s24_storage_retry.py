#!/usr/bin/env python3
"""Resume S24 SportsMOT with anonymous memory for exact, transient token arrays."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import shutil

import numpy as np

import s24_assets as assets
import s24_guard as guard
import s24_transfer as transfer

GIB = 1 << 30
RAM_RESERVE = 64 * GIB
RUN = assets.RUN
RETRY = RUN / "sports_storage_v2_lock.json"
REPORT = assets.ROOT / assets.SPEC["report_directory"]
V1_VAL_LIMIT = "SportsMOT val45 embeddings exceed the S24 data disk cap"
V1_TRAIN_LIMIT = "SportsMOT train45 embedding cache exceeds data budget even after releasing val45 features"


def available_memory():
    lines = Path("/proc/meminfo").read_text().splitlines()
    return next(
        int(line.split()[1]) * 1024
        for line in lines
        if line.startswith("MemAvailable:")
    )


def reuse_detections(scope, detector):
    path = RUN / f"{scope}_{detector}_detect_v1_coverage.json"
    receipt = assets.read(path)
    wanted = assets.metadata(scope)
    if (
        receipt["status"] != "COMPLETE"
        or receipt["gt_read"]
        or set(receipt["sequences"]) != set(wanted)
    ):
        raise RuntimeError("storage retry requires complete frozen detector coverage")
    for name, wrapper in receipt["sequences"].items():
        record = wrapper["detection"]
        source = Path(record["path"])
        if (
            record["detector"] != detector
            or record["gt_read"]
            or record["frames"] != wanted[name]["frames"]
            or assets.sha256_file(source) != record["sha256"]
        ):
            raise RuntimeError(
                f"storage retry detector receipt changed for {scope}/{name}"
            )
    return receipt, assets.sha256_file(path)


def allocate_memory(stack, split_receipts):
    mapping = {}
    for scope, receipt in split_receipts.items():
        mapping[scope] = {}
        for seq in receipt["sequences"]:
            fd = os.memfd_create(f"s24-{scope}-{seq}", os.MFD_CLOEXEC)
            stack.callback(os.close, fd)
            mapping[scope][seq] = f"/proc/{os.getpid()}/fd/{fd}"
    return mapping


def extract_worker(scope, detector, physical, sequences):
    locked = assets.read(RETRY)
    if detector != locked["detector"] or set(sequences) - set(
        locked["bindings"][scope]
    ):
        raise RuntimeError("transient feature extraction differs from its locked scope")
    original = np.lib.format.open_memmap
    folder = assets.external_root(scope, detector) / "tokens"

    def memory_array(filename, *args, **kwargs):
        path = Path(filename)
        if path.parent.parent != folder or path.name != "tokens.partial.npy":
            raise RuntimeError("unexpected location for a transient feature array")
        path.symlink_to(locked["bindings"][scope][path.parent.name])
        return original(filename, *args, **kwargs)

    np.lib.format.open_memmap = memory_array
    try:
        assets.extract(scope, detector, physical, sequences)
    finally:
        np.lib.format.open_memmap = original


@contextmanager
def memory_guards():
    original = guard.assert_budget

    def assert_budget():
        original()
        if available_memory() < RAM_RESERVE:
            raise RuntimeError(
                "S24 transient features reached the system memory reserve"
            )

    guard.assert_budget = assert_budget
    transfer.assert_budget = assert_budget
    try:
        yield
    finally:
        guard.assert_budget = original
        transfer.assert_budget = original


def extract_scope(scope, detector):
    original = transfer.command

    def runtime_command(module, *args, **kwargs):
        if module == "s24_assets" and args[0] == "extract":
            return original("s24_storage_retry", *args, **kwargs)
        return original(module, *args, **kwargs)

    transfer.command = runtime_command
    try:
        return transfer.launch_assets(scope, detector, "extract", "v2")
    finally:
        transfer.command = original


def archive_v1(terminal, archived):
    archived.mkdir(exist_ok=True, parents=True)
    shutil.move(str(REPORT), str(archived / "report"))
    for name in ("pipeline_result.json", "stage_e_report.log"):
        (RUN / name).rename(archived / name)
    if assets.read(archived / "pipeline_result.json") != terminal:
        raise RuntimeError("first terminal result changed during storage recovery")


def execute():
    with (RUN / ".transfer.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        terminal_path = RUN / "pipeline_result.json"
        terminal = assets.read(terminal_path)
        frozen = terminal["stages"]
        stop = frozen["D"].get("reason")
        if (
            stop not in (V1_VAL_LIMIT, V1_TRAIN_LIMIT)
            or terminal["status"] != "PARTIAL"
            or RETRY.exists()
        ):
            raise RuntimeError(
                "retry is limited to the first blocked SportsMOT token storage attempt"
            )
        if (
            frozen["B"]["status"] != "COMPLETED"
            or frozen["C"]["status"] != "COMPLETED"
            or not (REPORT / "artifacts.json").is_file()
        ):
            raise RuntimeError(
                "first attempt report and completed B/C receipts are required"
            )
        guard.assert_budget()
        phase2_lock = assets.read(RUN / "phase2_runtime_lock.json")
        if (
            phase2_lock["source_artifact_compatibility_repairs"] + 1
            > guard.BUDGET["compatibility_repair_budget"]
        ):
            raise RuntimeError(
                "storage recovery would exceed the compatibility repair budget"
            )
        for name, digest in phase2_lock["source_sha256"].items():
            if (
                assets.sha256_file(assets.ROOT / name) != digest
                or assets.sha256_file(RUN / "phase2_sources" / name) != digest
            ):
                raise RuntimeError(
                    f"running Phase 2 source changed before storage recovery: {name}"
                )
        selection = assets.read(RUN / "sports_detector_gate.json")
        detector, policy = selection["selected"], frozen["B"]["selected"]
        missing_zero_shot = stop == V1_VAL_LIMIT
        scopes = (
            ("sports_val", "sports_train") if missing_zero_shot else ("sports_train",)
        )
        all_detections = {
            scope: reuse_detections(scope, detector)
            for scope in ("sports_val", "sports_train")
        }
        missing = {scope: all_detections[scope][0] for scope in scopes}
        sizes = {scope: transfer.estimate_tokens(scope, detector) for scope in missing}
        projected = sum(sizes.values())
        memory_at_start = available_memory()
        if projected + RAM_RESERVE >= memory_at_start:
            raise RuntimeError(
                "exact SportsMOT buffers exceed available RAM and the system reserve"
            )
        first_sha = assets.sha256_file(terminal_path)
        archived = RUN / "failed_attempts" / "sports_storage_v1"
        snap = RUN / "phase2_sources" / "scripts" / "s24_storage_retry.py"
        shutil.copyfile(__file__, snap)
        status = None
        error = None
        zero_shot = not missing_zero_shot
        with ExitStack() as memory, memory_guards():
            bindings = allocate_memory(memory, missing)
            guard.write_record(
                RETRY,
                dict(
                    attempt="s24_sports_storage_v2",
                    parent_attempt_sha256=first_sha,
                    prior_status=frozen["D"],
                    source_sha256=assets.sha256_file(snap),
                    selection_sha256=assets.sha256_file(
                        RUN / "sports_detector_gate.json"
                    ),
                    reused_detection_coverage={
                        scope: row[1] for scope, row in all_detections.items()
                    },
                    bindings=bindings,
                    projected_buffer_bytes=sizes,
                    memory_available_bytes_at_start=memory_at_start,
                    memory_reserve_bytes=RAM_RESERVE,
                    detector=detector,
                    preset=policy,
                    created_at=assets.now(),
                    compatibility_repair=2,
                    feature_storage="anonymous volatile memory with unchanged NPY dtype and layout",
                    scientific_inputs_changed=False,
                    viewed_before_repair=[
                        "Stage B results",
                        "test35 receipts",
                        "SportsMOT detector gate",
                    ],
                ),
            )
            try:
                if missing_zero_shot:
                    extract_scope("sports_val", detector)
                    transfer.plan_rollouts(
                        assets.EXT_ARMS,
                        "sports_val",
                        policy,
                        "dance",
                        detector,
                        "sports_zero",
                    )
                    guard.run_cpu(
                        guard.command(
                            "export_s24", "sports_zero", python=assets.SCORER
                        ),
                        "sports_zero_official",
                    )
                    zero_shot = True
                extract_scope("sports_train", detector)
                transfer.sports_training(detector)
                transfer.plan_rollouts(
                    transfer.INDOMAIN,
                    "sports_val",
                    policy,
                    "sports",
                    detector,
                    "sports_in",
                )
                guard.run_cpu(
                    guard.command("export_s24", "sports_in", python=assets.SCORER),
                    "sports_in_official",
                )
                status = "COMPLETED"
            except Exception as exc:
                status = (
                    "BLOCKED_RESOURCE_BUDGET"
                    if isinstance(exc, transfer.ResourceLimit)
                    else "FAILED"
                )
                error = str(exc)
            finally:
                for scope in scopes:
                    receipt = RUN / f"{scope}_{detector}_extract_v2_coverage.json"
                    if receipt.is_file():
                        transfer.release_tokens(
                            scope,
                            detector,
                            "Retire verified transient arrays at the end of storage v2",
                        )
        state = dict(
            status=status,
            reason=error,
            selection=selection,
            storage_retry="s24_sports_storage_v2",
            zero_shot_conditions=len(assets.EXT_ARMS) if zero_shot else 0,
            in_domain_conditions=len(transfer.INDOMAIN) if status == "COMPLETED" else 0,
            prior_terminal_path=str(archived / "pipeline_result.json"),
            prior_terminal_sha256=first_sha,
        )
        guard.write_record(RUN / "stage_d_storage_v2_result.json", state)
        archive_v1(terminal, archived)
        transfer.finish(frozen | {"D": state})
        guard.run_cpu(
            guard.command("s24_report", python=assets.SCORER),
            "stage_e_report",
            bounded=False,
        )
        if status != "COMPLETED":
            raise RuntimeError(f"SportsMOT storage retry ended with {status}: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("resume")
    worker = sub.add_parser("extract")
    worker.add_argument("scope", choices=("sports_val", "sports_train"))
    worker.add_argument("detector", choices=("coco", "s21"))
    worker.add_argument("physical", type=int)
    worker.add_argument("sequences", nargs="+")
    args = parser.parse_args()
    if args.action == "resume":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("storage retry controller must start with CUDA disabled")
        execute()
    else:
        extract_worker(args.scope, args.detector, args.physical, args.sequences)
