"""S32 end-to-end pipeline: Preflight -> Part 1 (MOT17 plain closure) -> Stage A2 check -> Stage E export."""
import os
import subprocess
import time

from s32_common import ROOT, RUN, command, guard, now, read, write


def run_cpu(label, module, *args, mode="mot"):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if mode == "mot":
        env["PYTHONPATH"] = f"{ROOT / 'scripts'}"
    with (RUN / f"{label}.log").open("xb") as log:
        subprocess.run(command(module, *args, mode=mode), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    t0 = time.monotonic()
    # Stage A1 preflight (skip mkdir only if preflight.json already exists from earlier attempt).
    if not (RUN / "preflight.json").exists():
        env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{ROOT / 'scripts'}", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run(command("s32_preflight"), cwd=ROOT, env=env0, check=True)
    write(RUN / "status.json", dict(stage="A1_MOT17_RUNNING", status="RUNNING", at=now()))

    g = guard()
    try:
        from s32_mot17 import execute as run_mot17
        run_mot17()

        write(RUN / "status.json", dict(stage="A2_SAM2MOT_CHECK", status="RUNNING", at=now()))
        run_cpu("stage_a2_sam2mot", "s32_sam2mot", mode="mot")

        u = g.disk_usage(fresh=True)
        res = g.resources()
        write(
            RUN / "execution_terminal.json",
            dict(
                status="PARTIAL_PART1_COMPLETED_PART2_BLOCKED",
                at=now(),
                blocker=read(RUN / "part2_sam2mot_blocker.json")["status"],
                usage=dict(wall_hours=res["wall_hours"], gpu_hours=res["gpu_hours"]),
                disk=dict(used_bytes=u["used_bytes"], free_bytes=u["free_bytes"]),
            ),
        )
        run_cpu("stage_e_report", "s32_report", mode="mot")
        write(RUN / "status.json", dict(stage="E_EXPORTED_STOPPED", status="PARTIAL_PART1_COMPLETED_PART2_BLOCKED", at=now()))
    except BaseException as exc:
        u = g.disk_usage(fresh=True)
        res = g.resources()
        write(
            RUN / "execution_terminal.json",
            dict(
                status="FAILED",
                at=now(),
                error=repr(exc),
                usage=dict(wall_hours=res["wall_hours"], gpu_hours=res["gpu_hours"]),
                disk=dict(used_bytes=u["used_bytes"], free_bytes=u["free_bytes"]),
            ),
        )
        write(RUN / "status.json", dict(stage="FAILED", status="FAILED", at=now(), error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
