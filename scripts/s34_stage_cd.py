#!/usr/bin/env python3
"""S34 Stage C & D controller: Part 1C (FLOPs/FPS), Part 1D (figures), and Part 2 (CPU backup)."""

from s34_common import RUN, command, freeze, guard, now, write


def main():
    g = guard()

    # Stage C: Part 1C (FLOPs CPU + FDTA FLOPs GPU1 + MOT17/SportsMOT FPS GPU1) + Part 1D (6 figures)
    write(RUN / "status.json", dict(stage="C_RUNNING", at=now()))
    freeze("stage_c", dict(mot17_seq="MOT17-11-FRCNN", sportsmot_seq="v_00HRwkvvjtQ_c011", figures=6))

    if not (RUN / "part1c/flops_mot.json").exists():
        g.cpu("stage_c_flops_mot", command("s34_profile", "flops_mot", mode="mot"))
    if not (RUN / "part1c/flops_fdta.json").exists():
        g.launch("s34_c_flops_fdta_gpu1_v3", (1,), command("s34_profile", "flops_fdta", "--physical", "1", mode="fdta"), None)
    if not (RUN / "part1c/fps_mot17_sports.json").exists():
        g.launch("s34_c_fps_mot17_sports_gpu1_v2", (1,), command("s34_profile", "fps_mot17_sports", "--physical", "1", mode="mot"), None)
    if not (RUN / "figures_manifest.json").exists():
        g.launch("s34_c_figures_gpu1_v2", (1,), command("s34_figures", mode="mot"), None)
    write(RUN / "status.json", dict(stage="C_COMPLETED", at=now(), usage=g.resources()))

    # Stage D: Part 2 CPU-only secondary backup packaging & verification
    write(RUN / "status.json", dict(stage="D_BACKUP_RUNNING", at=now()))
    freeze("stage_d", dict(backup_dir="/media/imc/data/mot-data/backups/thesis_convergence_20261212"))
    g.cpu("stage_d_backup", command("s34_backup", mode="mot"))
    write(RUN / "status.json", dict(stage="D_COMPLETED", at=now(), usage=g.resources(), disk=g.disk_usage(fresh=True)))
    print("S34 Stages C & D COMPLETED", g.resources(), flush=True)


if __name__ == "__main__":
    main()
