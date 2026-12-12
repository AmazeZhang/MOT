#!/usr/bin/env python3
"""S34 Stage B controller: run Part 1A (4 ablation arms) + Part 1B (2 seed 13 strict arms) on GPUs {1,2,3,4,6,7} and score."""

from s34_common import RUN, command, freeze, guard, now, write


def main():
    g = guard()
    write(RUN / "status.json", dict(stage="B_RUNNING", at=now()))
    freeze(
        "stage_b",
        dict(
            part1a_arms=["PAFPN_MASK_ONLY_K3", "PAFPN_QMEM_ONLY_K0", "PAFPN_B2_K1", "PAFPN_B2_K5"],
            part1a_seed=73,
            part1b_arms=["B1_PAFPN_RT", "B2_PAFPN_RT"],
            part1b_seed=13,
            calibration_policy="STRICT_HIGH_EMIT",
        ),
    )

    jobs = [
        ("s34_b_mask_only_k3_s73", (1,), command("s34_worker_b", "ablation_arm", "--arm", "PAFPN_MASK_ONLY_K3", "--physical", "1"), None),
        ("s34_b_qmem_only_k0_s73", (2,), command("s34_worker_b", "ablation_arm", "--arm", "PAFPN_QMEM_ONLY_K0", "--physical", "2"), None),
        ("s34_b_k1_s73", (3,), command("s34_worker_b", "ablation_arm", "--arm", "PAFPN_B2_K1", "--physical", "3"), None),
        ("s34_b_k5_s73", (4,), command("s34_worker_b", "ablation_arm", "--arm", "PAFPN_B2_K5", "--physical", "4"), None),
        ("s34_b_s13_strict_b1", (6,), command("s34_worker_b", "seed13_strict", "--arm", "B1_PAFPN_RT", "--physical", "6"), None),
        ("s34_b_s13_strict_b2", (7,), command("s34_worker_b", "seed13_strict", "--arm", "B2_PAFPN_RT", "--physical", "7"), None),
    ]
    g.parallel(jobs)

    write(RUN / "status.json", dict(stage="B_SCORING", at=now()))
    g.cpu("stage_b_scoring", command("s34_worker_b", "score_stage_b", mode="scorer"))
    write(RUN / "status.json", dict(stage="B_COMPLETED", at=now(), usage=g.resources()))
    print("S34 Stage B COMPLETED", g.resources(), flush=True)


if __name__ == "__main__":
    main()
