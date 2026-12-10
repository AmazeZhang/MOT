"""CPU-only official S30 v2 closed-loop scoring and frozen decision arithmetic."""
import argparse
import os
from pathlib import Path
import statistics

from s30_v2_common import RUN, S27, now, read, sha, write


def score_students():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Scoring requires CPU only")
    from run_s15_motip import evaluate_trackers

    pre = read(RUN / "preflight.json")
    bundles = {}
    for domain, scope in (("sports", "sports_val"), ("dance", "dance_val")):
        root = RUN / "score_inputs" / domain
        root.mkdir(parents=True, exist_ok=False)
        receipts, mapping = {}, {}
        targets = ("B1", "Y2", "SAM2") if domain == "sports" else ("SAM2",)
        for target in targets:
            arm = "B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT"
            for seed in (13, 37, 73):
                name = f"{target}_s{seed}"
                source = RUN / "students" / domain / target / f"seed{seed}"
                rec = read(source / "evaluation_receipt.json")
                if rec["gt_read"] or rec["sam2_runtime_calls"] != 0 or set(rec["sequences"]) != set(pre["sequences"][scope]):
                    raise RuntimeError("Student evaluation coverage/GT boundary failed")
                folder = source / "val_trackers" / arm
                for seq, row in rec["sequences"].items():
                    if sha(folder / f"{seq}.txt") != row["sha256"]:
                        raise RuntimeError("Student trajectory changed")
                (root / name).symlink_to(folder, target_is_directory=True)
                receipts[name] = rec
                mapping[name] = dict(condition={"B1": "B1_PAFPN_RT", "Y2": "B2_PAFPN_RT_Y2", "SAM2": "B2_PAFPN_RT_SAM2_DISTILL"}[target], seed=seed)
        if domain == "sports":
            for arm in ("B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED"):
                folder = RUN / "sports_controls" / arm
                rec = read(folder / "receipt.json")
                if rec["gt_read"] or set(rec["sequences"]) != set(pre["sequences"][scope]):
                    raise RuntimeError("Control coverage mismatch")
                for seq, row in rec["sequences"].items():
                    if sha(folder / f"{seq}.txt") != row["sha256"]:
                        raise RuntimeError("Control trajectory changed")
                (root / arm).symlink_to(folder, target_is_directory=True)
                receipts[arm] = rec
                mapping[arm] = dict(condition=arm, seed=0)

        names = sorted(receipts)
        sequences = sorted(pre["sequences"][scope])
        strata = {sport: [s for s in sequences if pre["sequences"][scope][s]["sport"] == sport] for sport in ("basketball", "football", "volleyball")} if domain == "sports" else None
        scores = evaluate_trackers(root, names, sequences, RUN / "official" / domain, data_root=Path(pre["sequences"][scope][sequences[0]]["path"]).parent, strata=strata)
        reused = {}
        if domain == "dance":
            old = read(S27 / "official/stage_b/bundle.json")
            for name, data in old["scores"].items():
                if name == "B0_KALMAN_MATCHED" or name == "B0_OCSORT_USEBYTE" or name.startswith(("B1_PAFPN_RT", "B2_PAFPN_RT")):
                    arm = "B1_PAFPN_RT" if name.startswith("B1") else "B2_PAFPN_RT_Y2" if name.startswith("B2") else name
                    seed = int(name.rsplit("_s", 1)[1]) if "_s" in name else 0
                    mapped = ("B1" if arm.startswith("B1") else "Y2") + f"_s{seed}" if seed else name
                    scores[mapped] = data
                    mapping[mapped] = dict(condition=arm, seed=seed)
                    reused[mapped] = dict(
                        path=str(S27 / "official/stage_b/bundle.json"),
                        sha256=sha(S27 / "official/stage_b/bundle.json"),
                        locator=f"scores/{name}",
                        limitation="seed13 retains S26 non-strict calibration; seeds37/73 and new SAM2 use S27 STRICT_HIGH_EMIT",
                    )
        bundle = dict(
            scores=scores,
            identities=mapping,
            receipts=receipts,
            reused=reused,
            sequences=sequences,
            frames=sum(m["frames"] for m in pre["sequences"][scope].values()),
            strata=strata,
        )
        write(RUN / "official" / domain / "bundle.json", bundle)
        bundles[domain] = bundle
    write(RUN / "student_scores.json", dict(at=now(), domains=bundles))


def decisions():
    sport = read(RUN / "official/sports/bundle.json")["scores"]
    dance = read(RUN / "official/dance/bundle.json")["scores"]
    seeds = (13, 37, 73)
    h = lambda scores, arm, seed, scope=None: scores[f"{arm}_s{seed}"]["strata"][scope]["HOTA"] if scope else scores[f"{arm}_s{seed}"]["COMBINED_SEQ"]["HOTA"]
    mean = statistics.mean

    vol_y2 = [h(sport, "SAM2", s, "volleyball") - h(sport, "Y2", s, "volleyball") for s in seeds]
    vol_b1 = [h(sport, "SAM2", s, "volleyball") - h(sport, "B1", s, "volleyball") for s in seeds]
    all_b1 = [h(sport, "SAM2", s) - h(sport, "B1", s) for s in seeds]
    all_y2 = [h(sport, "SAM2", s) - h(sport, "Y2", s) for s in seeds]
    c1 = dict(
        volleyball_mean_delta_vs_y2_ge_080=mean(vol_y2) >= 0.8,
        volleyball_3of3_positive_vs_y2=all(v > 0 for v in vol_y2),
        volleyball_mean_vs_b1_ge_minus015=mean(vol_b1) >= -0.15,
        overall_3of3_positive_vs_b1=all(v > 0 for v in all_b1),
        overall_mean_vs_y2_ge_030=mean(all_y2) >= 0.3,
    )
    repair = all(c1.values())
    dh = [h(dance, "SAM2", s) for s in seeds]
    db = [h(dance, "SAM2", s) - h(dance, "B1", s) for s in seeds]
    profiles = [read(RUN / "students/dance/SAM2" / f"seed{s}/efficiency/B2_PAFPN_RT.json") for s in seeds]
    speed = all(r["fps"] >= 18.0 for r in profiles)
    align = read(RUN / "visibility_alignment.json") if (RUN / "visibility_alignment.json").is_file() else None
    mech = align["gates"] if align else None
    improved = mean(dh) >= 60.1 and mean(db) >= 2.5 and all(v > 0 for v in db) and speed
    parity = repair and mean(dh) >= 59.5 and speed and bool(align and align["all_primary_metrics_better"])
    trigger = mean(dh) >= 59.5 and (mean(dh) >= 59.607 or repair)

    decision = dict(
        at=now(),
        claim1_pass=repair,
        claim1_gates=c1,
        volleyball_delta_y2=vol_y2,
        volleyball_delta_b1=vol_b1,
        sports_overall_delta_b1=all_b1,
        sports_overall_delta_y2=all_y2,
        dance_hota=dh,
        dance_delta_b1=db,
        dance_mean_hota=mean(dh),
        dance_mean_delta_b1=mean(db),
        gpu1_fps=[r["fps"] for r in profiles],
        speed_pass=speed,
        claim2="PASS_IMPROVED" if improved else "PASS_PARITY_WITH_VOLLEYBALL_REPAIR" if parity else "NOT_MET",
        claim3_gates=mech,
        test35_packaging_trigger=trigger,
        independent_reproduction=False,
        next="STOP_STAGE_E; research-side review only; no rescue tuning",
    )
    write(RUN / "decision.json", decision)
    return decision


def teacher():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Scoring requires CPU only")
    from run_s15_motip import evaluate_trackers

    pre = read(RUN / "preflight.json")
    scope = read(RUN / "teacher_scope_lock.json")["sequences"]
    root = RUN / "teacher_score_input"
    root.mkdir()
    name = "TEACHER_YOLOX_SAM2_REF"
    (root / name).symlink_to(RUN / "teacher_trackers", target_is_directory=True)
    for seq in scope:
        rec = read(RUN / "teacher_trackers" / f"{seq}.json")
        if rec["gt_read"] or sha(RUN / "teacher_trackers" / f"{seq}.txt") != rec["sha256"]:
            raise RuntimeError("Teacher receipt mismatch")
    scores = evaluate_trackers(root, [name], scope, RUN / "official/teacher", data_root=Path(pre["sequences"]["dance_val"][scope[0]]["path"]).parent)
    write(
        RUN / "official/teacher/bundle.json",
        dict(
            scores=scores,
            sequences=scope,
            frames=sum(pre["sequences"]["dance_val"][s]["frames"] for s in scope),
            claim_boundary="zero-GT custom SAM2 reference, not proven upper bound or official SAM2MOT reproduction",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["students", "decisions", "teacher"])
    a = p.parse_args()
    {"students": score_students, "decisions": decisions, "teacher": teacher}[a.action]()
