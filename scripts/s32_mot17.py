"""S32 Part 1 orchestrator and CPU official TrackEval scorer for MOT17-val-half plain B1/B2 closure."""
import argparse
import os
from pathlib import Path
import statistics

from s32_common import GPU, ROOT, RUN, command, freeze, guard, now, read, sha, write


def execute():
    g = guard()
    freeze("a1_mot17_v2", choices=dict(tracker="PolicyTracker_STRICT_HIGH_EMIT", hybrid_oc=False, lanes=["transfer", "indomain"], controls=["B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED"]))
    # Launch shared controls on GPU 1 first (fast ~15s); preserve v1 failure in guards/.
    g.launch("s32_a1_mot17_controls_v2", (1,), command("s32_mot17_worker", "controls", "--physical", 1))

    # Launch all 6 transfer jobs concurrently across physical GPUs 1,2,3,4,6,7.
    g.parallel(
        [
            (
                f"s32_a1_transfer_{target}_s{seed}_v1",
                (c,),
                command("s32_mot17_worker", "head", "--lane", "transfer", "--target", target, "--seed", seed, "--physical", c),
                None,
            )
            for (target, seed), c in zip([(t, s) for t in ("B1", "Y2") for s in (13, 37, 73)], GPU)
        ]
    )

    # Launch all 6 in-domain training+calibration+eval jobs concurrently across physical GPUs 1,2,3,4,6,7.
    g.parallel(
        [
            (
                f"s32_a1_indomain_{target}_s{seed}_v1",
                (c,),
                command("s32_mot17_worker", "head", "--lane", "indomain", "--target", target, "--seed", seed, "--physical", c),
                None,
            )
            for (target, seed), c in zip([(t, s) for t in ("B1", "Y2") for s in (13, 37, 73)], GPU)
        ]
    )

    import subprocess

    write(RUN / "status.json", dict(stage="A1_MOT17_SCORING", status="RUNNING", at=now()))
    with (RUN / "a1_mot17_score.log").open("xb") as log:
        subprocess.run(
            command("s32_mot17", "score", mode="scorer"),
            cwd=ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{ROOT / 'scripts'}", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    write(RUN / "mot17_lane.json", dict(status="COMPLETED", at=now(), scored_groups=14, tracker="PolicyTracker_STRICT_HIGH_EMIT", hybrid_oc_used=False))
    print("S32 PART 1 MOT17 COMPLETED", flush=True)


def score():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only official MOT17 scoring")
    from run_s15_motip import evaluate_trackers
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace

    pre = read(RUN / "preflight.json")
    lock = pre["mot17_lock"]
    names = sorted(lock["sequences"]["val"])
    root = RUN / "score_inputs/mot17"
    root.mkdir(parents=True, exist_ok=False)
    identities = {}
    receipts = {}

    for lane in ("transfer", "indomain"):
        for target in ("B1", "Y2"):
            arm = "B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT"
            cond = ("B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT") + ("_TRANSFER" if lane == "transfer" else "_INDOMAIN")
            for seed in (13, 37, 73):
                name = f"{lane}_{target}_s{seed}"
                source = RUN / "mot17_heads" / lane / target / f"seed{seed}" / "plain"
                rec = read(source / "receipt.json")
                if rec["gt_read"] or rec["hybrid_oc_used"] or set(rec["sequences"]) != set(names):
                    raise RuntimeError(f"MOT17 rollout scope/safety violation: {name}")
                folder = source / "val_trackers" / arm
                for seq, row in rec["sequences"].items():
                    if sha(folder / f"{seq}.txt") != row["sha256"]:
                        raise RuntimeError(f"MOT17 trajectory hash mismatch: {name}/{seq}")
                (root / name).symlink_to(folder, target_is_directory=True)
                receipts[name] = rec
                identities[name] = dict(lane=lane, condition=cond, target=target, seed=seed)

    for condition in ("B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED"):
        folder = RUN / "mot17_controls" / condition
        rec = read(folder / "receipt.json")
        if rec["gt_read"] or rec["hybrid_oc_used"] or set(rec["sequences"]) != set(names):
            raise RuntimeError(f"MOT17 control scope/safety violation: {condition}")
        for seq, row in rec["sequences"].items():
            if sha(folder / f"{seq}.txt") != row["sha256"]:
                raise RuntimeError(f"MOT17 control trajectory hash mismatch: {condition}/{seq}")
        (root / condition).symlink_to(folder, target_is_directory=True)
        receipts[condition] = rec
        identities[condition] = dict(lane="shared_control", condition=condition, target="B0", seed=0)

    dest = RUN / "official/mot17"
    val_root = Path(lock["sequences"]["val"][names[0]]["path"]).parent
    scores = evaluate_trackers(root, sorted(identities), names, dest, data_root=val_root)
    dataset = trackeval_dataset(root, dest, data_root=val_root, conditions=sorted(identities))

    clear = {}
    clear_events = {}
    for name in sorted(identities):
        details = {}
        events = {}
        for seq in names:
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name, seq), "pedestrian")
            trace = clear_event_trace(data)
            rows = trace["idsw_events"]
            if len(rows) != scores[name]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError(f"CLEAR IDSW mismatch on {name}/{seq}")
            details[seq] = dict(
                idsw=len(rows),
                high_overlap=sum(r["heavy_gt_overlap_iou030"] for r in rows),
                after_gap=sum(r["gap_unmatched_frames"] > 0 for r in rows),
            )
            events[seq] = rows
        clear[name] = dict(
            per_sequence=details,
            combined={k: sum(r[k] for r in details.values()) for k in ("idsw", "high_overlap", "after_gap")},
        )
        clear_events[name] = events

    write(dest / "clear_events.json", clear_events)
    write(
        dest / "bundle.json",
        dict(
            scores=scores,
            identities=identities,
            receipts=receipts,
            sequences=names,
            frames=sum(r["frames"] for r in lock["sequences"]["val"].values()),
            clear=clear,
            gt_hashes={s: lock["sequences"]["val"][s]["gt_sha256"] for s in names},
            provenance=lock,
        ),
    )

    comparisons = {}
    for lane in ("transfer", "indomain"):
        deltas = {
            metric: [scores[f"{lane}_Y2_s{s}"]["COMBINED_SEQ"][metric] - scores[f"{lane}_B1_s{s}"]["COMBINED_SEQ"][metric] for s in (13, 37, 73)]
            for metric in ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW")
        }
        mean_deltas = {k: statistics.mean(v) for k, v in deltas.items()}
        comparisons[lane] = dict(
            b1_hota=[scores[f"{lane}_B1_s{s}"]["COMBINED_SEQ"]["HOTA"] for s in (13, 37, 73)],
            b2_hota=[scores[f"{lane}_Y2_s{s}"]["COMBINED_SEQ"]["HOTA"] for s in (13, 37, 73)],
            deltas=deltas,
            mean_deltas=mean_deltas,
            all3_hota_positive=all(v > 0 for v in deltas["HOTA"]),
            mean_hota_positive=mean_deltas["HOTA"] > 0,
            mean_assa_positive=mean_deltas["AssA"] > 0,
        )

    part1_decision = dict(
        at=now(),
        status="COMPLETED",
        scored_groups=len(identities),
        sequences=names,
        frames=sum(r["frames"] for r in lock["sequences"]["val"].values()),
        detector=lock["detector"],
        controls={c: scores[c]["COMBINED_SEQ"] for c in ("B0_OCSORT_USEBYTE", "B0_KALMAN_MATCHED")},
        comparisons=comparisons,
        gates=dict(
            b2_indomain_beats_b1_indomain_mean_positive=comparisons["indomain"]["mean_hota_positive"],
            b2_transfer_beats_b1_transfer_mean_positive=comparisons["transfer"]["mean_hota_positive"],
        ),
        provenance_disclosures=dict(
            bytetrack_ablation="MOT17-train-half + CrowdHuman (documentary model zoo provenance; zero MOT17-val-half frame overlap; bytetrack_x_mot17 forbidden)",
            transfer_calibration="Calibrated on 402 MOT17 train-half last-15% frames (calibrated transfer, not zero-label)",
            dance_s27_source_weights="Inherited S26 Dance YOLOX-X PAFPN lineage with historical upstream MOT17 pretraining; indomain lane uses clean ByteTrack ablation features only",
        ),
    )
    write(RUN / "part1_decision.json", part1_decision)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["execute", "score"])
    a = p.parse_args()
    if a.action == "execute":
        execute()
    else:
        score()
