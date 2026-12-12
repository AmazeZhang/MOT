"""S33 official CPU TrackEval scoring helper and Stage E report exporter."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess

from s33_common import PROTOCOL, REPORT, ROOT, RUN, S26, SUBMISSIONS, now, read, sha, write
from s33_preflight import pip_snapshot


METRICS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")


def score_official_trackeval(tracker_parent: Path, conditions: list[str], seqs: list[str], out_dir: Path, data_root: Path):
    """Run canonical CPU-only TrackEval + exact CLEAR IDSW trace alignment."""
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise RuntimeError("Official TrackEval scoring must run on CPU only (CUDA_VISIBLE_DEVICES='')")

    from export_s16_c import trackeval_dataset
    from run_s15_motip import evaluate_trackers
    from run_s16_b1 import clear_event_trace

    scores = evaluate_trackers(tracker_parent, sorted(conditions), sorted(seqs), out_dir, data_root=data_root)
    dataset = trackeval_dataset(tracker_parent, out_dir, data_root=data_root, conditions=sorted(conditions))
    clear = {}
    events = {}
    gt_sigs = {}
    for cond in sorted(conditions):
        items = {}
        events[cond] = {}
        gt_sigs[cond] = {}
        for seq in sorted(seqs):
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(cond, seq), "pedestrian")
            gt_sigs[cond][seq] = hashlib.sha256(
                json.dumps(
                    [(ids.tolist(), boxes.tolist()) for ids, boxes in zip(data["gt_ids"], data["gt_dets"])],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            trace = clear_event_trace(data)
            rows = trace["idsw_events"]
            if len(rows) != scores[cond]["per_sequence"][seq]["IDSW"]:
                raise RuntimeError(f"CLEAR event mismatch on {cond}/{seq}")
            events[cond][seq] = trace
            items[seq] = dict(
                idsw=len(rows),
                high_overlap=sum(r["heavy_gt_overlap_iou030"] for r in rows),
                after_gap=sum(r["gap_unmatched_frames"] > 0 for r in rows),
            )
        clear[cond] = dict(
            per_sequence=items,
            combined={k: sum(r[k] for r in items.values()) for k in ("idsw", "high_overlap", "after_gap")},
        )
    if len(gt_sigs) > 1 and any(sig != next(iter(gt_sigs.values())) for sig in gt_sigs.values()):
        raise RuntimeError("Preprocessed GT signatures differ across evaluated arms!")

    write(out_dir / "clear_events.json", events)
    bundle = dict(
        at=now(),
        conditions=sorted(conditions),
        sequences=sorted(seqs),
        data_root=str(data_root),
        scores=scores,
        clear=clear,
        gt_alignment=dict(status="PASS", gt_signatures=gt_sigs),
    )
    write(out_dir / "bundle.json", bundle)
    return bundle


def _link_trackers(tracker_dirs: dict[str, Path], dest_parent: Path):
    dest_parent.mkdir(parents=True, exist_ok=True)
    for name, folder in tracker_dirs.items():
        lnk = dest_parent / name
        if lnk.is_symlink() or lnk.exists():
            lnk.unlink()
        lnk.symlink_to(folder, target_is_directory=True)


def score_stage_cli(stage_tag: str):
    if stage_tag == "a1_smoke":
        val = read(S26 / "input_inventory.json")["sequences"]["val"]
        parent = RUN / "official/a1_smoke_links"
        _link_trackers(
            {
                "A0_B2_PAFPN_RT_FAST": RUN / "a1_smoke/trackers/A0_B2_PAFPN_RT_FAST",
                "A2_B2_VG_FSCA_SAM2L": RUN / "a1_smoke/trackers/A2_B2_VG_FSCA_SAM2L",
            },
            parent,
        )
        data_root = Path(next(iter(val.values()))["path"]).parent
        b = score_official_trackeval(parent, ["A0_B2_PAFPN_RT_FAST", "A2_B2_VG_FSCA_SAM2L"], ["dancetrack0004"], RUN / "official/a1_smoke", data_root)
        print("A1 smoke dancetrack0004 HOTA:", {k: v["COMBINED_SEQ"]["HOTA"] for k, v in b["scores"].items()}, flush=True)
    elif stage_tag == "a1_fdta_audit":
        val = read(S26 / "input_inventory.json")["sequences"]["val"]
        parent = RUN / "official/a1_fdta_audit_links"
        _link_trackers({"B0_FDTA_ORIG": RUN / "a1_fdta_audit/trackers/B0_FDTA_ORIG"}, parent)
        data_root = Path(next(iter(val.values()))["path"]).parent
        b = score_official_trackeval(parent, ["B0_FDTA_ORIG"], sorted(val), RUN / "official/a1_fdta_audit", data_root)
        print("A1 FDTA audit val25 HOTA:", b["scores"]["B0_FDTA_ORIG"]["COMBINED_SEQ"]["HOTA"], flush=True)
    elif stage_tag == "part_a":
        val = read(S26 / "input_inventory.json")["sequences"]["val"]
        parent = RUN / "official/part_a_links"
        arms = sorted(p.name for p in (RUN / "part_a/trackers").iterdir() if p.is_dir())
        _link_trackers({a: RUN / "part_a/trackers" / a for a in arms}, parent)
        data_root = Path(next(iter(val.values()))["path"]).parent
        b = score_official_trackeval(parent, arms, sorted(val), RUN / "official/part_a", data_root)
        print("Part A val25 HOTA:", {k: v["COMBINED_SEQ"]["HOTA"] for k, v in b["scores"].items()}, flush=True)
    elif stage_tag == "part_b1":
        decision = read(RUN / "part_b1_split_decision.json")
        dataset_name = decision["primary_dataset"]
        split = decision["primary_split"]
        if dataset_name == "DanceTrack":
            inv = read(S26 / "input_inventory.json")["sequences"][split]
        else:
            inv = read(RUN / "sportsmot_inventory.json")[split]
        parent = RUN / "official/part_b1_links"
        arms = sorted(p.name for p in (RUN / "part_b1/trackers").iterdir() if p.is_dir())
        _link_trackers({a: RUN / "part_b1/trackers" / a for a in arms}, parent)
        data_root = Path(next(iter(inv.values()))["path"]).parent
        b = score_official_trackeval(parent, arms, sorted(inv), RUN / "official/part_b1", data_root)
        print(f"Part B1 {dataset_name}/{split} HOTA:", {k: v["COMBINED_SEQ"]["HOTA"] for k, v in b["scores"].items()}, flush=True)
    else:
        raise RuntimeError(f"Unknown scoring stage tag: {stage_tag}")


def csv_write(path: Path, headers: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)


def export_stage_e():
    REPORT.mkdir(parents=True, exist_ok=True)

    # 1) Verify base mot-det env invariance cleanly before exporting.
    from s33_common import MOT

    env_after = pip_snapshot(MOT)
    write(RUN / "base_mot_environment_after.json", env_after)
    env_before = read(RUN / "base_mot_environment_before.json")
    if env_after["packages"] != env_before["packages"]:
        raise RuntimeError("Base MOT Python environment was mutated during S33!")

    # 2) Verify every GPU guard launch excluded GPUs 0 and 5.
    guards = []
    for lpath in sorted((RUN / "guards").glob("*/launch.json")):
        launch = read(lpath)
        res = read(lpath.with_name("result.json"))
        phys = launch.get("physical", [])
        if any(p in (0, 5) for p in phys):
            raise RuntimeError(f"Guard GPU 0/5 safety violation: {lpath}")
        guards.append(
            dict(
                run_id=lpath.parent.name,
                physical=phys,
                status=res.get("status"),
                exit_code=res.get("exit_code"),
                elapsed_seconds=res.get("elapsed_seconds", 0.0),
                gpu_seconds=res.get("gpu_seconds", 0.0),
            )
        )

    # Copy core receipts into report bundle.
    shutil.copyfile(PROTOCOL, REPORT / "protocol_snapshot.yaml")
    for name in (
        "hardware_preflight.json",
        "preflight.json",
        "runtime_lock.json",
        "base_mot_environment_before.json",
        "base_mot_environment_after.json",
        "fdta_ckpt_inspection.json",
        "stage_a1_smoke.json",
        "part_b1_split_decision.json",
        "part_a_decision.json",
        "part_b1_decision.json",
        "test35_submissions.json",
        "execution_terminal.json",
    ):
        src = RUN / name
        if src.is_file():
            shutil.copyfile(src, REPORT / name)

    for sub, name in (
        ("part_a/calibration.json", "part_a_calibration.json"),
        ("part_b1/calibration.json", "part_b1_calibration.json"),
    ):
        src = RUN / sub
        if src.is_file():
            shutil.copyfile(src, REPORT / name)

    # 3) Export aggregate & per-sequence CSVs across Part A + Audit + Part B1.
    agg_rows = []
    per_rows = []
    bundles = [
        ("part_a", "dancetrack_val25", RUN / "official/part_a/bundle.json", RUN / "part_a"),
        ("a1_audit", "dancetrack_val25_ckpt_audit", RUN / "official/a1_fdta_audit/bundle.json", RUN / "a1_fdta_audit"),
        ("part_b1", read(RUN / "part_b1_split_decision.json")["primary_scope"], RUN / "official/part_b1/bundle.json", RUN / "part_b1"),
    ]
    for branch, scope_id, bpath, art_dir in bundles:
        if not bpath.is_file():
            continue
        bundle = read(bpath)
        seqs = bundle["sequences"]
        for cond in bundle["conditions"]:
            sc = bundle["scores"][cond]
            comb = sc["COMBINED_SEQ"]
            cl = bundle["clear"][cond]["combined"]

            # Gather SAM2 invocation & FPS/VRAM profile when available.
            inv_frames, tot_frames, overrides = 0, 0, 0
            diag_sum = Counter()
            for seq in seqs:
                rec_path = art_dir / "trackers" / cond / f"{seq}.json"
                if rec_path.is_file():
                    rec = read(rec_path)
                    tot_frames += int(rec.get("frames", 0))
                    if rec.get("arbitrator"):
                        inv_frames += int(rec["arbitrator"].get("invoked_frames", 0))
                        overrides += int(rec["arbitrator"].get("override_count", 0))
                    if rec.get("diagnostics"):
                        for dk, dv in rec["diagnostics"].items():
                            diag_sum[dk] += int(dv)
            prof_path = art_dir / "profiles" / f"{cond}.json"
            prof = read(prof_path) if prof_path.is_file() else {}

            per_seq_hota = [sc["per_sequence"][s]["HOTA"] for s in seqs]
            agg_rows.append(
                dict(
                    branch=branch,
                    scope_id=scope_id,
                    condition=cond,
                    sequences=len(seqs),
                    frames=tot_frames,
                    HOTA=comb["HOTA"],
                    AssA=comb["AssA"],
                    DetA=comb["DetA"],
                    IDF1=comb["IDF1"],
                    MOTA=comb["MOTA"],
                    IDSW=comb["IDSW"],
                    FP=comb["FP"],
                    FN=comb["FN"],
                    Frag=comb["Frag"],
                    high_overlap_idsw=cl["high_overlap"],
                    after_gap_idsw=cl["after_gap"],
                    mean_seq_HOTA=statistics.fmean(per_seq_hota),
                    median_seq_HOTA=statistics.median(per_seq_hota),
                    sam2_invoked_frames=inv_frames,
                    sam2_invoked_fraction=(inv_frames / tot_frames) if tot_frames else 0.0,
                    sam2_overrides=overrides,
                    gpu1_fps=prof.get("fps", ""),
                    gpu1_peak_vram_gib=prof.get("combined_peak_vram_gib", ""),
                    source_bundle=str(bpath),
                    diagnostics_json=json.dumps(dict(diag_sum), sort_keys=True),
                )
            )
            for s in seqs:
                ps = sc["per_sequence"][s]
                pcl = bundle["clear"][cond]["per_sequence"][s]
                per_rows.append(
                    dict(
                        branch=branch,
                        scope_id=scope_id,
                        condition=cond,
                        sequence=s,
                        HOTA=ps["HOTA"],
                        AssA=ps["AssA"],
                        DetA=ps["DetA"],
                        IDF1=ps["IDF1"],
                        MOTA=ps["MOTA"],
                        IDSW=ps["IDSW"],
                        FP=ps["FP"],
                        FN=ps["FN"],
                        Frag=ps["Frag"],
                        high_overlap_idsw=pcl["high_overlap"],
                        after_gap_idsw=pcl["after_gap"],
                    )
                )

    agg_headers = list(agg_rows[0].keys()) if agg_rows else ["condition"]
    per_headers = list(per_rows[0].keys()) if per_rows else ["condition"]
    csv_write(REPORT / "aggregate_metrics.csv", agg_headers, agg_rows)
    csv_write(REPORT / "per_sequence_metrics.csv", per_headers, per_rows)

    # Export Pareto rows + compact mechanism/conflict cases.
    pareto = [r for r in agg_rows if r["branch"] == "part_a"]
    csv_write(REPORT / "part_a_pareto.csv", agg_headers, pareto)

    case_samples = {}
    for branch_name, art_dir in (("part_a", RUN / "part_a"), ("part_b1", RUN / "part_b1")):
        samples = []
        ev_root = art_dir / "events"
        if ev_root.is_dir():
            for arm_dir in sorted(ev_root.iterdir()):
                if not arm_dir.is_dir():
                    continue
                for jf in sorted(arm_dir.glob("*.json"))[:6]:
                    d = read(jf)
                    if d.get("overrides"):
                        samples.append(dict(arm=arm_dir.name, seq=jf.stem, overrides=d["overrides"][:5], summary=d.get("summary")))
        case_samples[branch_name] = samples
    write(REPORT / "conflict_case_samples.json", case_samples)

    # 4) Compute metrics & guard verification into checks.json and artifacts.json.
    total_wall = sum(g["elapsed_seconds"] for g in guards) / 3600.0
    total_gpu_h = sum(g["gpu_seconds"] for g in guards) / 3600.0
    checks = dict(
        at=now(),
        env_invariance="PASS",
        gpu_0_5_excluded="PASS",
        guard_count=len(guards),
        total_guard_gpu_hours=total_gpu_h,
        total_guard_wall_hours_sum=total_wall,
        guards=guards,
    )
    write(REPORT / "checks.json", checks)

    artifacts = {}
    for p in sorted(REPORT.rglob("*")):
        if p.is_file() and p.name != "artifacts.json":
            rel = str(p.relative_to(REPORT))
            artifacts[rel] = dict(bytes=p.stat().st_size, sha256=sha(p))
    write(REPORT / "artifacts.json", dict(at=now(), files=artifacts))
    print(f"S33 Stage E report exported to {REPORT} ({len(agg_rows)} agg rows, {len(per_rows)} per-seq rows)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("score", "export"))
    p.add_argument("--stage", default="part_a")
    args = p.parse_args()
    if args.action == "score":
        score_stage_cli(args.stage)
    else:
        export_stage_e()
