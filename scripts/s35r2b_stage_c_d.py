#!/usr/bin/env python3
"""S35-rev2b Stage C (blind val25 6 arms, CLEAR, GPU1 FPS/VRAM, causality) & conditional Stage D (test35 ZIPs)."""

import json
from pathlib import Path
import zipfile

from s35r2b_amodal import train_amodal_model
from s35r2b_common import ARMS, RUN, S26, S27, SUB_DIR, command, freeze, guard, next_guard_id, now, read, sha, spec, split_sequences, write


def frame_weight_val(seq: str) -> int:
    return int(read(S26 / "detector_features/val" / seq / "summary.json")["frames"])


def frame_weight_test(seq: str) -> int:
    return int(read(S27 / "test_features" / seq / "summary.json")["frames"])


def run_parallel_arm(g, prefix: str, split: str, arm: str, seqs: list[str], out_dir: Path, cfg_dict: dict, amodal_ckpt: str = ""):
    w_fn = frame_weight_val if split == "val" else (frame_weight_test if split == "test" else None)
    shards = g.distribute(seqs, weight_fn=w_fn)
    cfg_json = json.dumps(cfg_dict) if cfg_dict else ""
    jobs = []
    for card, sub_seqs in shards.items():
        rid = next_guard_id(f"{prefix}_{arm.lower()}_g{card}")
        args = [
            "s35r2b_worker",
            "--physical-gpu", str(card),
            "--split", split,
            "--arm", arm,
            "--seqs", ",".join(sub_seqs),
            "--out-dir", str(out_dir),
            "--skip-existing",
        ]
        if amodal_ckpt:
            args += ["--amodal-ckpt", amodal_ckpt]
        if cfg_json:
            args += ["--cfg-json", cfg_json]
        jobs.append((rid, (card,), command(*args, mode="sam"), None))
    g.parallel(jobs)


def prefix_lines(txt_path: Path, max_fr: int) -> list[str]:
    out = []
    for line in txt_path.read_text().splitlines():
        if not line.strip():
            continue
        if int(line.split(",")[0]) <= max_fr:
            out.append(line)
    return out


def verify_test35_zip(txt_dir: Path, seqs: list[str], zip_path: Path) -> dict:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    row_counts = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for seq in sorted(seqs):
            src = txt_dir / f"{seq}.txt"
            if not src.exists():
                raise FileNotFoundError(f"Missing test35 prediction: {src}")
            lines = [l for l in src.read_text().splitlines() if l.strip()]
            row_counts[seq] = len(lines)
            zf.write(src, arcname=f"{seq}.txt")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        if names != sorted(f"{s}.txt" for s in seqs):
            raise RuntimeError(f"ZIP entry mismatch in {zip_path}: count={len(names)}")
    return dict(
        zip_path=str(zip_path),
        zip_bytes=zip_path.stat().st_size,
        zip_sha256=sha(zip_path),
        sequences=len(seqs),
        total_rows=sum(row_counts.values()),
    )


def main():
    g = guard()
    proto = spec()
    splits = split_sequences()
    train40 = splits["train40"]
    val25 = splits["val25"]
    test35 = splits["test35"]

    sb = read(RUN / "stage_b.json")
    if not sb.get("passed"):
        raise RuntimeError("Stage B did NOT pass; refusing to execute blind val25 Stage C.")

    cal = read(RUN / "calibration_lock.json")
    locked_base = cal["locked_base"]
    locked_m1 = cal["locked_m1"]
    locked_m2 = cal["locked_m2"]

    freeze("stage_c", choices={"m3_train_split": "train40", "val_split": "val25", "calibration_lock": cal["chosen_s2"]})

    c_dir = RUN / "stage_c"
    c_ckpt = c_dir / "m3_train40.pt"
    c_curve = c_dir / "m3_train40_curve.csv"
    m3_c_summary = train_amodal_model(
        telemetry_dir=RUN / "train40_amodal_extract/amodal_samples",
        train_seqs=train40,
        out_ckpt=c_ckpt,
        curve_csv=c_curve,
        seed=73,
        epochs=16,
        device="cpu",
    )

    arm_cfgs = {
        "S0_SAM2_NATIVE_BASE": (locked_base, ""),
        "S1_CA_MEM_ONLINE": (locked_m1, ""),
        "S1_M3_ONLINE": (locked_m1, str(c_ckpt)),
        "S2_CA_BI_ISLAND": (locked_m2, ""),
        "S3_RULE_CTRL": (locked_m2, ""),
        "S3_CA_BI_AMODAL": (locked_m2, str(c_ckpt)),
    }

    for arm in ARMS:
        cdict, ackpt = arm_cfgs[arm]
        run_parallel_arm(g, "c_val25", "val", arm, val25, c_dir, cdict, amodal_ckpt=ackpt)

    g.cpu(
        "stage_c_val25_score",
        command(
            "s35r2b_score",
            "--tracker-root", str(c_dir / "tracks"),
            "--conditions", ",".join(ARMS),
            "--seqs", ",".join(val25),
            "--gt-split", "val",
            "--out-dir", str(c_dir / "official"),
            "--with-clear",
            mode="scorer",
        ),
    )
    val_scores = read(c_dir / "official/metrics_summary.json")

    # GPU 1 batch=1 FPS/VRAM profiling & causal prefix checks on dancetrack0004
    prof_dir = c_dir / "gpu1_profile_0004"
    trunc_dir = c_dir / "causality_0004"
    prof_summary = {}
    causality = {}
    online_set = {"S0_SAM2_NATIVE_BASE", "S1_CA_MEM_ONLINE", "S1_M3_ONLINE"}
    for arm in ARMS:
        cdict, ackpt = arm_cfgs[arm]
        cfg_json = json.dumps(cdict)
        args_full = [
            "s35r2b_worker", "--physical-gpu", "1", "--split", "val", "--arm", arm,
            "--seqs", "dancetrack0004", "--out-dir", str(prof_dir),
            "--cfg-json", cfg_json, "--skip-existing",
        ]
        if ackpt:
            args_full += ["--amodal-ckpt", ackpt]
        if not (prof_dir / "meta" / arm / "dancetrack0004.json").exists():
            g.launch(next_guard_id(f"c_prof_{arm.lower()}"), (1,), command(*args_full, mode="sam"))
        pmeta = read(prof_dir / "meta" / arm / "dancetrack0004.json")
        prof_summary[arm] = dict(
            frames=pmeta["frames"],
            elapsed_seconds=pmeta["elapsed_seconds"],
            fps=pmeta["fps"],
            peak_vram_gib=pmeta["peak_vram_gib"],
            max_lookahead_verified=pmeta["telemetry"]["max_lookahead_verified"],
        )

        trunc_limit = 200 if arm in online_set else 250
        args_tr = [
            "s35r2b_worker", "--physical-gpu", "1", "--split", "val", "--arm", arm,
            "--seqs", "dancetrack0004", "--out-dir", str(trunc_dir),
            "--cfg-json", cfg_json, "--max-frames", str(trunc_limit), "--skip-existing",
        ]
        if ackpt:
            args_tr += ["--amodal-ckpt", ackpt]
        if not (trunc_dir / "tracks" / arm / "dancetrack0004.txt").exists():
            g.launch(next_guard_id(f"c_causal_{arm.lower()}"), (1,), command(*args_tr, mode="sam"))
        full_200 = prefix_lines(c_dir / "tracks" / arm / "dancetrack0004.txt", 200)
        trunc_200 = prefix_lines(trunc_dir / "tracks" / arm / "dancetrack0004.txt", 200)
        diffs = sum(1 for a, b in zip(full_200, trunc_200) if a != b) + abs(len(full_200) - len(trunc_200))
        causality[arm] = dict(
            trunc_frames=trunc_limit,
            prefix_checked=200,
            full_rows_le_200=len(full_200),
            trunc_rows_le_200=len(trunc_200),
            exact_diffs=diffs,
            max_lookahead_verified=pmeta["telemetry"]["max_lookahead_verified"],
            passed=(diffs == 0 and pmeta["telemetry"]["max_lookahead_verified"] <= 45),
        )

    # Evaluate Stage C Online & Near-Online Breakthrough Gates
    s0_c = val_scores["scores"]["S0_SAM2_NATIVE_BASE"]["COMBINED_SEQ"]
    best_on_arm = max(("S1_CA_MEM_ONLINE", "S1_M3_ONLINE"), key=lambda a: val_scores["scores"][a]["COMBINED_SEQ"]["HOTA"])
    best_on_c = val_scores["scores"][best_on_arm]["COMBINED_SEQ"]

    g_on = proto["gates"]["stage_c_val25_online_gate"]
    pass_online = (
        best_on_c["HOTA"] >= float(g_on["min_hota"])
        and (
            (best_on_c["HOTA"] - s0_c["HOTA"]) >= float(g_on["min_delta_over_s0_hota"])
            or (best_on_c["AssA"] - s0_c["AssA"]) >= float(g_on["or_min_delta_over_s0_assa"])
        )
    )

    best_no_arm = max(("S2_CA_BI_ISLAND", "S3_CA_BI_AMODAL"), key=lambda a: val_scores["scores"][a]["COMBINED_SEQ"]["HOTA"])
    best_no_c = val_scores["scores"][best_no_arm]["COMBINED_SEQ"]
    matched_on_arm = "S1_M3_ONLINE" if best_no_arm == "S3_CA_BI_AMODAL" else "S1_CA_MEM_ONLINE"
    matched_on_c = val_scores["scores"][matched_on_arm]["COMBINED_SEQ"]

    g_no = proto["gates"]["stage_c_val25_near_online_breakthrough_gate"]
    pass_near_online = (
        best_no_c["HOTA"] >= float(g_no["min_hota"])
        and (best_no_c["HOTA"] - s0_c["HOTA"]) >= float(g_no["min_delta_over_s0_hota"])
        and (
            (best_no_c["HOTA"] - matched_on_c["HOTA"]) >= float(g_no["and_beats_matched_online_arm_by_min_hota"])
            or (best_no_c["AssA"] - matched_on_c["AssA"]) >= float(g_no["or_beats_matched_online_arm_by_min_assa"])
        )
    )
    trigger_stage_d = bool(pass_online or pass_near_online)

    stage_c_summary = dict(
        at=now(),
        scope="val25",
        m3_train40=m3_c_summary,
        combined={a: val_scores["scores"][a]["COMBINED_SEQ"] for a in ARMS},
        clear_overlap=val_scores["clear_overlap"],
        gpu1_profile_dancetrack0004=prof_summary,
        causality_dancetrack0004=causality,
        gates=dict(
            best_online_arm=best_on_arm,
            online_passed=pass_online,
            best_near_online_arm=best_no_arm,
            matched_online_arm=matched_on_arm,
            near_online_passed=pass_near_online,
            trigger_stage_d=trigger_stage_d,
        ),
    )
    write(RUN / "stage_c.json", stage_c_summary)
    print("STAGE C SUMMARY:", json.dumps(stage_c_summary["combined"], indent=2))

    if not trigger_stage_d:
        write(RUN / "stage_d.json", dict(at=now(), status="SKIPPED_STAGE_C_GATE_NOT_MET", trigger=False))
        return

    freeze("stage_d", choices={"arms": ["S0_SAM2_NATIVE_BASE", "S1_M3_ONLINE", best_no_arm]})
    d_dir = RUN / "stage_d"
    test_arms = ["S0_SAM2_NATIVE_BASE", "S1_M3_ONLINE"]
    if best_no_arm not in test_arms:
        test_arms.append(best_no_arm)

    zip_records = {}
    test_causality = {}
    for arm in test_arms:
        cdict, ackpt = arm_cfgs[arm]
        run_parallel_arm(g, "d_test35", "test", arm, test35, d_dir, cdict, amodal_ckpt=ackpt)
        zip_records[arm] = verify_test35_zip(
            d_dir / "tracks" / arm,
            test35,
            SUB_DIR / f"s35_rev2b_{arm.lower()}_test35.zip",
        )
        trunc_lim = 200 if arm in online_set else 250
        t3_dir = d_dir / "causality_0003"
        args_t3 = [
            "s35r2b_worker", "--physical-gpu", "1", "--split", "test", "--arm", arm,
            "--seqs", "dancetrack0003", "--out-dir", str(t3_dir),
            "--cfg-json", json.dumps(cdict), "--max-frames", str(trunc_lim), "--skip-existing",
        ]
        if ackpt:
            args_t3 += ["--amodal-ckpt", ackpt]
        if not (t3_dir / "tracks" / arm / "dancetrack0003.txt").exists():
            g.launch(next_guard_id(f"d_causal_{arm.lower()}"), (1,), command(*args_t3, mode="sam"))
        f200 = prefix_lines(d_dir / "tracks" / arm / "dancetrack0003.txt", 200)
        t200 = prefix_lines(t3_dir / "tracks" / arm / "dancetrack0003.txt", 200)
        diffs = sum(1 for a, b in zip(f200, t200) if a != b) + abs(len(f200) - len(t200))
        test_causality[arm] = dict(sequence="dancetrack0003", trunc_frames=trunc_lim, diffs_le_200=diffs, gt_read=False, passed=(diffs == 0))

    write(RUN / "stage_d.json", dict(at=now(), status="PASS", zips=zip_records, causality_0003=test_causality, gt_read=False))
    print("STAGE D PASS:", json.dumps(zip_records, indent=2))


if __name__ == "__main__":
    main()
