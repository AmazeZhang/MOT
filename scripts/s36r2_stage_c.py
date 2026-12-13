#!/usr/bin/env python3
"""S36-rev2 Stage C: Authoritative blind DanceTrack val25 6-arm evaluation (reusing S36 v1 cache/val25 & A0/A1/A2), GPU1 FPS & 260f->200f causality."""

import json
from pathlib import Path

import torch

from s36_amodal import AmodalRefinerMLP
from s36_engine import write_mot_txt
from s36_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s36r2_common import ARMS, RUN, S36_V1, command, freeze, guard, next_guard_id, now, read, spec, split_sequences, write


def prefix_lines(txt_path: Path, max_fr: int) -> list[str]:
    out = []
    for line in txt_path.read_text().splitlines():
        if not line.strip():
            continue
        if int(line.split(",")[0]) <= max_fr:
            out.append(line)
    return out


def main():
    g = guard()
    proto = spec()
    splits = split_sequences()
    val25 = splits["val25"]

    sb = read(RUN / "stage_b.json")
    assert sb.get("passed"), "Stage B must PASS before Stage C."
    s36_a1 = read(S36_V1 / "stage_a1.json")
    cal = read(RUN / "calibration_lock.json")
    ths = cal["locked_thresholds"]

    freeze("stage_c", choices={"val_split": "val25", "locked_thresholds": ths})

    c_dir = RUN / "stage_c"
    tr_root = c_dir / "tracks"

    # Strict read-only inputs from S36 v1
    v25_cache = S36_V1 / "cache/val25"
    a1_tr = S36_V1 / "stage_a1/tracks"
    m3_40_ckpt = S36_V1 / "models/m3/m3_train40.pt"
    st_40_ckpt = RUN / "models/st_idc/st_idc_train40.pt"

    # Symlink unmodified A0/A1/A2 tracks from S36 v1
    for arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL", "A2_S0_M3_ONLINE"):
        dst_arm = tr_root / arm
        dst_arm.mkdir(parents=True, exist_ok=True)
        for seq in val25:
            src = a1_tr / arm / f"{seq}.txt"
            if not src.exists():
                raise FileNotFoundError(f"Missing S36 v1 track: {src}")
            dst = dst_arm / f"{seq}.txt"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)

    mlp_40 = AmodalRefinerMLP()
    mlp_40.load_state_dict(torch.load(m3_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
    mlp_40.eval()

    st_40 = STIDCNet()
    st_40.load_state_dict(torch.load(st_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
    st_40.eval()

    link_diags = {a: {} for a in ("A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK")}
    for seq in val25:
        trs, _ = build_a2_tracklets_from_cache(v25_cache / f"{seq}.npz", amodal_mlp=mlp_40)

        rows_a3, d_a3 = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["A3_KIN_LINK_CTRL"]))
        write_mot_txt(rows_a3, tr_root / "A3_KIN_LINK_CTRL" / f"{seq}.txt")
        link_diags["A3_KIN_LINK_CTRL"][seq] = d_a3

        rows_a4, d_a4 = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths["A4_ST_IDC_LINK"]), st_idc_model=st_40)
        write_mot_txt(rows_a4, tr_root / "A4_ST_IDC_LINK" / f"{seq}.txt")
        link_diags["A4_ST_IDC_LINK"][seq] = d_a4

        spl_trs, spl_cnt = split_tracklets_on_severe_collision(
            trs, miou_thresh=float(ths["a5_split_miou"]), nu_thresh=float(ths["a5_split_nu"]), min_run_frames=int(ths["a5_min_run"])
        )
        rows_a5, d_a5 = link_tracklets_bounded(spl_trs, mode="st_idc", threshold=float(ths["A5_ST_IDC_SPLIT_LINK"]), st_idc_model=st_40)
        write_mot_txt(rows_a5, tr_root / "A5_ST_IDC_SPLIT_LINK" / f"{seq}.txt")
        link_diags["A5_ST_IDC_SPLIT_LINK"][seq] = {"splits_committed": spl_cnt, **d_a5}

    # Authoritative CPU TrackEval + CLEAR scoring across ALL 6 arms on val25
    score_dir = c_dir / "official"
    g.cpu(
        "stage_c_val25_6arm_score",
        command(
            "s36_score",
            "--tracker-root", str(tr_root),
            "--conditions", ",".join(ARMS),
            "--seqs", ",".join(val25),
            "--gt-split", "val",
            "--out-dir", str(score_dir),
            "--with-clear",
            mode="scorer",
        ),
    )
    val_scores = read(score_dir / "metrics_summary.json")

    # Verify exact parity on A0/A1/A2 against S36 v1 anchors
    for arm, anchor_hota in proto["predecessors"]["s36_v1_val25_verified_anchors"].items():
        got_hota = float(val_scores["scores"][arm]["COMBINED_SEQ"]["HOTA"])
        if abs(got_hota - float(anchor_hota)) > 1e-9:
            raise RuntimeError(f"A0/A1/A2 anchor drift on {arm}: got {got_hota}, expected {anchor_hota}")

    # End-to-end GPU 1 FPS/VRAM profiling & 260f->200f bounded causality check for A3/A4/A5 on dancetrack0004
    prof_dir = c_dir / "gpu1_profile_0004"
    trunc_dir = c_dir / "causality_0004"
    prof_summary = {}
    for arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL", "A2_S0_M3_ONLINE"):
        prof_summary[arm] = dict(s36_a1["gpu1_profile_dancetrack0004"][arm], reused_from_s36_v1=True)
    causality = {}
    for arm in ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL", "A2_S0_M3_ONLINE"):
        causality[arm] = dict(s36_a1["causality_dancetrack0004"][arm], reused_from_s36_v1=True)

    th_map = {
        "A3_KIN_LINK_CTRL": float(ths["A3_KIN_LINK_CTRL"]),
        "A4_ST_IDC_LINK": float(ths["A4_ST_IDC_LINK"]),
        "A5_ST_IDC_SPLIT_LINK": float(ths["A5_ST_IDC_SPLIT_LINK"]),
    }
    for arm in ("A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
        args_full = [
            "s36r2_worker", "--physical-gpu", "1", "--split", "val", "--arm", arm,
            "--seqs", "dancetrack0004", "--out-dir", str(prof_dir),
            "--amodal-ckpt", str(m3_40_ckpt), "--st-thresh", str(th_map[arm]), "--skip-existing",
        ]
        if arm != "A3_KIN_LINK_CTRL":
            args_full += ["--st-idc-ckpt", str(st_40_ckpt)]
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

        args_tr = [
            "s36r2_worker", "--physical-gpu", "1", "--split", "val", "--arm", arm,
            "--seqs", "dancetrack0004", "--out-dir", str(trunc_dir),
            "--amodal-ckpt", str(m3_40_ckpt), "--st-thresh", str(th_map[arm]),
            "--max-frames", "260", "--skip-existing",
        ]
        if arm != "A3_KIN_LINK_CTRL":
            args_tr += ["--st-idc-ckpt", str(st_40_ckpt)]
        if not (trunc_dir / "tracks" / arm / "dancetrack0004.txt").exists():
            g.launch(next_guard_id(f"c_causal_{arm.lower()}"), (1,), command(*args_tr, mode="sam"))
        full_200 = prefix_lines(prof_dir / "tracks" / arm / "dancetrack0004.txt", 200)
        trunc_200 = prefix_lines(trunc_dir / "tracks" / arm / "dancetrack0004.txt", 200)
        diffs = sum(1 for a, b in zip(full_200, trunc_200) if a != b) + abs(len(full_200) - len(trunc_200))
        look = int(pmeta["telemetry"]["max_lookahead_verified"])
        causality[arm] = dict(
            trunc_frames=260,
            prefix_checked=200,
            full_rows_le_200=len(full_200),
            trunc_rows_le_200=len(trunc_200),
            exact_diffs=diffs,
            max_lookahead_verified=look,
            passed=(diffs == 0 and look <= 60),
        )
        if not causality[arm]["passed"]:
            raise RuntimeError(f"Causality check FAILED for {arm}: {causality[arm]}")

    write(c_dir / "causality_checks.json", dict(at=now(), dancetrack0004=causality, gpu1_profile_dancetrack0004=prof_summary))

    # Evaluate Stage C breakthrough gate & Stage D conditional packaging rule
    a2_c = val_scores["scores"]["A2_S0_M3_ONLINE"]["COMBINED_SEQ"]
    a3_c = val_scores["scores"]["A3_KIN_LINK_CTRL"]["COMBINED_SEQ"]
    best_st_arm = max(("A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"), key=lambda a: (val_scores["scores"][a]["COMBINED_SEQ"]["HOTA"], val_scores["scores"][a]["COMBINED_SEQ"]["AssA"]))
    best_st_c = val_scores["scores"][best_st_arm]["COMBINED_SEQ"]

    g_c = proto["gates"]["stage_c_val25_st_idc_breakthrough_gate"]
    dh_a2 = float(best_st_c["HOTA"] - a2_c["HOTA"])
    da_a2 = float(best_st_c["AssA"] - a2_c["AssA"])
    beats_a2 = float(best_st_c["HOTA"]) > float(a2_c["HOTA"])
    beats_a3 = float(best_st_c["HOTA"]) > float(a3_c["HOTA"])
    pass_c = (
        float(best_st_c["HOTA"]) >= float(g_c["min_hota"])
        and (dh_a2 >= float(g_c["beats_a2_s0_m3_online_min_hota"]) or da_a2 >= float(g_c["or_beats_a2_s0_m3_online_min_assa"]))
        and beats_a3
    )
    pkg_st_winner = bool(beats_a2 and beats_a3)

    stage_c_summary = dict(
        at=now(),
        scope="val25_unseen",
        combined={a: val_scores["scores"][a]["COMBINED_SEQ"] for a in ARMS},
        clear_overlap=val_scores["clear_overlap"],
        link_telemetry={
            arm: {
                "links_committed": sum(d["links_committed"] for d in seq_d.values()),
                "candidates_scored": sum(d["candidates_scored"] for d in seq_d.values()),
                "splits_committed": sum(d.get("splits_committed", 0) for d in seq_d.values()),
                "max_lookahead_verified": max(d["max_lookahead_verified"] for d in seq_d.values()),
            }
            for arm, seq_d in link_diags.items()
        },
        gpu1_profile_dancetrack0004=prof_summary,
        causality_dancetrack0004=causality,
        gates=dict(
            best_st_idc_arm=best_st_arm,
            best_st_idc_hota=float(best_st_c["HOTA"]),
            delta_hota_over_a2=dh_a2,
            delta_assa_over_a2=da_a2,
            beats_a2=beats_a2,
            beats_a3_kin_ctrl=beats_a3,
            stage_c_st_idc_passed=pass_c,
            package_st_idc_winner_in_stage_d=pkg_st_winner,
            trigger_stage_d=True,
        ),
    )
    write(RUN / "stage_c.json", stage_c_summary)
    print("S36-REV2 STAGE C VAL25 6-ARM SUMMARY:", json.dumps(stage_c_summary["combined"], indent=2))
    print("S36-REV2 STAGE C GATES:", json.dumps(stage_c_summary["gates"], indent=2))


if __name__ == "__main__":
    main()
