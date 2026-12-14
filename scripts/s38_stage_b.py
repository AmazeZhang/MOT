#!/usr/bin/env python3
"""S38 Stage B: Additive 6-candidate SAM 2.1-native TMS+CoI ablation on DanceTrack motion_dev8 (ZERO val25 access)."""

import csv
import json
from pathlib import Path

from s38_common import DANCE_ROOT, RUN, S26, S36_M3_TRAIN32_CKPT, S36_REV2, command, freeze, guard, next_guard_id, now, read, spec, split_sequences, write
from s38_engine import emit_arm_from_cache, write_mot_txt


def _distribute_run_v2(g, prefix: str, img_root: Path, det_root: Path, seqs: list[str], out_dir: Path, cache_dir: Path, v2_name: str, tau_det: float, w_fn):
    shards = g.distribute(seqs, weight_fn=w_fn)
    jobs = []
    for card, sub in shards.items():
        rid = next_guard_id(f"{prefix}_g{card}")
        args = [
            "s38_worker", "--physical-gpu", str(card),
            "--img-root", str(img_root), "--det-root", str(det_root),
            "--arm", "V2_A0_TMS_COI_SAM2", "--seqs", ",".join(sub),
            "--out-dir", str(out_dir), "--cache-dir", str(cache_dir),
            "--v2-config-name", v2_name, "--tau-det", str(tau_det),
            "--skip-existing",
        ]
        jobs.append((rid, (card,), command(*args, mode="sam"), None))
    g.parallel(jobs)


def main():
    g = guard()
    assert read(RUN / "stage_a0.json").get("status") == "PASS", "Stage A0 must PASS before Stage B"

    proto = spec()
    splits = split_sequences()
    dev8 = splits["motion_dev8"]
    img_train = DANCE_ROOT / "train"
    det_train = S26 / "detector_features/train"
    w_train = lambda s: int(read(det_train / s / "summary.json")["frames"])

    cands_cfg = proto["s0_v2_tms_coi_ablation_grid_on_motion_dev8"]["candidates"]
    cand_names = list(cands_cfg.keys())
    b_dir = RUN / "stage_b"
    freeze("stage_b", choices={"ablation_split": "motion_dev8", "candidates": cand_names, "zero_val25_access": True})

    tr_root = b_dir / "tracks"
    eval_conds = []
    telemetry_agg = {}
    profile_agg = {}

    for cname in cand_names:
        c_out = b_dir / "rollouts" / cname
        c_cache = RUN / "cache/dev8_ablation" / cname
        _distribute_run_v2(g, f"b_{cname.lower()}", img_train, det_train, dev8, c_out, c_cache, cname, 0.50, w_train)

        raw_cond = f"{cname}_RAW"
        m3_cond = f"{cname}_M3"
        eval_conds.extend([raw_cond, m3_cond])

        tel_sum = {"persistent_sam2_recoveries": 0, "births": 0, "coi_mem_suppressed": 0, "self_track_frames": 0, "quality_reprompts": 0}
        fps_list, vram_list = [], []
        for seq in dev8:
            cnpz = c_cache / f"{seq}.npz"
            write_mot_txt(emit_arm_from_cache(cnpz, "V2_A0_TMS_COI_SAM2"), tr_root / raw_cond / f"{seq}.txt")
            write_mot_txt(emit_arm_from_cache(cnpz, "V2_A2_M3_ONLINE", amodal_ckpt=str(S36_M3_TRAIN32_CKPT)), tr_root / m3_cond / f"{seq}.txt")
            m = read(c_out / "meta/V2_A0_TMS_COI_SAM2" / f"{seq}.json")
            for k in tel_sum:
                tel_sum[k] += int(m["telemetry"].get(k, 0))
            fps_list.append(float(m["fps"]))
            vram_list.append(float(m["peak_vram_gib"]))
        telemetry_agg[cname] = tel_sum
        profile_agg[cname] = {"mean_fps": sum(fps_list) / len(fps_list), "max_vram_gib": max(vram_list)}

    if not (b_dir / "official/metrics_summary.json").exists():
        g.cpu(
            "b_dev8_6cfg_score",
            command(
                "s38_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "train",
                "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
                "--seqs", ",".join(dev8), "--out-dir", str(b_dir / "official"), "--with-clear", mode="scorer",
            ),
        )

    sc_json = read(b_dir / "official/metrics_summary.json")
    sc = sc_json["scores"]
    clr = sc_json["clear_overlap"]

    # Exact parity verification against S36-rev2 motion_dev8 M3 anchor
    s36_dev8_m3_anchor = float(read(S36_REV2 / "calibration_lock.json")["dev8_summary"]["A2_S0_M3_ONLINE"]["HOTA"])
    c0_m3_hota = float(sc["V2_C0_REF_M3"]["COMBINED_SEQ"]["HOTA"])
    anchor_diff = abs(c0_m3_hota - s36_dev8_m3_anchor)
    assert anchor_diff < 1e-3, f"V2_C0_REF_M3 dev8 mismatch vs S36-rev2 anchor: {c0_m3_hota} vs {s36_dev8_m3_anchor}"

    rows_table = []
    for cname in cand_names:
        for variant, cond_name in (("RAW", f"{cname}_RAW"), ("M3", f"{cname}_M3")):
            m = sc[cond_name]["COMBINED_SEQ"]
            cc = clr[cond_name]["combined"]
            rows_table.append({
                "config": cname,
                "variant": variant,
                "condition": cond_name,
                "HOTA": float(m["HOTA"]),
                "DetA": float(m["DetA"]),
                "AssA": float(m["AssA"]),
                "IDF1": float(m["IDF1"]),
                "MOTA": float(m["MOTA"]),
                "IDSW": int(m["IDSW"]),
                "FP": int(m["FP"]),
                "FN": int(m["FN"]),
                "Frag": int(m["Frag"]),
                "clear_high_overlap": int(cc["high_overlap"]),
                "clear_after_gap": int(cc["after_gap"]),
                **telemetry_agg[cname],
                "mean_fps": profile_agg[cname]["mean_fps"],
                "max_vram_gib": profile_agg[cname]["max_vram_gib"],
            })

    cand_v2_only = [c for c in cand_names if c != "V2_C0_REF"]
    winner_name = max(
        cand_v2_only,
        key=lambda c: (float(sc[f"{c}_M3"]["COMBINED_SEQ"]["HOTA"]), float(sc[f"{c}_M3"]["COMBINED_SEQ"]["AssA"])),
    )
    ref_m3 = sc["V2_C0_REF_M3"]["COMBINED_SEQ"]
    win_m3 = sc[f"{winner_name}_M3"]["COMBINED_SEQ"]
    delta_hota = float(win_m3["HOTA"]) - float(ref_m3["HOTA"])
    delta_assa = float(win_m3["AssA"]) - float(ref_m3["AssA"])
    passed = (delta_hota >= 0.50) and (delta_assa > 0.0)

    out_json = {
        "at": now(),
        "status": "PASS" if passed else "GATE_NOT_MET",
        "scope": "motion_dev8",
        "frames": 7565,
        "s36_dev8_m3_anchor": s36_dev8_m3_anchor,
        "v2_c0_ref_m3_hota": c0_m3_hota,
        "anchor_abs_diff": anchor_diff,
        "candidates": cands_cfg,
        "results": rows_table,
        "winner_name": winner_name,
        "winner_config": cands_cfg[winner_name],
        "delta_m3_hota_over_ref": delta_hota,
        "delta_m3_assa_over_ref": delta_assa,
        "passed": passed,
    }
    write(RUN / "stage_b.json", out_json)
    write(RUN / "dev8_tms_coi_ablation.json", out_json)

    csv_path = RUN / "dev8_tms_coi_ablation.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_table[0].keys()))
        w.writeheader()
        w.writerows(rows_table)

    print("S38 STAGE B DEV8 ABLATION:", json.dumps({r["condition"]: f"{r['HOTA']:.3f} (AssA {r['AssA']:.3f}, IDF1 {r['IDF1']:.3f})" for r in rows_table}, indent=2))
    print("S38 STAGE B GATE:", json.dumps({"winner": winner_name, "delta_HOTA": delta_hota, "delta_AssA": delta_assa, "passed": passed}, indent=2))


if __name__ == "__main__":
    main()
