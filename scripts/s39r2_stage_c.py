#!/usr/bin/env python3
"""S39-rev2 Stage C: Unseen DanceTrack val25 7-arm x 3-seed evaluation, GPU 1 FPS/VRAM, & causality audit."""

import csv
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from s39r2_amodal import AmodalRefinerMLP, build_features_from_cache_npz, decode_delta_batch_np
from s39r2_common import (
    ARMS,
    DANCE_ROOT,
    RUN,
    S26,
    S36_M3_TRAIN40_S73_CKPT,
    SEEDS,
    TEST35_SEED,
    command,
    freeze,
    guard,
    next_guard_id,
    now,
    read,
    split_sequences,
    write,
)
from s39r2_sam31_engine import _single_iou, emit_arm_from_cache, write_mot_txt
from s39r2_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision


def _load_mlp(ckpt_path: Path) -> AmodalRefinerMLP:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = AmodalRefinerMLP()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def _load_st(ckpt_path: Path) -> STIDCNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = STIDCNet()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def _filter_rows_le_frame(rows: list[tuple], max_f: int) -> list[tuple]:
    return [r for r in rows if int(r[0]) <= int(max_f)]


def _rows_diff(a: list[tuple], b: list[tuple]) -> int:
    if len(a) != len(b):
        return max(len(a), len(b)) - min(len(a), len(b)) + sum(1 for x, y in zip(a, b) if x[:2] != y[:2] or max(abs(float(u) - float(v)) for u, v in zip(x[2:], y[2:])) > 1e-4)
    diffs = 0
    for x, y in zip(a, b):
        if x[:2] != y[:2] or max(abs(float(u) - float(v)) for u, v in zip(x[2:], y[2:])) > 1e-4:
            diffs += 1
    return diffs


def _emit_from_npz_slice(npz_path: Path, arm: str, max_frame: int | None, amodal_ckpt: str = "", st_ckpt: str = "", thresh: float = 0.50) -> tuple[list[tuple], dict]:
    npz_full = np.load(npz_path)
    frames_f = npz_full["frames"].astype(np.int32)
    mask = frames_f <= int(max_frame) if max_frame is not None else np.ones(len(frames_f), dtype=bool)

    if arm in ("M31_A0_NATIVE_SAM31", "M31_A1_RULE_CTRL", "M31_A2_M3_ZERO_SHOT_SAM2", "M31_A2_M3_INDOMAIN"):
        sub = {k: (npz_full[k] if k == "img_wh" else npz_full[k][mask]) for k in npz_full.files}
        modals = sub["modal_boxes"].astype(np.float32)
        scores = sub["scores"].astype(np.float32)
        frames = sub["frames"].astype(np.int32)
        tids = sub["tids"].astype(np.int32)
        img_wh = (int(sub["img_wh"][0]), int(sub["img_wh"][1]))
        if arm == "M31_A0_NATIVE_SAM31":
            boxes = modals
        elif arm == "M31_A1_RULE_CTRL":
            dets = sub["det_boxes"].astype(np.float32)
            has_det = sub["has_det"].astype(bool)
            det_conf = sub["det_conf"].astype(np.float32)
            nu = sub["nu"].astype(np.float32)
            roll_h = sub["roll_wh"][:, 1].astype(np.float32)
            boxes = modals.copy()
            for k in range(len(boxes)):
                if not has_det[k] or det_conf[k] < 0.30:
                    continue
                mb, db = modals[k], dets[k]
                mh = max(1.0, float(mb[3] - mb[1]))
                if nu[k] < 0.75 or mh < 0.85 * roll_h[k]:
                    m_area = max(1.0, float((mb[2] - mb[0]) * mh))
                    dh = max(1.0, float(db[3] - db[1]))
                    d_area = float((db[2] - db[0]) * dh)
                    ix1, iy1 = max(mb[0], db[0]), max(mb[1], db[1])
                    ix2, iy2 = min(mb[2], db[2]), min(mb[3], db[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if d_area > 1.05 * m_area and dh <= 1.35 * max(roll_h[k], mh) and (inter / m_area >= 0.50 or _single_iou(mb, db) >= 0.35):
                        boxes[k] = db
        else:
            mlp = _load_mlp(Path(amodal_ckpt))
            feats = build_features_from_cache_npz(sub)
            with torch.inference_mode():
                deltas = mlp(torch.from_numpy(feats)).numpy()
            boxes = decode_delta_batch_np(modals, deltas, sub["nu"].astype(np.float32), sub["miou"].astype(np.float32), img_wh)
        rows = [(int(frames[k]), int(tids[k]), float(boxes[k, 0]), float(boxes[k, 1]), max(1.0, float(boxes[k, 2] - boxes[k, 0])), max(1.0, float(boxes[k, 3] - boxes[k, 1])), float(scores[k])) for k in range(len(frames))]
        return rows, {"max_lookahead_verified": 0}

    mlp = _load_mlp(Path(amodal_ckpt)) if amodal_ckpt else None
    trs, _ = build_a2_tracklets_from_cache(npz_path, amodal_mlp=mlp, max_frame=max_frame)
    if arm == "M31_A3_KIN_LINK_CTRL":
        return link_tracklets_bounded(trs, mode="kinematic", threshold=thresh)
    st_model = _load_st(Path(st_ckpt))
    if arm == "M31_A4_ST_IDC_LINK":
        return link_tracklets_bounded(trs, mode="st_idc", threshold=thresh, st_idc_model=st_model)
    if arm == "M31_A5_ST_IDC_SPLIT_LINK":
        spl, _ = split_tracklets_on_severe_collision(trs)
        return link_tracklets_bounded(spl, mode="st_idc", threshold=thresh, st_idc_model=st_model)
    raise ValueError(f"Unknown arm: {arm}")


def main():
    g = guard()
    assert read(RUN / "stage_b.json").get("passed") is True, "Stage B must PASS before Stage C"

    cal_lock = read(RUN / "st_idc_calibration_lock.json")
    win_th = float(cal_lock["prob_thresh_locked"])
    safe_bs = int(cal_lock["safe_batch_size"])
    cal_by_seed = cal_lock["by_seed"]

    splits = split_sequences()
    val25 = splits["val25"]
    img_val = DANCE_ROOT / "val"
    det_v25 = S26 / "detector_features/val"
    w_val = lambda s: int(read(det_v25 / s / "summary.json")["frames"])

    freeze("stage_c", choices={
        "eval_split": "val25",
        "prob_thresh_locked": win_th,
        "safe_batch_size": safe_bs,
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "zero_val25_tuning": True,
    })

    # 1. Run calibrated SAM 3.1 Object Multiplex once across 6 GPUs on unseen val25
    v25_rollout_dir = RUN / "rollouts/val25"
    v25_cache = RUN / "cache/val25"
    missing = [s for s in val25 if not (v25_cache / f"{s}.npz").exists()]
    if missing:
        shards = g.distribute(missing, weight_fn=w_val)
        jobs = []
        for card, sub in shards.items():
            rid = next_guard_id(f"c_v25_sam31_g{card}")
            jobs.append((
                rid, (card,),
                command(
                    "s39r2_worker", "--physical-gpu", str(card),
                    "--img-root", str(img_val), "--det-root", str(det_v25),
                    "--arm", "M31_A0_NATIVE_SAM31", "--seqs", ",".join(sub),
                    "--out-dir", str(v25_rollout_dir), "--cache-dir", str(v25_cache),
                    "--prob-thresh", f"{win_th:.2f}", "--batch-size", str(safe_bs),
                    "--skip-existing", mode="sam31",
                ),
                None,
            ))
        g.parallel(jobs)

    total_v25_frames = 0
    vram_v25_max = 0.0
    obj_ptr_found = 0
    obj_ptr_zero = 0
    for seq in val25:
        assert (v25_cache / f"{seq}.npz").exists(), f"Missing val25 cache: {seq}"
        m = read(v25_rollout_dir / "meta/M31_A0_NATIVE_SAM31" / f"{seq}.json")
        assert m.get("gt_read") is False
        total_v25_frames += int(m["frames"])
        vram_v25_max = max(vram_v25_max, float(m["peak_vram_gib"]))
        obj_ptr_found += int(m["telemetry"]["obj_ptr_found_count"])
        obj_ptr_zero += int(m["telemetry"]["obj_ptr_zero_padded_count"])
    assert total_v25_frames == 25508, f"Expected 25508 val25 frames, got {total_v25_frames}"

    # 2. Materialize tracks on val25 for all 7 arms x 3 seeds (ZERO val25 tuning)
    c_dir = RUN / "stage_c"
    tr_root = c_dir / "tracks"
    det_arms = ("M31_A0_NATIVE_SAM31", "M31_A1_RULE_CTRL", "M31_A2_M3_ZERO_SHOT_SAM2")
    eval_conds = list(det_arms)

    for seq in val25:
        cnpz = v25_cache / f"{seq}.npz"
        write_mot_txt(emit_arm_from_cache(cnpz, "M31_A0_NATIVE_SAM31"), tr_root / "M31_A0_NATIVE_SAM31" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "M31_A1_RULE_CTRL"), tr_root / "M31_A1_RULE_CTRL" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "M31_A2_M3_ZERO_SHOT_SAM2", amodal_ckpt=str(S36_M3_TRAIN40_S73_CKPT)), tr_root / "M31_A2_M3_ZERO_SHOT_SAM2" / f"{seq}.txt")

    seeded_arms = ("M31_A2_M3_INDOMAIN", "M31_A3_KIN_LINK_CTRL", "M31_A4_ST_IDC_LINK", "M31_A5_ST_IDC_SPLIT_LINK")
    for seed in SEEDS:
        m3_40 = RUN / f"models/m3/m3_train40_s{seed}.pt"
        st_40 = RUN / f"models/st_idc/st_idc_train40_s{seed}.pt"
        ths = cal_by_seed[str(seed)]
        mlp_40 = _load_mlp(m3_40)
        st_40_net = _load_st(st_40)
        for arm in seeded_arms:
            eval_conds.append(f"{arm}_s{seed}")
        for seq in val25:
            cnpz = v25_cache / f"{seq}.npz"
            write_mot_txt(emit_arm_from_cache(cnpz, "M31_A2_M3_INDOMAIN", amodal_ckpt=str(m3_40)), tr_root / f"M31_A2_M3_INDOMAIN_s{seed}" / f"{seq}.txt")
            trs, _ = build_a2_tracklets_from_cache(cnpz, amodal_mlp=mlp_40)
            r3, _ = link_tracklets_bounded(trs, mode="kinematic", threshold=float(ths["tau_a3"]))
            write_mot_txt(r3, tr_root / f"M31_A3_KIN_LINK_CTRL_s{seed}" / f"{seq}.txt")
            r4, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths["tau_a4"]), st_idc_model=st_40_net)
            write_mot_txt(r4, tr_root / f"M31_A4_ST_IDC_LINK_s{seed}" / f"{seq}.txt")
            spl, _ = split_tracklets_on_severe_collision(trs)
            r5, _ = link_tracklets_bounded(spl, mode="st_idc", threshold=float(ths["tau_a5"]), st_idc_model=st_40_net)
            write_mot_txt(r5, tr_root / f"M31_A5_ST_IDC_SPLIT_LINK_s{seed}" / f"{seq}.txt")

    # 3. Unified CPU TrackEval + CLEAR on val25
    if not (c_dir / "official/metrics_summary.json").exists():
        g.cpu(
            "c_val25_7arm_3seed_score",
            command(
                "s39r2_score", "--mode", "tracker", "--dataset", "dancetrack", "--gt-split", "val",
                "--tracker-root", str(tr_root), "--conditions", ",".join(eval_conds),
                "--seqs", ",".join(val25), "--out-dir", str(c_dir / "official"), "--with-clear", mode="scorer",
            ),
        )
    sc = read(c_dir / "official/metrics_summary.json")["scores"]

    # 4. GPU 1 live batch=1 FPS/VRAM on dancetrack0004 (1,203 frames)
    prof_dir = c_dir / "gpu1_profile_0004"
    s73_m3 = RUN / f"models/m3/m3_train40_s{TEST35_SEED}.pt"
    s73_st = RUN / f"models/st_idc/st_idc_train40_s{TEST35_SEED}.pt"
    s73_ths = cal_by_seed[str(TEST35_SEED)]
    prof_summary = {}
    for arm in ("M31_A0_NATIVE_SAM31", "M31_A2_M3_ZERO_SHOT_SAM2", "M31_A2_M3_INDOMAIN", "M31_A3_KIN_LINK_CTRL", "M31_A5_ST_IDC_SPLIT_LINK"):
        args = [
            "s39r2_worker", "--physical-gpu", "1", "--img-root", str(img_val), "--det-root", str(det_v25),
            "--arm", arm, "--seqs", "dancetrack0004", "--out-dir", str(prof_dir),
            "--prob-thresh", f"{win_th:.2f}", "--batch-size", str(safe_bs), "--skip-existing",
        ]
        if arm == "M31_A2_M3_ZERO_SHOT_SAM2":
            args += ["--amodal-ckpt", str(S36_M3_TRAIN40_S73_CKPT)]
        elif arm in ("M31_A2_M3_INDOMAIN", "M31_A3_KIN_LINK_CTRL", "M31_A5_ST_IDC_SPLIT_LINK"):
            args += ["--amodal-ckpt", str(s73_m3)]
        if arm == "M31_A3_KIN_LINK_CTRL":
            args += ["--st-thresh", str(s73_ths["tau_a3"])]
        elif arm == "M31_A5_ST_IDC_SPLIT_LINK":
            args += ["--st-idc-ckpt", str(s73_st), "--st-thresh", str(s73_ths["tau_a5"])]

        if not (prof_dir / "meta" / arm / "dancetrack0004.json").exists():
            g.launch(next_guard_id(f"c_prof_{arm.lower()}_g1"), (1,), command(*args, mode="sam31"))
        pm = read(prof_dir / "meta" / arm / "dancetrack0004.json")
        prof_summary[arm] = dict(frames=pm["frames"], elapsed_seconds=pm["elapsed_seconds"], fps=pm["fps"], peak_vram_gib=pm["peak_vram_gib"])

    # 5. Downstream 200f / 260f->200f causality truncation parity on cached val25 dancetrack0004.npz
    dt4_npz = v25_cache / "dancetrack0004.npz"
    causality = {}
    for arm in ARMS:
        trunc_lim = 200 if arm in ("M31_A0_NATIVE_SAM31", "M31_A1_RULE_CTRL", "M31_A2_M3_ZERO_SHOT_SAM2", "M31_A2_M3_INDOMAIN") else 260
        am_ckpt = str(S36_M3_TRAIN40_S73_CKPT) if arm == "M31_A2_M3_ZERO_SHOT_SAM2" else str(s73_m3)
        th_val = float(s73_ths["tau_a3"] if arm == "M31_A3_KIN_LINK_CTRL" else (s73_ths["tau_a4"] if arm == "M31_A4_ST_IDC_LINK" else s73_ths["tau_a5"]))
        full_rows, diag_f = _emit_from_npz_slice(dt4_npz, arm, None, amodal_ckpt=am_ckpt, st_ckpt=str(s73_st), thresh=th_val)
        trunc_rows, _ = _emit_from_npz_slice(dt4_npz, arm, trunc_lim, amodal_ckpt=am_ckpt, st_ckpt=str(s73_st), thresh=th_val)
        f200 = _filter_rows_le_frame(full_rows, 200)
        t200 = _filter_rows_le_frame(trunc_rows, 200)
        diffs = _rows_diff(f200, t200)
        look = int(diag_f.get("max_lookahead_verified", 0))
        causality[arm] = dict(
            scope="cached_sam31_rollout_downstream_modules",
            trunc_frames=trunc_lim, prefix_checked=200,
            full_rows_le_200=len(f200), trunc_rows_le_200=len(t200),
            exact_diffs=diffs, max_lookahead_verified=look,
            passed=(diffs == 0 and look <= 60),
        )

    # 6. Aggregate 3-seed metrics + Stage C promotion gate
    summary = {}
    long_rows = []
    agg_rows = []
    for arm in ARMS:
        vals = [sc[arm]["COMBINED_SEQ"]] * 3 if arm in det_arms else [sc[f"{arm}_s{s}"]["COMBINED_SEQ"] for s in SEEDS]
        for s, v in zip(SEEDS, vals):
            long_rows.append({"arm": arm, "seed": s, **{k: v[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag")}})
        agg = {"arm": arm, "deterministic_across_seeds": arm in det_arms}
        for mk in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag"):
            arr = [float(v[mk]) for v in vals]
            agg[f"{mk}_mean"] = statistics.mean(arr)
            agg[f"{mk}_std"] = statistics.stdev(arr) if len(set(arr)) > 1 else 0.0
            agg[f"{mk}_by_seed"] = {str(s): float(v[mk]) for s, v in zip(SEEDS, vals)}
        summary[arm] = agg
        agg_rows.append({
            "arm": arm,
            "deterministic_across_seeds": arm in det_arms,
            "HOTA_mean": agg["HOTA_mean"], "HOTA_std": agg["HOTA_std"],
            "DetA_mean": agg["DetA_mean"], "DetA_std": agg["DetA_std"],
            "AssA_mean": agg["AssA_mean"], "AssA_std": agg["AssA_std"],
            "IDF1_mean": agg["IDF1_mean"], "IDF1_std": agg["IDF1_std"],
            "MOTA_mean": agg["MOTA_mean"], "MOTA_std": agg["MOTA_std"],
            "IDSW_mean": agg["IDSW_mean"],
        })

    for path, rows in ((c_dir / "val25_per_seed.csv", long_rows), (c_dir / "val25_aggregate_3seed.csv", agg_rows)):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    a0_m = summary["M31_A0_NATIVE_SAM31"]["HOTA_mean"]
    a2_zs_m = summary["M31_A2_M3_ZERO_SHOT_SAM2"]["HOTA_mean"]
    a2_in_m = summary["M31_A2_M3_INDOMAIN"]["HOTA_mean"]
    best_arm = max(ARMS, key=lambda a: summary[a]["HOTA_mean"])
    best_linked_arm = max(("M31_A3_KIN_LINK_CTRL", "M31_A4_ST_IDC_LINK", "M31_A5_ST_IDC_SPLIT_LINK"), key=lambda a: (summary[a]["HOTA_mean"], summary[a]["AssA_mean"]))
    causal_ok = all(v["passed"] for v in causality.values())

    passed = (
        (a2_in_m >= a0_m + 1.00)
        and (summary[best_arm]["HOTA_mean"] >= 72.00)
        and causal_ok
    )

    out = dict(
        at=now(),
        status="PASS" if passed else "GATE_NOT_MET",
        passed=passed,
        scope="val25_unseen_sam31_7arm_3seed",
        total_frames=total_v25_frames,
        prob_thresh_locked=win_th,
        safe_batch_size=safe_bs,
        max_peak_vram_gib_val25=vram_v25_max,
        obj_ptr_found_count=obj_ptr_found,
        obj_ptr_zero_padded_count=obj_ptr_zero,
        summary_3seed=summary,
        gpu1_profile_dancetrack0004=prof_summary,
        causality_dancetrack0004=causality,
        gates=dict(
            a0_native_hota=a0_m,
            a2_zeroshot_sam2_hota=a2_zs_m,
            a2_zeroshot_gain=a2_zs_m - a0_m,
            a2_indomain_hota=a2_in_m,
            a2_indomain_gain=a2_in_m - a0_m,
            best_arm=best_arm,
            best_arm_hota=summary[best_arm]["HOTA_mean"],
            best_linked_arm=best_linked_arm,
            best_linked_hota=summary[best_linked_arm]["HOTA_mean"],
            causal_ok=causal_ok,
            passed=passed,
        ),
    )
    write(RUN / "stage_c.json", out)
    print("S39-REV2 STAGE C VAL25:", json.dumps({k: f"{v['HOTA_mean']:.3f}+/-{v['HOTA_std']:.3f} (DetA={v['DetA_mean']:.3f}, AssA={v['AssA_mean']:.3f})" for k, v in summary.items()}, indent=2))
    print("S39-REV2 STAGE C GATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
