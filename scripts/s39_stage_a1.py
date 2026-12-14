#!/usr/bin/env python3
"""S39 Stage A1: GPU 1 smoke & VRAM/speed/HOTA gate on DanceTrack val dancetrack0004 (1,203 frames)."""

import json
import numpy as np

from s39_amodal import FEAT_DIM, build_features_from_cache_npz
from s39_common import DANCE_ROOT, RUN, S26, command, freeze, guard, next_guard_id, now, read, spec, write


def main():
    g = guard()
    assert read(RUN / "stage_a0.json").get("status") == "PASS", "Stage A0 must PASS before Stage A1"
    proto = spec()
    gate = proto["gates"]["stage_a1_smoke_gate"]

    freeze("stage_a1", choices={"seq": "dancetrack0004", "frames": 1203, "physical_gpu": 1})

    a1_dir = RUN / "stage_a1"
    cache_dir = a1_dir / "cache"
    seq = "dancetrack0004"
    arm = "M31_A0_NATIVE_SAM31"

    txt_path = a1_dir / "tracks" / arm / f"{seq}.txt"
    meta_path = a1_dir / "meta" / arm / f"{seq}.json"
    npz_path = cache_dir / f"{seq}.npz"

    if not (txt_path.exists() and meta_path.exists() and npz_path.exists()):
        g.launch(
            next_guard_id("a1_smoke_dt0004_g1"),
            (1,),
            command(
                "s39_worker",
                "--physical-gpu", "1",
                "--img-root", str(DANCE_ROOT / "val"),
                "--det-root", str(S26 / "detector_features/val"),
                "--arm", arm,
                "--seqs", seq,
                "--out-dir", str(a1_dir),
                "--cache-dir", str(cache_dir),
                "--skip-existing",
                mode="sam31",
            ),
        )

    meta = read(meta_path)
    npz = np.load(npz_path)
    feats = build_features_from_cache_npz(npz)
    assert feats.ndim == 2 and feats.shape[1] == FEAT_DIM
    finite_ok = bool(np.isfinite(feats).all() and np.isfinite(npz["nu"]).all() and np.isfinite(npz["ell"]).all() and np.isfinite(npz["miou"]).all())
    assert finite_ok, "Non-finite feature telemetry in Stage A1"

    if not (a1_dir / "official/metrics_summary.json").exists():
        g.cpu(
            "a1_dt0004_score",
            command(
                "s39_score",
                "--mode", "tracker",
                "--dataset", "dancetrack",
                "--gt-split", "val",
                "--tracker-root", str(a1_dir / "tracks"),
                "--conditions", arm,
                "--seqs", seq,
                "--out-dir", str(a1_dir / "official"),
                "--with-clear",
                mode="scorer",
            ),
        )

    sc = read(a1_dir / "official/metrics_summary.json")["scores"][arm]["COMBINED_SEQ"]
    hota = float(sc["HOTA"])
    peak_vram = float(meta["peak_vram_gib"])
    elapsed = float(meta["elapsed_seconds"])
    fps = float(meta["fps"])
    # train40 (41,796) + val25 (25,508) = 67,304 frames across 6 GPUs
    proj_hours = elapsed * (67304.0 / float(meta["frames"])) / 6.0 / 3600.0

    passed = (
        (peak_vram <= 22.0)
        and (proj_hours <= 4.0)
        and (hota >= 62.0)
        and finite_ok
        and int(meta["telemetry"]["non_finite_events"]) == 0
    )

    nu_arr = npz["nu"].astype(np.float32)
    ell_arr = npz["ell"].astype(np.float32)
    miou_arr = npz["miou"].astype(np.float32)
    has_det = npz["has_det"].astype(bool)

    payload = dict(
        at=now(),
        status="PASS" if passed else "GATE_FAIL",
        passed=passed,
        sequence=seq,
        frames=int(meta["frames"]),
        elapsed_seconds=elapsed,
        fps=fps,
        peak_vram_gib=peak_vram,
        projected_6gpu_train40_val25_hours=proj_hours,
        gate_thresholds=gate,
        metrics=sc,
        feature_telemetry={
            "rows": int(len(npz["frames"])),
            "feature_dim": FEAT_DIM,
            "all_finite": finite_ok,
            "yolox_matched_fraction": float(has_det.mean()) if len(has_det) else 0.0,
            "nu_mean": float(nu_arr.mean()),
            "nu_p10": float(np.percentile(nu_arr, 10)),
            "ell_mean": float(ell_arr.mean()),
            "miou_mean": float(miou_arr.mean()),
            **meta["telemetry"],
        },
        note_on_obj_ptr="256d SAM 3.1 obj_ptr extracted" if meta["telemetry"]["obj_ptr_found_count"] > 0 else "zero-padded 256d slot",
    )
    write(RUN / "stage_a1.json", payload)
    print("S39 STAGE A1:", json.dumps(payload, indent=2))
    if not passed:
        raise RuntimeError(f"Stage A1 gate FAILED: vram={peak_vram:.2f}, proj_h={proj_hours:.2f}, hota={hota:.3f}")


if __name__ == "__main__":
    main()
