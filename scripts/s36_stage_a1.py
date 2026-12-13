#!/usr/bin/env python3
"""S36 Stage A1: Unseen DanceTrack val25 online anchor (A0 vs A1 vs A2), train40 caching, M3 training, GPU1 FPS & 200f causality."""

import json
from pathlib import Path

from s36_amodal import train_amodal_model
from s36_common import RUN, S26, command, freeze, guard, next_guard_id, now, read, spec, split_sequences, write
from s36_engine import emit_arm_from_cache, write_mot_txt


def frame_weight_train(seq: str) -> int:
    return int(read(S26 / "detector_features/train" / seq / "summary.json")["frames"])


def frame_weight_val(seq: str) -> int:
    return int(read(S26 / "detector_features/val" / seq / "summary.json")["frames"])


def run_parallel_s0(g, prefix: str, split: str, seqs: list[str], out_dir: Path, cache_dir: Path):
    w_fn = frame_weight_train if split == "train" else frame_weight_val
    shards = g.distribute(seqs, weight_fn=w_fn)
    jobs = []
    for card, sub_seqs in shards.items():
        rid = next_guard_id(f"{prefix}_a0_g{card}")
        args = [
            "s36_worker",
            "--physical-gpu", str(card),
            "--split", split,
            "--arm", "A0_S0_PERSISTENT_SAM2",
            "--seqs", ",".join(sub_seqs),
            "--out-dir", str(out_dir),
            "--cache-dir", str(cache_dir),
            "--skip-existing",
        ]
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


def main():
    g = guard()
    proto = spec()
    splits = split_sequences()
    train40 = splits["train40"]
    motion_train32 = splits["motion_train32"]
    val25 = splits["val25"]

    a1_arms = ("A0_S0_PERSISTENT_SAM2", "A1_S0_RULE_CTRL", "A2_S0_M3_ONLINE")
    freeze("stage_a1", choices={"train40": len(train40), "val25": len(val25), "arms": list(a1_arms), "s0": "td0.50_tn0.30_tl25"})

    # 1. Run clean S0 persistent SAM 2.1 Large ONCE on train40 (caches telemetry + 256-dim obj_ptr for M3 & Stage B ST-IDC)
    t40_cache = RUN / "cache/train40"
    t40_out = RUN / "train40_s0_rollout"
    run_parallel_s0(g, "a1_t40", "train", train40, t40_out, t40_cache)

    # 2. Train Stage-B internal M3 on motion_train32 AND Stage-A1/C final M3 on full train40 (zero val25 leakage!)
    m3_dir = RUN / "models/m3"
    m3_32_ckpt = m3_dir / "m3_train32.pt"
    m3_40_ckpt = m3_dir / "m3_train40.pt"
    m3_32_summary = train_amodal_model(
        cache_dir=t40_cache,
        train_seqs=motion_train32,
        out_ckpt=m3_32_ckpt,
        curve_csv=m3_dir / "m3_train32_curve.csv",
        seed=73,
        epochs=16,
        device="cpu",
    )
    m3_40_summary = train_amodal_model(
        cache_dir=t40_cache,
        train_seqs=train40,
        out_ckpt=m3_40_ckpt,
        curve_csv=m3_dir / "m3_train40_curve.csv",
        seed=73,
        epochs=16,
        device="cpu",
    )

    # 3. Run clean S0 persistent SAM 2.1 Large ONCE on unseen val25 (caches val25 telemetry + obj_ptr for Stage C reuse!)
    a1_dir = RUN / "stage_a1"
    v25_cache = RUN / "cache/val25"
    run_parallel_s0(g, "a1_v25", "val", val25, a1_dir, v25_cache)

    # Materialize strictly online A1_S0_RULE_CTRL and A2_S0_M3_ONLINE from cached S0 val25 telemetry
    for seq in val25:
        cnpz = v25_cache / f"{seq}.npz"
        write_mot_txt(emit_arm_from_cache(cnpz, "A1_S0_RULE_CTRL"), a1_dir / "tracks/A1_S0_RULE_CTRL" / f"{seq}.txt")
        write_mot_txt(emit_arm_from_cache(cnpz, "A2_S0_M3_ONLINE", amodal_ckpt=str(m3_40_ckpt)), a1_dir / "tracks/A2_S0_M3_ONLINE" / f"{seq}.txt")

    # 4. Score all 3 strictly online arms on unseen DanceTrack val25 via CPU TrackEval + CLEAR
    score_dir = a1_dir / "official"
    g.cpu(
        "stage_a1_val25_score",
        command(
            "s36_score",
            "--tracker-root", str(a1_dir / "tracks"),
            "--conditions", ",".join(a1_arms),
            "--seqs", ",".join(val25),
            "--gt-split", "val",
            "--out-dir", str(score_dir),
            "--with-clear",
            mode="scorer",
        ),
    )
    val_scores = read(score_dir / "metrics_summary.json")

    # 5. Live GPU 1 batch=1 FPS/VRAM profiling + 200f physical truncation parity on dancetrack0004 (A0, A1, A2)
    prof_dir = a1_dir / "gpu1_profile_0004"
    trunc_dir = a1_dir / "causality_0004"
    prof_summary = {}
    causality = {}
    for arm in a1_arms:
        if arm == "A0_S0_PERSISTENT_SAM2":
            pmeta = read(a1_dir / "meta/A0_S0_PERSISTENT_SAM2/dancetrack0004.json")
            if int(pmeta["physical_gpu"]) != 1:
                g.launch(
                    next_guard_id(f"a1_prof_{arm.lower()}"),
                    (1,),
                    command(
                        "s36_worker", "--physical-gpu", "1", "--split", "val", "--arm", arm,
                        "--seqs", "dancetrack0004", "--out-dir", str(prof_dir), "--skip-existing", mode="sam",
                    ),
                )
                pmeta = read(prof_dir / "meta" / arm / "dancetrack0004.json")
        else:
            args_full = [
                "s36_worker", "--physical-gpu", "1", "--split", "val", "--arm", arm,
                "--seqs", "dancetrack0004", "--out-dir", str(prof_dir), "--skip-existing",
            ]
            if arm == "A2_S0_M3_ONLINE":
                args_full += ["--amodal-ckpt", str(m3_40_ckpt)]
            if not (prof_dir / "meta" / arm / "dancetrack0004.json").exists():
                g.launch(next_guard_id(f"a1_prof_{arm.lower()}"), (1,), command(*args_full, mode="sam"))
            pmeta = read(prof_dir / "meta" / arm / "dancetrack0004.json")

        prof_summary[arm] = dict(
            frames=pmeta["frames"],
            elapsed_seconds=pmeta["elapsed_seconds"],
            fps=pmeta["fps"],
            peak_vram_gib=pmeta["peak_vram_gib"],
        )

        args_tr = [
            "s36_worker", "--physical-gpu", "1", "--split", "val", "--arm", arm,
            "--seqs", "dancetrack0004", "--out-dir", str(trunc_dir), "--max-frames", "200", "--skip-existing",
        ]
        if arm == "A2_S0_M3_ONLINE":
            args_tr += ["--amodal-ckpt", str(m3_40_ckpt)]
        if not (trunc_dir / "tracks" / arm / "dancetrack0004.txt").exists():
            g.launch(next_guard_id(f"a1_causal_{arm.lower()}"), (1,), command(*args_tr, mode="sam"))
        full_src = (prof_dir / "tracks" / arm / "dancetrack0004.txt") if (prof_dir / "tracks" / arm / "dancetrack0004.txt").exists() else (a1_dir / "tracks" / arm / "dancetrack0004.txt")
        full_200 = prefix_lines(full_src, 200)
        trunc_200 = prefix_lines(trunc_dir / "tracks" / arm / "dancetrack0004.txt", 200)
        diffs = sum(1 for a, b in zip(full_200, trunc_200) if a != b) + abs(len(full_200) - len(trunc_200))
        causality[arm] = dict(
            trunc_frames=200,
            prefix_checked=200,
            full_rows_le_200=len(full_200),
            trunc_rows_le_200=len(trunc_200),
            exact_diffs=diffs,
            passed=(diffs == 0),
        )

    # Check Stage A1 Online Gate
    a0_m = val_scores["scores"]["A0_S0_PERSISTENT_SAM2"]["COMBINED_SEQ"]
    a1_m = val_scores["scores"]["A1_S0_RULE_CTRL"]["COMBINED_SEQ"]
    a2_m = val_scores["scores"]["A2_S0_M3_ONLINE"]["COMBINED_SEQ"]

    vram_list = [read(p)["peak_vram_gib"] for p in (a1_dir / "meta/A0_S0_PERSISTENT_SAM2").glob("*.json")]
    vram_list += [r["peak_vram_gib"] for r in prof_summary.values()]
    max_vram = float(max(vram_list))

    gate = proto["gates"]["stage_a1_val25_online_gate"]
    dh_a2_a0 = float(a2_m["HOTA"] - a0_m["HOTA"])
    beats_a1 = float(a2_m["HOTA"]) > float(a1_m["HOTA"])
    causal_ok = all(c["passed"] for c in causality.values())

    passed = (
        float(a2_m["HOTA"]) >= float(gate["a2_s0_m3_online_min_hota"])
        and dh_a2_a0 >= float(gate["a2_minus_a0_min_hota"])
        and beats_a1
        and max_vram <= float(gate["max_peak_vram_gib"])
        and causal_ok
    )

    out = dict(
        at=now(),
        scope="val25_unseen",
        m3_train32=m3_32_summary,
        m3_train40=m3_40_summary,
        gate=gate,
        a2_hota=float(a2_m["HOTA"]),
        a2_minus_a0_hota=dh_a2_a0,
        a2_beats_a1=beats_a1,
        max_peak_vram_gib=max_vram,
        causality_passed=causal_ok,
        passed=passed,
        combined={a: val_scores["scores"][a]["COMBINED_SEQ"] for a in a1_arms},
        clear_overlap=val_scores["clear_overlap"],
        gpu1_profile_dancetrack0004=prof_summary,
        causality_dancetrack0004=causality,
    )
    write(RUN / "stage_a1.json", out)
    print("STAGE A1 VAL25 RESULT:", json.dumps(out["combined"], indent=2))
    print(f"STAGE A1 GATE PASSED={passed} (A2={a2_m['HOTA']:.3f}, A2-A0={dh_a2_a0:+.3f}, A1={a1_m['HOTA']:.3f}, VRAM={max_vram:.3f})")
    if not passed:
        raise RuntimeError(f"Stage A1 online val25 gate FAILED: A2={a2_m['HOTA']:.3f} (<68.0 or delta<2.0)")


if __name__ == "__main__":
    main()
