#!/usr/bin/env python3
"""S36-rev2 Stage D: Blind DanceTrack test35 inference (gt_read=False) and CodaBench ZIP packaging (NEVER auto-uploads)."""

import json
import math
from pathlib import Path
import zipfile

import torch

from s36_amodal import AmodalRefinerMLP
from s36_engine import emit_arm_from_cache, write_mot_txt
from s36_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision
from s36r2_common import RUN, S27, S36_V1, SUB_DIR, command, freeze, guard, next_guard_id, now, read, sha, split_sequences, write


def frame_weight_test(seq: str) -> int:
    return int(read(S27 / "test_features" / seq / "summary.json")["frames"])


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
    expected_frames = {s: frame_weight_test(s) for s in seqs}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for seq in sorted(seqs):
            src = txt_dir / f"{seq}.txt"
            if not src.exists():
                raise FileNotFoundError(f"Missing test35 prediction: {src}")
            max_fr_expected = expected_frames[seq]
            lines = [l for l in src.read_text().splitlines() if l.strip()]
            for line in lines:
                parts = line.split(",")
                assert len(parts) == 10, f"Malformed MOT line in {src}: {line}"
                fr = int(parts[0])
                tid = int(parts[1])
                x, y, w, h, sc = map(float, parts[2:7])
                assert 1 <= fr <= max_fr_expected, f"Out-of-range frame {fr} in {src} (max {max_fr_expected})"
                assert tid >= 1 and w > 0.0 and h > 0.0 and all(math.isfinite(v) for v in (x, y, w, h, sc))
            row_counts[seq] = len(lines)
            zf.write(src, arcname=f"{seq}.txt")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        if names != sorted(f"{s}.txt" for s in seqs):
            raise RuntimeError(f"ZIP entry mismatch in {zip_path}: count={len(names)}")
        if len(names) != 35:
            raise RuntimeError(f"Expected 35 sequences in {zip_path}, got {len(names)}")

    return dict(
        zip_path=str(zip_path),
        zip_bytes=zip_path.stat().st_size,
        zip_sha256=sha(zip_path),
        sequences=len(seqs),
        expected_total_frames=sum(expected_frames.values()),
        total_rows=sum(row_counts.values()),
        gt_read=False,
    )


def main():
    g = guard()
    splits = split_sequences()
    test35 = splits["test35"]
    total_test_frames = sum(frame_weight_test(s) for s in test35)
    assert len(test35) == 35 and total_test_frames == 38551, f"Unexpected test35 stats: {len(test35)} / {total_test_frames}"

    sc = read(RUN / "stage_c.json")
    cal = read(RUN / "calibration_lock.json")
    ths = cal["locked_thresholds"]

    # Always package A0 and A2; conditionally package winning ST-IDC arm strictly if it beats BOTH A2 and A3 on val25
    test_arms = ["A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE"]
    win_st = sc["gates"]["best_st_idc_arm"]
    if sc["gates"]["package_st_idc_winner_in_stage_d"]:
        test_arms.append(win_st)

    freeze("stage_d", choices={"arms": test_arms, "total_frames": total_test_frames, "package_st_idc": sc["gates"]["package_st_idc_winner_in_stage_d"]})
    d_dir = RUN / "stage_d"
    t35_cache = RUN / "cache/test35"
    m3_40_ckpt = S36_V1 / "models/m3/m3_train40.pt"
    st_40_ckpt = RUN / "models/st_idc/st_idc_train40.pt"

    # 1. Run clean S0 persistent SAM 2.1 Large ONCE on blind test35 across allowed 6 GPUs (gt_read=False)
    shards = g.distribute(test35, weight_fn=frame_weight_test)
    jobs = []
    for card, sub_seqs in shards.items():
        rid = next_guard_id(f"d_t35_s0_g{card}")
        args = [
            "s36r2_worker", "--physical-gpu", str(card), "--split", "test",
            "--arm", "A0_S0_PERSISTENT_SAM2", "--seqs", ",".join(sub_seqs),
            "--out-dir", str(d_dir), "--cache-dir", str(t35_cache), "--skip-existing",
        ]
        jobs.append((rid, (card,), command(*args, mode="sam"), None))
    g.parallel(jobs)

    # Verify gt_read=False across all 35 meta JSONs
    for seq in test35:
        m = read(d_dir / "meta/A0_S0_PERSISTENT_SAM2" / f"{seq}.json")
        if m.get("gt_read") is not False:
            raise RuntimeError(f"gt_read != False on {seq}")

    # 2. Materialize A2_S0_M3_ONLINE and (if qualified) winning ST-IDC arm from test35 cache
    for seq in test35:
        write_mot_txt(
            emit_arm_from_cache(t35_cache / f"{seq}.npz", "A2_S0_M3_ONLINE", amodal_ckpt=str(m3_40_ckpt)),
            d_dir / "tracks/A2_S0_M3_ONLINE" / f"{seq}.txt",
        )

    if len(test_arms) > 2:
        qual_st = test_arms[2]
        mlp_40 = AmodalRefinerMLP()
        mlp_40.load_state_dict(torch.load(m3_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
        mlp_40.eval()
        st_40 = STIDCNet()
        st_40.load_state_dict(torch.load(st_40_ckpt, map_location="cpu", weights_only=True)["state_dict"])
        st_40.eval()
        for seq in test35:
            trs, _ = build_a2_tracklets_from_cache(t35_cache / f"{seq}.npz", amodal_mlp=mlp_40)
            if qual_st == "A5_ST_IDC_SPLIT_LINK":
                trs, _ = split_tracklets_on_severe_collision(
                    trs, miou_thresh=float(ths["a5_split_miou"]), nu_thresh=float(ths["a5_split_nu"]), min_run_frames=int(ths["a5_min_run"])
                )
            rows, _ = link_tracklets_bounded(trs, mode="st_idc", threshold=float(ths[qual_st]), st_idc_model=st_40)
            write_mot_txt(rows, d_dir / "tracks" / qual_st / f"{seq}.txt")

    # 3. Package verified ZIPs + run live GPU 1 dancetrack0003 prefix causality check (same-pipeline live full vs trunc + cache full vs trunc)
    zip_records = {}
    test_causality = {}
    t3_full_dir = d_dir / "live_0003_full"
    t3_dir = d_dir / "causality_0003"
    for arm in test_arms:
        zip_records[arm] = verify_test35_zip(
            d_dir / "tracks" / arm,
            test35,
            SUB_DIR / f"{arm}_test35.zip",
        )
        trunc_lim = 200 if arm in ("A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE") else 260

        args_full3 = [
            "s36r2_worker", "--physical-gpu", "1", "--split", "test", "--arm", arm,
            "--seqs", "dancetrack0003", "--out-dir", str(t3_full_dir), "--skip-existing",
        ]
        args_t3 = [
            "s36r2_worker", "--physical-gpu", "1", "--split", "test", "--arm", arm,
            "--seqs", "dancetrack0003", "--out-dir", str(t3_dir),
            "--max-frames", str(trunc_lim), "--skip-existing",
        ]
        if arm != "A0_S0_PERSISTENT_SAM2":
            args_full3 += ["--amodal-ckpt", str(m3_40_ckpt)]
            args_t3 += ["--amodal-ckpt", str(m3_40_ckpt)]
        if arm in ("A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"):
            args_full3 += ["--st-idc-ckpt", str(st_40_ckpt), "--st-thresh", str(float(ths[arm]))]
            args_t3 += ["--st-idc-ckpt", str(st_40_ckpt), "--st-thresh", str(float(ths[arm]))]

        if not (t3_full_dir / "tracks" / arm / "dancetrack0003.txt").exists():
            g.launch(next_guard_id(f"d_full03_{arm.lower()}"), (1,), command(*args_full3, mode="sam"))
        if not (t3_dir / "tracks" / arm / "dancetrack0003.txt").exists():
            g.launch(next_guard_id(f"d_causal_{arm.lower()}"), (1,), command(*args_t3, mode="sam"))

        lf200 = prefix_lines(t3_full_dir / "tracks" / arm / "dancetrack0003.txt", 200)
        lt200 = prefix_lines(t3_dir / "tracks" / arm / "dancetrack0003.txt", 200)
        live_diffs = sum(1 for a, b in zip(lf200, lt200) if a != b) + abs(len(lf200) - len(lt200))

        # Also check cache full vs truncated prefix parity matching packaged ZIP outputs
        zip_200 = prefix_lines(d_dir / "tracks" / arm / "dancetrack0003.txt", 200)
        if arm in ("A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE"):
            c_rows = emit_arm_from_cache(t35_cache / "dancetrack0003.npz", arm, amodal_ckpt=str(m3_40_ckpt) if arm == "A2_S0_M3_ONLINE" else "")
            c_tr_txt = d_dir / "_tmp_cache_trunc_0003.txt"
            write_mot_txt([r for r in c_rows if int(r[0]) <= trunc_lim], c_tr_txt)
            ct200 = prefix_lines(c_tr_txt, 200)
            c_tr_txt.unlink()
        else:
            trs_tr, _ = build_a2_tracklets_from_cache(t35_cache / "dancetrack0003.npz", amodal_mlp=mlp_40, max_frame=trunc_lim)
            if arm == "A5_ST_IDC_SPLIT_LINK":
                trs_tr, _ = split_tracklets_on_severe_collision(
                    trs_tr, miou_thresh=float(ths["a5_split_miou"]), nu_thresh=float(ths["a5_split_nu"]), min_run_frames=int(ths["a5_min_run"])
                )
            c_rows, _ = link_tracklets_bounded(trs_tr, mode="st_idc", threshold=float(ths[arm]), st_idc_model=st_40)
            c_tr_txt = d_dir / "_tmp_cache_trunc_0003.txt"
            write_mot_txt(c_rows, c_tr_txt)
            ct200 = prefix_lines(c_tr_txt, 200)
            c_tr_txt.unlink()
        cache_diffs = sum(1 for a, b in zip(zip_200, ct200) if a != b) + abs(len(zip_200) - len(ct200))

        test_causality[arm] = dict(
            sequence="dancetrack0003",
            trunc_frames=trunc_lim,
            prefix_checked=200,
            full_rows_le_200=len(lf200),
            trunc_rows_le_200=len(lt200),
            diffs_le_200=live_diffs,
            cache_trunc_diffs_le_200=cache_diffs,
            gt_read=False,
            passed=(live_diffs == 0 and cache_diffs == 0),
        )
        if not test_causality[arm]["passed"]:
            raise RuntimeError(f"test35 dancetrack0003 causality FAILED for {arm}: {test_causality[arm]}")

    verif = dict(
        at=now(),
        status="PASS",
        packaged_arms=test_arms,
        st_idc_qualified=sc["gates"]["package_st_idc_winner_in_stage_d"],
        st_idc_best_arm=win_st,
        zips=zip_records,
        causality_0003=test_causality,
        gt_read=False,
        auto_upload_executed=False,
    )
    write(d_dir / "test35_packaging_verification.json", verif)
    write(RUN / "stage_d.json", verif)
    print("S36-REV2 STAGE D PASS:", json.dumps(zip_records, indent=2))


if __name__ == "__main__":
    main()
