"""Isolated S52 GPU worker: A1 smoke/parity checks, 6-epoch fitting, calibration, inference, profiling."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

import s26_trackers as native
from s47v2_runtime import verify_cuda_mapping
from s52_common import (
    DET_PY,
    LEARNED_ARMS,
    ROOT,
    RUN,
    SPEC,
    build_s52_model,
    gt_access_events,
    install_gt_guard,
    load_inventory_doc,
    load_split_doc,
    now,
    read_json,
    reset_seeds,
    sha256_file,
    write_json,
)
from s52_fit import fit_arm, init_model_for_arm, scope_fit_config
from s52_neighbor import outside_weights
from s52_online import calibrate_model, infer_group, profile_group, rollout_sequence


def _max_diff(left, right) -> float:
    for a, b in zip(left, right):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise RuntimeError(f"Parity shape/dtype mismatch: {(a.shape, a.dtype)} vs {(b.shape, b.dtype)}")
    return max((float((a - b).abs().max().item()) for a, b in zip(left, right) if a.numel()), default=0.0)


def _verify_a1_model_parity(device: torch.device) -> dict[str, Any]:
    """Run all Section 4 A1 parity, fallback, partial overlap, and isolation checks on GPU 1."""
    reset_seeds(73)
    ref = native.build_pair_model(native.B2_PAFPN).to(device).eval()
    ref_state = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}

    models = {}
    for arm in LEARNED_ARMS:
        m = init_model_for_arm(arm, 73)
        m.load_state_dict(ref_state, strict=True)
        models[arm] = m.to(device).eval()

    # 1. Exact parity on no-overlap, identical boxes, empty/single/disjoint-group, and n=0 / n=16 fallbacks.
    tokens = torch.randn(5, 49, 256, device=device)
    base_boxes = torch.tensor(
        [[0.0, 0.0, 7.0, 7.0], [2.0, 2.0, 9.0, 9.0], [4.0, 0.0, 11.0, 7.0], [0.0, 0.0, 7.0, 7.0], [2.0, 2.0, 9.0, 9.0]],
        device=device,
    )
    groups = torch.tensor([0, 0, 0, 1, 1], device=device, dtype=torch.long)

    non_overlap = base_boxes + 50.0 * torch.arange(5, device=device)[:, None]
    identical = base_boxes[:1].repeat(5, 1)
    disjoint_groups = torch.arange(5, device=device, dtype=torch.long)
    # Full enclosure -> inside all cells -> n=0 fallback; non-overlapping positive IoU? No, identical has IoU=1 & all centers inside -> n=0.
    # Also test partial overlap where n has both 0 and 16? Outside-everywhere (positive IoU=0 -> invalid) or enclosed inside large box:
    enclosing = torch.tensor([[0.0, 0.0, 100.0, 100.0], [20.0, 20.0, 30.0, 30.0]], device=device)
    enclosing_groups = torch.tensor([0, 0], device=device, dtype=torch.long)

    parity_cases = {
        "empty": (tokens[:0], base_boxes[:0], groups[:0]),
        "single": (tokens[:1], base_boxes[:1], groups[:1]),
        "non_overlap": (tokens, non_overlap, groups),
        "identical_boxes": (tokens, identical, groups),
        "no_valid_neighbors_disjoint": (tokens, base_boxes, disjoint_groups),
    }
    max_diffs: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for case_name, args in parity_cases.items():
            truth = ref.encode(*args)
            case_diffs = {}
            for arm, m in models.items():
                if arm == "K0" and case_name in ("identical_boxes",):
                    # K0 drops all neighbors; identical_boxes has valid IoU=1 neighbors for B2/BASE (zero delta, non-zero neighbor keys).
                    continue
                diff = _max_diff(m.encode(*args), truth)
                if diff > 1e-5:
                    raise RuntimeError(f"A1 parity failed on {arm}/{case_name}: {diff}")
                case_diffs[arm] = diff
            max_diffs[case_name] = case_diffs

        # Per-partition empty (n==0) and full (n==16) fallback check via outside_weights:
        v_m = models["V_OUT"]
        idx_enc = torch.tensor([[1, 0, 0], [0, 0, 0]], device=device)[:, :1]
        valid_enc = torch.tensor([[True], [True]], device=device)
        w_enc, n_enc = outside_weights(enclosing, idx_enc, valid_enc, v_m.grid_xy, v_m.bin_ids)
        # Box 0 has neighbor Box 1 (strictly inside Box 0 -> n=0 in all 4 bins); Box 1 has neighbor Box 0 (enclosing -> n=16 in all 4 bins? wait: Box 0's grid covers [0..100] -> centers outside [20..30] or some inside [20..30]).
        if not (int(n_enc[0, 0].sum().item()) == 0 and torch.all(w_enc[0, 0] == 0)):
            raise RuntimeError(f"Expected n==0 zero-delta fallback for enclosed box, got n={n_enc[0,0]}, w={w_enc[0,0]}")
        # Explicitly verify n=16 full selection fallback on a tiny box outside neighbor:
        disjoint_pair = torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]], device=device)
        w_full, n_full = outside_weights(disjoint_pair, torch.tensor([[1], [0]], device=device), valid_enc, v_m.grid_xy, v_m.bin_ids)
        if not (torch.all(n_full == 16) and torch.all(w_full == 0)):
            raise RuntimeError(f"Expected n==16 zero-delta fallback, got n={n_full}, w={w_full}")

        # 2. Partial overlap: V_OUT differs from BASE, V_ROT kept count matches V_OUT, V_HALF delta == 0.5 * V_OUT, K0 has 4 keys.
        captured = {}
        for arm, m in models.items():
            handle = m.spatial_attention.register_forward_pre_hook(
                lambda _mod, args, key=arm: captured.update({key: tuple(a.detach() for a in args)})
            )
            try:
                m.encode(tokens, base_boxes, groups)
            finally:
                handle.remove()

        base_q, base_k, base_v = captured["BASE"]
        vout_q, vout_k, vout_v = captured["V_OUT"]
        kout_q, kout_k, kout_v = captured["K_OUT"]
        kvout_q, kvout_k, kvout_v = captured["KV_OUT"]
        vhalf_q, vhalf_k, vhalf_v = captured["V_HALF"]
        vrot_q, vrot_k, vrot_v = captured["V_ROT"]
        k0_q, k0_k, k0_v = captured["K0"]

        if float((vout_v - base_v).abs().max().item()) <= 1e-4:
            raise RuntimeError("V_OUT did not modify attention value tensor on overlapping boxes")
        if k0_k.shape[1] != 4 or k0_v.shape[1] != 4:
            raise RuntimeError(f"K0 key/value length expected 4, got {k0_k.shape[1]}")
        if not (torch.equal(vout_k, base_k) and torch.equal(kout_v, base_v)):
            raise RuntimeError("Key/Value isolation violated in V_OUT or K_OUT")
        if float((kout_k - vout_v).abs().max().item()) > 1e-6 or float((kvout_k - kvout_v).abs().max().item()) > 1e-6:
            raise RuntimeError("K_OUT/KV_OUT delta consistency failed")
        if float((vhalf_v - 0.5 * (base_v + vout_v)).abs().max().item()) > 1e-6:
            raise RuntimeError("V_HALF half-delta check failed")

        counts = {}
        for arm in ("V_OUT", "V_ROT"):
            rec = []
            models[arm].audit = lambda valid, n, buf=rec: buf.append((valid.cpu(), n.cpu()))
            models[arm].encode(tokens, base_boxes, groups)
            models[arm].audit = None
            counts[arm] = rec[0]
        if not (torch.equal(counts["V_OUT"][0], counts["V_ROT"][0]) and torch.equal(counts["V_OUT"][1], counts["V_ROT"][1])):
            raise RuntimeError("V_ROT kept-cell counts differ from V_OUT")

    # 3. Group isolation gradient check
    for arm, m in models.items():
        x = tokens.clone().requires_grad_()
        f, l, _ = m.encode(x, base_boxes, groups)
        loss = f[:3, 0].square().sum() + l[:3].square().mean()
        (grad_x,) = torch.autograd.grad(loss, x)
        if int(grad_x[3:].count_nonzero().item()) != 0:
            raise RuntimeError(f"Group isolation failed in A1 for {arm}")

    return {
        "status": "PASS",
        "parity_max_diffs": max_diffs,
        "k0_key_len": int(k0_k.shape[1]),
        "v_out_max_value_delta": float((vout_v - base_v).abs().max().item()),
        "v_half_max_err": float((vhalf_v - 0.5 * (base_v + vout_v)).abs().max().item()),
        "v_rot_same_kept_counts": True,
        "group_isolation": True,
    }


def run_a1_smoke(attempt: Path, a0_dir: Path, physical: int, device: torch.device) -> None:
    if physical != 1:
        raise RuntimeError(f"A1 smoke must run on physical GPU 1, got {physical}")
    inv_doc = load_inventory_doc()
    split_doc = load_split_doc()
    a1_dir = attempt / "stage_a1"
    a1_dir.mkdir(parents=True, exist_ok=False)

    parity_report = _verify_a1_model_parity(device)

    # 12-step smoke fit on D scope for all 7 arms (disposable, never continued)
    smoke_fits: dict[str, Any] = {}
    for arm in LEARNED_ARMS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        summary = fit_arm("D", arm, 73, a1_dir / "fits" / arm, inv_doc, split_doc, device, physical, smoke=True)
        for blk, info in summary["gradient_union"].items():
            if info["nonzero_finite_union"] <= 0:
                raise RuntimeError(f"A1 12-step smoke zero gradient union for {arm}/{blk}")
        smoke_fits[arm] = {
            "steps": summary["steps"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "steady_seconds_per_step": summary["steady_seconds_per_step"],
            "peak_bytes": summary["peak_bytes"],
            "gradient_union": summary["gradient_union"],
            "raw_sample_stream_sha256": summary["curves"][0]["raw_sample_stream_sha256"],
        }

    # Verify identical raw sample streams across all 7 A1 smoke fits
    streams = {v["raw_sample_stream_sha256"] for v in smoke_fits.values()}
    if len(streams) != 1:
        raise RuntimeError(f"A1 D smoke raw sample streams diverged: {streams}")

    # 200-frame prefix rollout on dancetrack0001 (zero GT) for PLAIN & HYBRID using disposable V_OUT init
    install_gt_guard(set())
    reader = native.FeatureReader("train", "dancetrack0001", kind="pafpn", min_conf=None)
    from s27_pair import truncated

    sub = truncated(reader, 200)
    smoke_model = init_model_for_arm("V_OUT", 73).to(device).eval()
    prefix_checks = {}
    for policy in ("PLAIN", "HYBRID"):
        rows, logs = rollout_sequence(
            "V_OUT", policy, smoke_model, (0.40, 0.43, 0.36), 73, sub, 200, device, collect_ledger=True, counter=None
        )
        prefix_checks[policy] = {"rows": len(rows), "frames": len(logs), "gt_read": False, "status": "PASS"}

    # Mock export round-trip check
    mock_path = a1_dir / "mock_export_roundtrip.json"
    mock_payload = {"status": "PASS", "parity": parity_report, "smoke_fits": smoke_fits, "prefix_200": prefix_checks}
    write_json(mock_path, mock_payload)
    assert read_json(mock_path) == mock_payload

    write_json(
        a1_dir / "smoke.json",
        {
            "status": "PASS",
            "at": now(),
            "physical_gpu": physical,
            "parity": parity_report,
            "smoke_fits": smoke_fits,
            "prefix_200_dancetrack0001": prefix_checks,
            "gt_access_events": gt_access_events(),
        },
    )
    print("A1 parity, 7x12-step smoke, 200-frame PLAIN/HYBRID prefix, and mock export PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("a1_smoke", "fit", "cal", "infer", "profile"))
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--scope", choices=("D", "PF"))
    parser.add_argument("--arm", choices=LEARNED_ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--policy", choices=("PLAIN", "HYBRID"))
    parser.add_argument("--cal_mode", choices=("AUTO", "FIXED"))
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--fit_dir", type=Path)
    parser.add_argument("--cal_receipt", type=Path)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()

    if Path(sys.executable) != DET_PY or not args.attempt.resolve().is_relative_to(RUN.resolve()):
        raise RuntimeError("Invalid worker executable or attempt path")

    a0_dir = args.attempt / "stage_a0"
    a0_receipt = read_json(a0_dir / "preflight.json")
    if a0_receipt["status"] != "PASS_ASSET_LOCKS" or sha256_file(a0_dir / "asset_locks.json") != a0_receipt["asset_locks_sha256"]:
        raise RuntimeError("Missing or invalid A0 asset locks")

    inv_doc = load_inventory_doc()
    split_doc = load_split_doc()

    # Install strict split-scoped GT boundary BEFORE any CUDA or data reads
    if args.action == "a1_smoke":
        fit_meta, _, _ = scope_fit_config("D", inv_doc, split_doc)
        allowed_gt = {Path(meta["path"]) / "gt/gt.txt" for meta in fit_meta.values()}
    elif args.action == "fit":
        fit_meta, _, _ = scope_fit_config(args.scope, inv_doc, split_doc)
        allowed_gt = {Path(meta["path"]) / "gt/gt.txt" for meta in fit_meta.values()}
    elif args.action == "cal":
        tails = SPEC["data"]["dev_training_tails"] if args.scope == "D" else inv_doc["calibration"]
        allowed_gt = {Path(inv_doc["train"][s]["path"]) / "gt/gt.txt" for s in tails}
    else:
        allowed_gt = set()

    if args.scope == "PF" and args.action in ("fit", "cal", "infer"):
        d_dec_path = args.attempt / "stage_d/decision.json"
        if not d_dec_path.is_file():
            raise RuntimeError("S52 P/F requires D decision.json written before opening train40 GT")

    install_gt_guard(allowed_gt, allow_historical=False)

    props = verify_cuda_mapping(args.physical, args.uuid)
    device = torch.device("cuda:0")
    receipt_tag = f"{args.action}_{args.scope or 'D'}_{args.arm or 'all'}_s{args.seed or 73}_{args.policy or 'none'}_{args.cal_mode or 'none'}_gpu{args.physical}"
    write_json(
        args.attempt / "device_receipts" / f"{receipt_tag}.json",
        {
            "at": now(),
            "physical_index": args.physical,
            "uuid": args.uuid,
            "name": props.name,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cuda_device_order": os.environ["CUDA_DEVICE_ORDER"],
            "logical": "cuda:0",
            "total_memory_bytes": int(props.total_memory),
        },
    )

    if args.action == "a1_smoke":
        run_a1_smoke(args.attempt, a0_dir, args.physical, device)
    elif args.action == "fit":
        fit_arm(args.scope, args.arm, args.seed, args.dest, inv_doc, split_doc, device, args.physical, smoke=False)
    elif args.action == "cal":
        calibrate_model(args.scope, args.arm, args.seed, args.fit_dir, args.dest, inv_doc, device)
    elif args.action == "infer":
        infer_group(
            args.scope,
            args.arm,
            args.seed,
            args.policy,
            args.cal_mode,
            args.cal_receipt,
            args.fit_dir,
            args.dest,
            inv_doc,
            split_doc,
            device,
            args.physical,
        )
    elif args.action == "profile":
        det_ckpt = Path(read_json(a0_dir / "asset_locks.json")["detector_checkpoint"]["path"])
        if sha256_file(det_ckpt) != SPEC["data"]["detector_sha256"]:
            raise RuntimeError("Detector checkpoint SHA mismatch")
        profile_group(
            args.arm,
            args.seed,
            args.policy,
            args.cal_receipt,
            args.fit_dir,
            args.dest,
            inv_doc,
            det_ckpt,
            device,
            args.physical,
        )

    write_json(args.attempt / "gt_logs" / f"{receipt_tag}.json", {"at": now(), "events": gt_access_events()})


if __name__ == "__main__":
    main()
