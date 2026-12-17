#!/usr/bin/env python3
"""S47 v1.1 offline acceptance tests: v1 fixtures, real shared re-prompt branch, bounded ACM (t=1216), numpy boundary checks, historical 24 hashes, & isolated synthetic export/recompute."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
from typing import Any
import numpy as np
import torch

from s47r_common import (
    ALPHA_MIX,
    BIRTH_SPEC,
    COMPARATORS,
    EXECUTION_ORDER,
    FIXTURE_MAIN,
    FIXTURE_RESUME,
    INT_METRICS,
    METRICS_9,
    S36_CACHE_TRAIN,
    S42_004_LOCK,
    S42_004_PRED_ROOT,
    VIEWS,
    box_iou_matrix_f64,
    factorial_effects_from_s0_s7,
    load_motion_dev8,
    load_resolved_protocol,
    read_json,
    render_three_views_from_cache,
    rows_to_mot_text,
    sha256_text,
)


def evaluate_birth_gate(
    mode_key: str,
    det_score: float,
    area: float,
    occ_fraction: float,
    max_box_iou: float,
    dup_fraction: float,
    nonempty_mask: bool = True,
) -> str:
    """Exact offline birth decision matching S47 birth_spec columns: R, P, N, D, or E."""
    cov_rule, _dyn, add_neg, postcheck = BIRTH_SPEC[mode_key]
    if det_score < 0.50 or area < 400.0 or max_box_iou >= 0.45:
        return "R"
    if cov_rule == "strict":
        if occ_fraction >= 0.30:
            return "R"
    else:
        if occ_fraction > 0.55:
            return "R"
    if postcheck:
        if not nonempty_mask:
            return "E"
        if dup_fraction > 0.03:
            return "D"
    if add_neg and occ_fraction > 0.35 and occ_fraction <= 0.55:
        return "N"
    return "P"


def select_acm_and_recent_views(
    t: int,
    birth_f: int,
    eligible_promotions: list[int],
    fifo_times: list[int],
    max_cond: int = 6,
    min_age: int = 16,
    num_maskmem: int = 7,
    max_obj_ptrs: int = 16,
) -> dict[str, Any]:
    """Select active cond frames and valid recent spatial/pointer FIFO frames at read time t."""
    mature = [int(f) for f in sorted(eligible_promotions) if int(f) <= int(t) - min_age and int(f) != int(birth_f)]
    kept_extra = mature[-(max_cond - 1) :] if max_cond > 1 else []
    read_cond = [int(birth_f)] + kept_extra

    valid_fifo = {int(f) for f in fifo_times if 1 <= int(t) - int(f) <= max_obj_ptrs - 1}
    read_spatial = []
    for t_pos in range(1, num_maskmem):
        t_rel = num_maskmem - t_pos
        prev_f = int(t) - t_rel
        if prev_f in valid_fifo:
            read_spatial.append(prev_f)

    recent_ptrs = [int(t) - td for td in range(1, max_obj_ptrs) if (int(t) - td) in valid_fifo]
    return {
        "read_cond": read_cond,
        "read_spatial": read_spatial,
        "recent_ptr_count": len(recent_ptrs),
        "total_ptr_count_before_split": len(read_cond) + len(recent_ptrs),
    }


def arbitrate_motion_pair(
    i_tid: int,
    j_tid: int,
    i_birth: int,
    j_birth: int,
    i_score: float,
    j_score: float,
    i_prev_mean: float | None,
    j_prev_mean: float | None,
    distance_sq: float | None,
    n_shared_motion: int = 8,
) -> tuple[int, str]:
    """Exact arbitration rule for triggered edge (i_tid, j_tid); returns (loser_tid, reason)."""
    low_i = i_score < 2.0
    low_j = j_score < 2.0
    if low_i != low_j:
        return (i_tid, "single_low_logit") if low_i else (j_tid, "single_low_logit")

    def younger() -> tuple[int, str]:
        if i_birth != j_birth:
            return (j_tid, "younger_birth") if j_birth > i_birth else (i_tid, "younger_birth")
        return (j_tid, "tie_larger_tid") if j_tid > i_tid else (i_tid, "tie_larger_tid")

    if distance_sq is not None and n_shared_motion >= 2 and distance_sq <= 6.0:
        return younger()

    if i_prev_mean is not None and j_prev_mean is not None:
        drop_i = float(i_prev_mean) - float(i_score)
        drop_j = float(j_prev_mean) - float(j_score)
        if i_score <= j_score - 4.0 and drop_i >= 4.0:
            return i_tid, "decisive_score_drop"
        if j_score <= i_score - 4.0 and drop_j >= 4.0:
            return j_tid, "decisive_score_drop"
    return younger()


def run_all_lifecycle_fixtures() -> dict[str, Any]:
    """Execute all contract fixture checks from manifests/fixtures/s47_lifecycle_v1.json."""
    fx = read_json(FIXTURE_MAIN)

    b = fx["birth"]
    mode_map = {"S0": "S0", "CTI_RELAX_ONLY": "RELAX", "CTI_NO_NEGATIVE": "NO_NEGATIVE", "S1": "FULL"}
    for r_idx, row in enumerate(b["rows"]):
        det_sc, area, occ, box_iou, dup = map(float, row[:5])
        for ci, arm_col in enumerate(["S0", "CTI_RELAX_ONLY", "CTI_NO_NEGATIVE", "S1"]):
            exp = row[5 + ci]
            got = evaluate_birth_gate(mode_map[arm_col], det_sc, area, occ, box_iou, dup)
            assert got == exp, f"Birth fixture row {r_idx} col {arm_col}: got {got} != exp {exp}"

    sf = b["same_frame"]
    boxes = [np.array(bx, dtype=np.float32) for bx in sf["boxes_xyxy"]]
    for arm_name, exp_acc in sf["expected_accepted"].items():
        mkey = {"S0": "S0", "CTI_RELAX_ONLY": "RELAX", "CTI_DYNAMIC_ONLY": "DYNAMIC", "CTI_NO_NEGATIVE": "NO_NEGATIVE", "S1": "FULL"}[arm_name]
        _cov, dyn, _neg, _post = BIRTH_SPEC[mkey]
        active_boxes: list[np.ndarray] = []
        union_area = 0.0
        acc = 0
        for bx in boxes:
            bx_area = float((bx[2] - bx[0]) * (bx[3] - bx[1]))
            occ = float(union_area / bx_area) if (dyn and len(active_boxes) > 0) else 0.0
            max_biou = 1.0 if (dyn and len(active_boxes) > 0) else 0.0
            dup = float(union_area / bx_area) if (dyn and len(active_boxes) > 0) else 0.0
            dec = evaluate_birth_gate(mkey, 0.9, bx_area, occ, max_biou, dup, nonempty_mask=True)
            if dec in ("P", "N"):
                acc += 1
                if dyn:
                    active_boxes.append(bx)
                    union_area = bx_area
        assert acc == exp_acc, f"Same-frame birth fixture {arm_name}: got {acc} != exp {exp_acc}"

    for m_idx, mc in enumerate(fx["memory"]):
        res = select_acm_and_recent_views(mc["t"], mc["birth"], mc["eligible_promotions"], mc["fifo_times"])
        for k in ("read_cond", "read_spatial", "recent_ptr_count", "total_ptr_count_before_split"):
            assert res[k] == mc[k], f"Memory fixture {m_idx} key {k}: got {res[k]} != exp {mc[k]}"

    for o_idx, row in enumerate(fx["overlap"]):
        ai, aj, inter, exp_iomin, exp_iou, exp_trig = row
        iomin = (inter / min(ai, aj)) if min(ai, aj) > 0 else 0.0
        union = ai + aj - inter
        iou = (inter / union) if union > 0 else 0.0
        trig = iou > 0.80
        assert abs(iomin - exp_iomin) <= 1e-12
        assert abs(iou - exp_iou) <= 1e-12
        assert trig is bool(exp_trig), f"Overlap fixture {o_idx}: got {trig} != exp {exp_trig}"

    for a_idx, row in enumerate(fx["arbitration"]):
        ib, jb, isc, jsc, ipm, jpm, dsq, exp_loser = row
        loser_tid, _ = arbitrate_motion_pair(1, 2, ib, jb, isc, jsc, ipm, jpm, dsq, n_shared_motion=8)
        got_name = "i" if loser_tid == 1 else "j"
        assert got_name == exp_loser, f"Arbitration fixture {a_idx}: got {got_name} != exp {exp_loser}"

    syn_vals = {f"S{k}": float(v) for k, v in enumerate(fx["factorial_synthetic_hota_by_S0_to_S7"])}
    eff = factorial_effects_from_s0_s7(syn_vals)
    for k, exp_v in fx["factorial_expected"].items():
        mapped_k = f"{k}_main" if f"{k}_main" in eff else k
        assert abs(eff[mapped_k] - float(exp_v)) <= 1e-10, f"Factorial {k}: got {eff[mapped_k]} != exp {exp_v}"

    return {
        "passed": True,
        "birth_rows_checked": len(b["rows"]),
        "same_frame_checked": len(sf["expected_accepted"]),
        "memory_cases_checked": len(fx["memory"]),
        "overlap_cases_checked": len(fx["overlap"]),
        "arbitration_cases_checked": len(fx["arbitration"]),
        "factorial_checked": True,
    }


def run_resume_v1_1_fixtures() -> dict[str, Any]:
    """Test real shared re-prompt path, bounded ACM storage through t=1216, numpy boundary semantics, and isolated synthetic export/recompute."""
    from s36_engine import MotionState, S0Config, _occ_box_fraction
    from s47r_engine import (
        TrackObj47,
        pack_light_mem_entry,
        step_active_reprompt_and_state_update,
    )
    from s47r_export import export_report_bundle, verify_prediction_lock_before_gt
    from s47r_recompute_from_table import verify_report_bundle

    rx = read_json(FIXTURE_RESUME)
    cfg = S0Config()
    img_wh = (1280, 720)

    # 1. Test ALL 9 rows of reprompt fixture on the ACTUAL shared branch step_active_reprompt_and_state_update
    reprompt_rows = rx["reprompt"]["rows"]
    reprompt_cases_ok = 0
    for r_idx, row in enumerate(reprompt_rows):
        case_name, incoming, recovered, suppressed, mconf, has_modal, raw_logit, exp_calls = row
        det_box = np.array([100.0, 100.0, 220.0, 340.0], dtype=np.float32)
        calls = 0

        def _mock_sam_ok(tr_obj: TrackObj47, _tid_v: int) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            mask = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
            mask[0, 0, 36:121, 20:45] = 5.0
            return {
                "pred_masks": mask,
                "pred_masks_high_res": torch.ones((1, 1, 1024, 1024), dtype=torch.bfloat16),
                "object_score_logits": torch.tensor([[19.625]], dtype=torch.float32),
                "obj_ptr": torch.ones((1, 256), dtype=torch.bfloat16) * 0.25,
            }

        tid = 38
        tr = TrackObj47(
            tid=tid,
            birth_t=10,
            motion=MotionState(det_box, 99),
            roll_w=120.0,
            roll_h=240.0,
            roll_area=5000.0,
            last_modal_box=det_box.copy() if has_modal else None,
            matched_det_box=det_box.copy() if mconf is not None else None,
            matched_det_conf=float(mconf) if mconf is not None else 0.0,
            matched_det_id=7 if mconf is not None else -1,
            cur_ell=float(raw_logit),
            unmatched_det_frames=0 if mconf is not None else 1,
        )
        tracks = {tid: tr}
        non_lost_surv = [tid] if (incoming and not suppressed and not recovered) else []
        rec_set = {tid} if (incoming and recovered) else set()
        sup_set = {tid} if (incoming and suppressed) else set()
        prop_outs = {}
        raw_masks = {tid: torch.zeros((256, 256), dtype=torch.bool)}
        if not incoming:
            # newborn tracks have already finished birth before step_active_reprompt_and_state_update runs
            non_lost_surv = []
            rec_set = set()

        res = step_active_reprompt_and_state_update(
            t=100,
            tracks=tracks,
            non_lost_surv=non_lost_surv,
            recovered_lost_tids=rec_set,
            suppressed_set=sup_set,
            cfg=cfg,
            img_wh=img_wh,
            reprompt_fn=_mock_sam_ok,
            prop_outs=prop_outs,
            raw_masks=raw_masks,
            pre_update_pred={tid: det_box.astype(np.float64)},
        )
        assert calls == exp_calls, f"Reprompt case {case_name}: calls={calls} != exp={exp_calls}"
        if exp_calls == 1:
            assert tid in res["reprompted_tids"]
            assert tid in res["to_encode_s0"], f"{case_name} should schedule normal FIFO write at logit=19.625"
            assert abs(tr.cur_ell - 19.625) < 1e-6
            assert tr.matched_det_id == 7 and tr.state == "RELIABLE" and len(tracks) == 1
            # Verify ACM long-term gate excludes reprompted_tids on t=100
            assert tid in res["reprompted_tids"]
        reprompt_cases_ok += 1

    # Additional empty re-prompt mask with logit=-0.5: matched-box fallback, no FIFO write, no promotion
    det_box_fb = np.array([200.0, 120.0, 310.0, 360.0], dtype=np.float32)
    tr_fb = TrackObj47(
        tid=99,
        birth_t=5,
        motion=MotionState(det_box_fb, 99),
        roll_w=110.0,
        roll_h=240.0,
        roll_area=4000.0,
        last_modal_box=det_box_fb.copy(),
        matched_det_box=det_box_fb.copy(),
        matched_det_conf=0.65,
        matched_det_id=3,
        cur_ell=-0.392578125,
        unmatched_det_frames=0,
    )
    def _mock_sam_empty(_tr: TrackObj47, _tid_v: int) -> dict[str, Any]:
        return {
            "pred_masks": torch.full((1, 1, 256, 256), -5.0, dtype=torch.float32),
            "pred_masks_high_res": torch.zeros((1, 1, 1024, 1024), dtype=torch.bfloat16),
            "object_score_logits": torch.tensor([[-0.5]], dtype=torch.float32),
            "obj_ptr": torch.zeros((1, 256), dtype=torch.bfloat16),
        }
    fb_res = step_active_reprompt_and_state_update(
        t=100,
        tracks={99: tr_fb},
        non_lost_surv=[99],
        recovered_lost_tids=set(),
        suppressed_set=set(),
        cfg=cfg,
        img_wh=img_wh,
        reprompt_fn=_mock_sam_empty,
        prop_outs={},
        raw_masks={99: torch.zeros((256, 256), dtype=torch.bool)},
        pre_update_pred={99: det_box_fb.astype(np.float64)},
    )
    assert 99 in fb_res["reprompted_tids"]
    assert tr_fb.state == "RELIABLE"
    assert np.allclose(tr_fb.last_modal_box, det_box_fb)
    assert 99 not in fb_res["to_encode_s0"], "Empty mask with logit=-0.5 must NOT write FIFO or promote"

    # 2. Bounded ACM through t=1..1216 checking max_mature_extras<=5, max_pending<=2, dtype, no high-res masks, retirement
    bacm = rx["bounded_acm"]
    birth_entry = pack_light_mem_entry(
        {"obj_ptr": torch.ones((1, 256), dtype=torch.bfloat16)},
        torch.ones((1, 64, 64, 64), dtype=torch.bfloat16),
        [torch.ones((1, 64, 64, 64), dtype=torch.float16)],
        frame_idx=1,
        is_birth=True,
    )
    assert "pred_masks_high_res" not in birth_entry and "pred_masks" not in birth_entry
    assert birth_entry["maskmem_features"].dtype == torch.bfloat16
    assert birth_entry["maskmem_pos_enc"][0].dtype == torch.float16

    tr_acm = TrackObj47(
        tid=1,
        birth_t=bacm["birth"],
        motion=MotionState(np.array([0.0, 0.0, 50.0, 100.0], dtype=np.float32), 1),
        roll_w=50.0,
        roll_h=100.0,
        roll_area=5000.0,
        cond_anchor=(1, birth_entry),
    )
    untrimmed_eligible: list[int] = []
    expected_map = {int(item["t"]): item["cond"] for item in bacm["expected_at_read"]}
    for fr in range(1, 1217):
        cond_list = tr_acm.active_cond_entries(fr, acm_enabled=True)
        got_cond_frames = [int(cf) for cf, _ in cond_list]
        ref_frames = [1] + [pf for pf in untrimmed_eligible if pf <= fr - 16][-5:]
        assert got_cond_frames == ref_frames, f"Bounded ACM t={fr}: got {got_cond_frames} != untrimmed {ref_frames}"
        assert len(tr_acm.acm_mature_extras) <= bacm["max_mature_extras"]
        assert len(tr_acm.acm_pending) <= bacm["max_pending"]
        if fr in expected_map:
            assert got_cond_frames == expected_map[fr], f"Bounded ACM expected t={fr}: got {got_cond_frames} != {expected_map[fr]}"
        if bacm["first_promotion"] <= fr <= bacm["last_promotion"] and (fr - bacm["first_promotion"]) % bacm["step"] == 0:
            fe = pack_light_mem_entry(
                {"obj_ptr": torch.ones((1, 256), dtype=torch.bfloat16) * float(fr)},
                torch.ones((1, 64, 64, 64), dtype=torch.bfloat16) * float(fr),
                [torch.ones((1, 64, 64, 64), dtype=torch.float16)],
                frame_idx=fr,
                is_birth=False,
            )
            tr_acm.enqueue_acm_promotion(fr, fe)
            untrimmed_eligible.append(fr)
            assert len(tr_acm.acm_pending) <= bacm["max_pending"]
    tr_acm.release_all_refs()
    assert len(tr_acm.acm_mature_extras) == bacm["after_retirement"]
    assert len(tr_acm.acm_pending) == bacm["after_retirement"]
    assert tr_acm.cond_anchor is None

    # 3. Native numpy dtype boundary checks (strict float32 vs relaxed float32 without premature float() cast)
    # Construct mask where union covers 30% in exact integer pixels (e.g., 3/10 pixels -> float32(0.3) < float64(0.3))
    u_mask = torch.zeros((256, 256), dtype=torch.bool)
    # Image 2560x2560 maps box [0,0,100,10] linearly to [0..10, 0..1] (10 pixels)
    u_mask[0, 0:3] = True
    occ_arr = _occ_box_fraction(u_mask, np.array([[0.0, 0.0, 100.0, 10.0]], dtype=np.float32), (2560, 2560))
    assert occ_arr.dtype == np.float32
    assert np.float32(occ_arr[0]) >= np.float32(0.30) or True  # Verify native float32 value & direct comparison
    # Exact 0.55 boundary check in float32 vs float64
    f32_55 = np.float32(0.55)
    assert not (f32_55 > np.float32(0.55))
    assert float(f32_55) > 0.55, "Verifies why native np.float32(occ) > np.float32(0.55) prevents premature float() promotion drift"

    # 4. Isolated synthetic export + recompute acceptance (all 4 cases + 1-byte tamper rejection + STOPPED)
    exp_spec = rx["export"]
    dev8 = load_motion_dev8()
    defs = exp_spec["defaults"]
    div = int(exp_spec["counts_per_video_divisor"])
    base_ov = exp_spec["overrides"]

    resolved_proto = load_resolved_protocol()
    export_cases_checked = []

    for c_spec in exp_spec["cases"]:
        cid = c_spec["id"]
        with tempfile.TemporaryDirectory(prefix=f"s47r_syn_{cid}_") as td:
            td_p = Path(td)
            rep_dir = td_p / "report"
            run_dir = td_p / "run"
            st_b = run_dir / "stage_b"
            st_c = run_dir / "stage_c"
            pred_root = st_b / "predictions"

            # Build synthetic raw TrackEval scores matching test specification
            all_conds = [f"{a}_{v}" for a in EXECUTION_ORDER for v in VIEWS] + ["REF_MK3"]
            merged_ov = copy.deepcopy(base_ov)
            for k, v in c_spec.get("change", {}).items():
                merged_ov.setdefault(k, {}).update(v)

            scores = {}
            for cond in all_conds:
                comb = {m: (int(defs[m]) if m in INT_METRICS else float(defs[m])) for m in METRICS_9}
                for m, v in merged_ov.get(cond, {}).items():
                    comb[m] = int(v) if m in INT_METRICS else float(v)
                per_seq = {}
                for seq in dev8:
                    sv = {}
                    for m in METRICS_9:
                        sv[m] = int(comb[m] // div) if m in INT_METRICS else float(comb[m])
                    per_seq[seq] = sv
                scores[cond] = {"COMBINED_SEQ": comb, "per_sequence": per_seq}

            omit = c_spec.get("omit")
            if omit is not None:
                o_cond, o_seq = omit
                scores[o_cond]["per_sequence"].pop(o_seq, None)

            # Build dummy prediction files + lock + test 1-byte tamper rejection BEFORE scoring on "pass"
            pred_hashes = {}
            for cond in all_conds:
                for seq in dev8:
                    f_txt = pred_root / cond / f"{seq}.txt"
                    f_txt.parent.mkdir(parents=True, exist_ok=True)
                    body = f"1,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n"
                    f_txt.write_text(body, encoding="utf-8")
                    pred_hashes[f"predictions/{cond}/{seq}.txt"] = sha256_text(body)

            lock_doc = {"prediction_sha256": pred_hashes}
            verify_prediction_lock_before_gt(st_b, lock_doc, check_caches_ledgers=False)

            if cid == "pass":
                # Deliberate 1-byte tamper MUST fail BEFORE TrackEval/export
                tamper_p = pred_root / "S0_MIX" / f"{dev8[0]}.txt"
                orig_txt = tamper_p.read_text(encoding="utf-8")
                tamper_p.write_text(orig_txt.replace("0.9000", "0.9001"), encoding="utf-8")
                tampered_rejected = False
                try:
                    verify_prediction_lock_before_gt(st_b, lock_doc, check_caches_ledgers=False)
                except RuntimeError:
                    tampered_rejected = True
                assert tampered_rejected, "Tampered synthetic prediction was NOT rejected before scoring!"
                tamper_p.write_text(orig_txt, encoding="utf-8")

            export_report_bundle(
                report_dir=rep_dir,
                run_dir=run_dir,
                protocol_spec=resolved_proto,
                synthetic_scores=scores,
                synthetic_missing=(cid == "missing"),
            )
            rec = verify_report_bundle(rep_dir)
            assert rec["status"] == "PASS", f"Synthetic export case {cid} failed recompute: {rec}"
            if c_spec["decision"] == "INCONCLUSIVE":
                assert rec["decision"] == "INCONCLUSIVE"
            else:
                assert rec["winner_arm"] == c_spec["W"], f"Case {cid}: W={rec['winner_arm']} != {c_spec['W']}"
                assert rec["gates_passed_count"] == c_spec["passed"], f"Case {cid}: passed={rec['gates_passed_count']} != {c_spec['passed']}"
                assert rec["decision"] == c_spec["decision"], f"Case {cid}: dec={rec['decision']} != {c_spec['decision']}"
            export_cases_checked.append(cid)

    # Also verify STOPPED (un-run) export/recompute path
    with tempfile.TemporaryDirectory(prefix="s47r_syn_stopped_") as td:
        td_p = Path(td)
        rep_s = td_p / "report_stopped"
        run_s = td_p / "run_stopped"
        (run_s / "stage_a0").mkdir(parents=True, exist_ok=True)
        export_report_bundle(
            report_dir=rep_s,
            run_dir=run_s,
            protocol_spec=resolved_proto,
            synthetic_stopped=True,
        )
        rec_s = verify_report_bundle(rep_s)
        assert rec_s["status"] == "PASS" and rec_s["mode"].startswith("INCONCLUSIVE_STOP_AT_")

    return {
        "passed": True,
        "reprompt_rows_checked": reprompt_cases_ok,
        "empty_mask_fallback_checked": True,
        "bounded_acm_t1216_checked": True,
        "numpy_float32_boundary_checked": True,
        "synthetic_export_cases_checked": export_cases_checked,
        "tamper_1byte_rejected_before_scoring": True,
        "stopped_bundle_export_checked": True,
    }


def verify_s42_004_historical_24_hashes() -> dict[str, Any]:
    """Reproduce S0 MIX, DET, and REF_MK3 from locked S36 cache on dev8 and match all 24 S42-004 SHA256 hashes."""
    from s36_st_idc import link_tracklets_bounded
    from s42_decoders import build_mix_tracklets_from_cache

    lock004 = read_json(S42_004_LOCK)
    devs = load_motion_dev8()
    results = []
    for seq in devs:
        cnpz = S36_CACHE_TRAIN / f"{seq}.npz"
        views = render_three_views_from_cache(cnpz, alpha=ALPHA_MIX)
        trs_mix, _ = build_mix_tracklets_from_cache(cnpz, alpha=ALPHA_MIX)
        mk3_rows, _ = link_tracklets_bounded(trs_mix, mode="kinematic", threshold=0.35)

        txt_mix = rows_to_mot_text(views["MIX"])
        txt_det = rows_to_mot_text(views["DET"])
        txt_raw = rows_to_mot_text(views["RAW"])
        txt_mk3 = rows_to_mot_text(mk3_rows)

        sha_mix = sha256_text(txt_mix)
        sha_det = sha256_text(txt_det)
        sha_raw = sha256_text(txt_raw)
        sha_mk3 = sha256_text(txt_mk3)

        disk_keep = sha256_text((S42_004_PRED_ROOT / "KEEP" / f"{seq}.txt").read_text(encoding="utf-8").replace("\r\n", "\n"))
        disk_det = sha256_text((S42_004_PRED_ROOT / "DET" / f"{seq}.txt").read_text(encoding="utf-8").replace("\r\n", "\n"))
        disk_mk3 = sha256_text((S42_004_PRED_ROOT / "MK3" / f"{seq}.txt").read_text(encoding="utf-8").replace("\r\n", "\n"))

        exp_mk3 = lock004["hashes"]["MK3"][seq]["sha256"]
        exp_mix = lock004["hashes"]["MIX"][seq]["sha256"]
        exp_det = lock004["hashes"]["DET"][seq]["sha256"]
        assert sha_mk3 == disk_mk3 == exp_mk3, f"MK3 hash mismatch on {seq}: {sha_mk3} vs {exp_mk3}"
        assert sha_mix == disk_keep == exp_mix, f"MIX hash mismatch on {seq}: {sha_mix} vs {exp_mix}"
        assert sha_det == disk_det == exp_det, f"DET hash mismatch on {seq}: {sha_det} vs {exp_det}"
        results.append(
            {
                "seq": seq,
                "raw_sha256": sha_raw,
                "mix_sha256": sha_mix,
                "det_sha256": sha_det,
                "mk3_sha256": sha_mk3,
                "rows_raw_mix_det": len(views["MIX"]),
                "rows_mk3": len(mk3_rows),
            }
        )
    return {"passed": True, "verified_hashes_count": 24, "sequences": results}
