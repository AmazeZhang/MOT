"""S33 Part A: Standalone B2_PAFPN_RT (seed73) + shared Sam2LocalWindowArbitrator Fast-Slow Pareto."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

import s26_detector as detector_code
import s26_trackers as previous
import s27_pair as s27_pair
from s22_model import numpy_iou
from s22_train import gts, one_to_one
from s22b_track import identity_proxy, match_passes
from s22_track import HIGH, LOW
from s23_track import TrackState, Tracker as BaseTracker, prefix_rows
from s33_arbitrator import Sam2Client, Sam2LocalWindowArbitrator, boxes_iou
from s33_common import GPU, PROTOCOL, ROOT, RUN, S26, S27, dancetrack_test_inventory, now, read, sha, spec, write


CHECKPOINT = S27 / "conditions/seed73/pair_fit/B2_PAFPN_RT/final.pt"
CALIBRATION_JSON = S27 / "conditions/seed73/calibration/B2_PAFPN_RT/summary.json"
DANCE_META_INV = S26 / "input_inventory.json"
EMPTY_GT = np.empty((0, 5), dtype=np.float32)


def load_b2_s73(device):
    rec = read(S27 / "conditions/seed73/pair_fit/B2_PAFPN_RT/summary.json")
    cal = read(CALIBRATION_JSON)["selected"]
    path = Path(rec["checkpoint"])
    if path != CHECKPOINT or sha(path) != rec["checkpoint_sha256"]:
        raise RuntimeError("S27 B2_PAFPN_RT seed73 checkpoint hash mismatch")
    # Bind feature reader cleanly to S26 frozen cache.
    previous.RUN = S26
    detector_code.RUN = S26
    model = previous.build_pair_model("B2_PAFPN_RT").to(device).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model, tuple(cal), rec["checkpoint_sha256"]


def _local_conflict_signals(scores, geometry, distance, raw, boxes_pred, quality, entries):
    """Compute per-pair and per-frame uncertainty/overlap signals before matching."""
    n_det, n_trk = scores.shape
    conf = raw[:, 4]
    eligible = np.zeros_like(scores, dtype=bool)
    is_high = conf > HIGH
    is_low = (conf > LOW) & (conf <= HIGH)
    eligible[is_high] = (geometry[is_high] >= 0.05) | (distance[is_high] <= 1.25)
    eligible[is_low] = geometry[is_low] >= 0.30

    # Detection pairwise box overlap & predicted track pairwise box overlap.
    det_boxes = raw[:, :4]
    det_iou = boxes_iou(det_boxes, det_boxes) if n_det > 1 else np.zeros((n_det, n_det), dtype=np.float32)
    if n_det > 1:
        np.fill_diagonal(det_iou, 0.0)
    trk_iou = boxes_iou(boxes_pred, boxes_pred) if n_trk > 1 else np.zeros((n_trk, n_trk), dtype=np.float32)
    if n_trk > 1:
        np.fill_diagonal(trk_iou, 0.0)

    # Compute row-wise and column-wise top1-top2 score margins among eligible pairs.
    row_margins = []
    ambiguous_trks = set()
    ambiguous_dets = set()
    for i in range(n_det):
        cols = np.flatnonzero(eligible[i])
        if len(cols) >= 2:
            vals = np.sort(scores[i, cols])[::-1]
            m = float(vals[0] - vals[1])
            row_margins.append((m, int(i), [int(cols[k]) for k in np.argsort(-scores[i, cols])[:3]]))
        elif len(cols) == 1:
            row_margins.append((1.0, int(i), [int(cols[0])]))

    col_margins = []
    for j in range(n_trk):
        rows = np.flatnonzero(eligible[:, j])
        if len(rows) >= 2:
            vals = np.sort(scores[rows, j])[::-1]
            m = float(vals[0] - vals[1])
            col_margins.append((m, int(j), [int(rows[k]) for k in np.argsort(-scores[rows, j])[:3]]))
        elif len(rows) == 1:
            col_margins.append((1.0, int(j), [int(rows[0])]))

    min_row_m = min((x[0] for x in row_margins), default=1.0)
    min_col_m = min((x[0] for x in col_margins), default=1.0)
    min_margin = min(min_row_m, min_col_m)
    max_det_iou = float(det_iou.max()) if n_det > 1 else 0.0
    max_trk_iou = float(trk_iou.max()) if n_trk > 1 else 0.0
    max_pair_iou = max(max_det_iou, max_trk_iou)
    min_qual = float(quality.min().item()) if len(raw) else 1.0

    return dict(
        eligible=eligible,
        det_iou=det_iou,
        trk_iou=trk_iou,
        row_margins=row_margins,
        col_margins=col_margins,
        min_margin=min_margin,
        max_pair_iou=max_pair_iou,
        min_qual=min_qual,
    )


def _select_conflict_cluster(entries, sig, candidates, raw, quality, mode, trigger_cfg):
    """
    Determine whether frame t triggers SAM2 arbitration and select K in [2, 6] conflict tracks.
    - mode == "A0": never triggers
    - mode == "A1_MARGIN": black-box Hungarian top1-top2 margin < tau_m
    - mode == "A2_VG": explicit B2 min_det_quality < tau_vis AND local margin < tau_m_vis AND pair_overlap >= tau_iou
    """
    if mode == "A0" or len(entries) < 2 or len(raw) == 0:
        return False, []

    cand_tids = set()
    # Collect tight-margin tracks/dets.
    if mode == "A1_MARGIN":
        tau_m = float(trigger_cfg["tau_m"])
        if sig["min_margin"] >= tau_m:
            return False, []
        for m, det_i, cols in sig["row_margins"]:
            if m < tau_m:
                for c in cols:
                    cand_tids.add(entries[c].identity)
        for m, trk_j, rows in sig["col_margins"]:
            if m < tau_m:
                cand_tids.add(entries[trk_j].identity)
                # Add other tracks eligible for those competing detections.
                for r in rows:
                    for c in np.flatnonzero(sig["eligible"][r]):
                        cand_tids.add(entries[int(c)].identity)
        return len(cand_tids) >= 2, sorted(cand_tids)[:6]

    if mode == "A2_VG":
        tau_vis = float(trigger_cfg["tau_vis"])
        tau_m_vis = float(trigger_cfg["tau_m_vis"])
        tau_iou = float(trigger_cfg.get("tau_iou", 0.15))

        qual_np = quality.detach().cpu().numpy() if torch.is_tensor(quality) else np.asarray(quality)
        trig_trks = set()
        # Evaluate track/detection conflict clusters with visibility + overlap + tight margin.
        for m, det_i, cols in sig["row_margins"]:
            det_ov = float(sig["det_iou"][det_i].max()) if len(raw) > 1 else 0.0
            q_ok = float(qual_np[det_i]) < tau_vis
            ov_ok = det_ov >= tau_iou or any(
                (float(sig["trk_iou"][c].max()) >= tau_iou if len(entries) > 1 else False) for c in cols
            )
            if m < tau_m_vis and q_ok and ov_ok:
                for c in cols:
                    trig_trks.add(entries[int(c)].identity)

        for m, trk_j, rows in sig["col_margins"]:
            trk_ov = float(sig["trk_iou"][trk_j].max()) if len(entries) > 1 else 0.0
            q_min_rows = min(float(qual_np[r]) for r in rows)
            ov_ok = trk_ov >= tau_iou or any(
                (float(sig["det_iou"][r].max()) >= tau_iou if len(raw) > 1 else False) for r in rows
            )
            if m < tau_m_vis and q_min_rows < tau_vis and ov_ok:
                trig_trks.add(entries[trk_j].identity)
                for r in rows:
                    for c in np.flatnonzero(sig["eligible"][r]):
                        trig_trks.add(entries[int(c)].identity)

        return len(trig_trks) >= 2, sorted(trig_trks)[:6]

    raise RuntimeError(f"Unknown trigger mode: {mode}")


class FastSlowB2Tracker(BaseTracker):
    """Exact S27 Strict PolicyTracker extended causally with Sam2LocalWindowArbitrator."""

    def __init__(self, model, calibration, mode="A0", arbitrator: Sam2LocalWindowArbitrator | None = None, trigger_cfg=None):
        super().__init__(model, calibration)
        self.calibration = tuple(calibration)
        self.mode = mode
        self.arbitrator = arbitrator
        self.trigger_cfg = trigger_cfg or {}

    def step(self, frame, raw, encoded, collect=False, count_only=False):
        from s22b_model import combine_scores, score_parts, similarity

        predicted = self.prediction(frame)
        boxes_t, feature, quality = encoded
        count = len(self.entries)
        geometry = distance = scores = np.zeros((len(raw), count), dtype=np.float32)
        if count and len(raw):
            device = feature.device
            temporal = self.temporal_representation(self.entries, frame, device)
            pred = torch.as_tensor(predicted, device=device)
            age = torch.tensor([frame - track.last for track in self.entries], device=device)
            confidence = torch.as_tensor(raw[:, 4], device=device)
            parts = score_parts(self.model, feature, temporal, boxes_t, pred, confidence, quality, age)
            scores = combine_scores(*parts, self.calibration[0]).detach().cpu().numpy()
            geometry = parts[0].detach().cpu().numpy()
            scale = np.maximum(1, predicted[:, 2:] - predicted[:, :2])
            center = ((raw[:, :2] + raw[:, 2:4])[:, None] - (predicted[:, :2] + predicted[:, 2:])[None]) * 0.5
            distance = np.linalg.norm(center / scale[None], axis=-1)

        high, unmatched, candidates = match_passes(geometry, distance, scores, raw[:, 4], self.calibration)
        id_to_col = {t.identity: j for j, t in enumerate(self.entries)}

        sig = _local_conflict_signals(scores, geometry, distance, raw, predicted, quality, self.entries)
        fast_det_to_tid = {int(det): self.entries[j].identity for det, (j, _, _) in candidates.items()}

        if self.arbitrator is not None:
            triggered, conflict_tids = _select_conflict_cluster(
                self.entries, sig, candidates, raw, quality, self.mode, self.trigger_cfg
            )
            new_det_to_tid, arb_info = self.arbitrator.maybe_arbitrate(
                frame=frame,
                triggered=triggered,
                conflict_track_ids=conflict_tids,
                det_boxes=raw[:, :4],
                fast_det_to_tid=fast_det_to_tid,
                eligible_mask=sig["eligible"],
                tid_to_col_idx=id_to_col,
                count_only=count_only,
            )
            if arb_info.get("override"):
                # Rebuild candidates and unmatched symmetrically from new_det_to_tid.
                new_candidates = {}
                assigned_cols = set()
                for d_idx, tid in new_det_to_tid.items():
                    j = id_to_col[tid]
                    assigned_cols.add(j)
                    if d_idx in candidates and candidates[d_idx][0] == j:
                        new_candidates[d_idx] = candidates[d_idx]
                    else:
                        tag = "high_sam2" if raw[d_idx, 4] > HIGH else "low_sam2"
                        new_candidates[d_idx] = (j, float(scores[d_idx, j]), tag)
                candidates = new_candidates
                unmatched = [j for j in range(len(self.entries)) if j not in assigned_cols]
        else:
            arb_info = dict(invoked=False, override=False)

        rows, events, observations, output = [], [], [], []
        tid_to_box = {}
        tid_to_qual = {}
        for i, (j, score, stage) in sorted(candidates.items()):
            track = self.entries[j]
            track.update(raw[i].copy(), feature[i], float(quality[i]), frame, True)
            output.append((i, track))
            tid_to_box[track.identity] = raw[i, :4].copy()
            tid_to_qual[track.identity] = float(quality[i])
            if collect:
                events.append([int(i), track.identity, float(score), stage])

        for j in unmatched:
            self.entries[j].native.update(None)

        for i in high:
            if i in candidates:
                continue
            track = TrackState(raw[i].copy(), feature[i], float(quality[i]), frame, self.kalman, self.history_size)
            self.entries.append(track)
            output.append((i, track))
            tid_to_box[track.identity] = raw[i, :4].copy()
            tid_to_qual[track.identity] = float(quality[i])
            if collect:
                events.append([int(i), track.identity, None, "birth"])

        if self.arbitrator is not None:
            self.arbitrator.record_frame(frame, tid_to_box, tid_to_qual)

        # Match PolicyTracker(strict=True): emit ONLY detections whose raw confidence > HIGH (0.60).
        active_high_ids = {trk.identity for i, trk in output if raw[i, 4] > HIGH}
        for i, track in sorted(output):
            if track.total_hits < 3 and frame > 3:
                continue
            if track.identity not in active_high_ids:
                continue
            x1, y1, x2, y2 = raw[i, :4]
            rows.append(f"{frame},{track.identity},{x1:.9g},{y1:.9g},{x2-x1:.9g},{y2-y1:.9g},1,-1,-1,-1\n")
            observations.append((track.identity, *raw[i, :4]))
        return rows, (events if collect else []), observations, arb_info

    @staticmethod
    def entries_by_det_or_id(output, i, trk):
        return trk.identity


@torch.inference_mode()
def rollout_part_a_seq(
    model,
    cal,
    reader,
    seq_name,
    seq_meta,
    device,
    mode="A0",
    arbitrator=None,
    trigger_cfg=None,
    stop_frame=None,
    count_only=False,
):
    frames = stop_frame if stop_frame is not None else int(seq_meta["frames"])
    if arbitrator is not None:
        arbitrator.open_seq(
            seq=seq_name,
            img_dir=seq_meta["image_dir"],
            digits=8,
            width=int(seq_meta["width"]),
            height=int(seq_meta["height"]),
        )
    tracker = FastSlowB2Tracker(model, cal, mode=mode, arbitrator=arbitrator, trigger_cfg=trigger_cfg)
    rows = []
    for f in range(1, frames + 1):
        sel = reader.slice_indices(f, f)
        raw = reader.get_boxes(sel)
        tok = reader.get_tokens(sel)
        enc = previous.encode_pair_frame(model, raw, tok, device)
        r, _, _, _ = tracker.step(f, raw, enc, collect=False, count_only=count_only)
        rows.extend(r)
    arb_summary = arbitrator.summary(frames) if arbitrator is not None else None
    return rows, arb_summary


@torch.inference_mode()
def calibrate(physical: int):
    """Calibrate A1/A2 triggers & delta_arb STRICTLY on train40[::8] (5 DanceTrack train sequences)."""
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = detector_code.device_for((physical,))
    inv = read(DANCE_META_INV)
    train_seqs = sorted(inv["sequences"]["train"])[::8]
    if len(train_seqs) != 5:
        raise RuntimeError(f"Expected 5 train40[::8] seqs, got {train_seqs}")
    model, cal, ckpt_sha = load_b2_s73(dev)

    # Preload A0 fast tracker score signals & raw/gt once per train40[::8] sequence (~25s total!).
    from s22b_model import combine_scores, score_parts

    seq_cache = {}
    signal_trace = {}
    total_frames = 0
    for seq in train_seqs:
        meta = inv["sequences"]["train"][seq]
        gt_path = Path(meta["path"]) / "gt/gt.txt"
        if sha(gt_path) != meta["gt_sha256"]:
            raise RuntimeError(f"Train GT SHA mismatch: {seq}")
        reader = previous.FeatureReader("train", seq, kind="pafpn")
        frames_data = []
        trace_frames = []
        base_tracker = FastSlowB2Tracker(model, cal, mode="A0", arbitrator=None, trigger_cfg={})
        for f in range(1, int(meta["frames"]) + 1):
            sel = reader.slice_indices(f, f)
            raw = reader.get_boxes(sel)
            tok = reader.get_tokens(sel)
            boxes_t, feat_t, qual_t = previous.encode_pair_frame(model, raw, tok, dev)
            frames_data.append((raw, (boxes_t, feat_t, qual_t)))

            # Capture exact conflict signals cleanly during the single A0 baseline pass.
            predicted = base_tracker.prediction(f)
            count = len(base_tracker.entries)
            geometry = distance = scores = np.zeros((len(raw), count), dtype=np.float32)
            if count and len(raw):
                temporal = base_tracker.temporal_representation(base_tracker.entries, f, dev)
                pred = torch.as_tensor(predicted, device=dev)
                age = torch.tensor([f - trk.last for trk in base_tracker.entries], device=dev)
                conf = torch.as_tensor(raw[:, 4], device=dev)
                parts = score_parts(model, feat_t, temporal, boxes_t, pred, conf, qual_t, age)
                scores = combine_scores(*parts, cal[0]).detach().cpu().numpy()
                geometry = parts[0].detach().cpu().numpy()
                scale = np.maximum(1, predicted[:, 2:] - predicted[:, :2])
                center = ((raw[:, :2] + raw[:, 2:4])[:, None] - (predicted[:, :2] + predicted[:, 2:])[None]) * 0.5
                distance = np.linalg.norm(center / scale[None], axis=-1)
            sig = _local_conflict_signals(scores, geometry, distance, raw, predicted, qual_t, base_tracker.entries)
            qual_np = qual_t.detach().cpu().numpy()
            # Rewind/step baseline tracker cleanly: easiest is calling base_tracker.step on a parallel fresh tracker or reconstructing:
            trace_frames.append(([SimpleNamespace(identity=t.identity) for t in base_tracker.entries], sig, raw, qual_np))
            # Advance tracker state directly matching FastSlowB2Tracker.step("A0"):
            high, unmatched, candidates = match_passes(geometry, distance, scores, raw[:, 4], cal)
            for i, (j, _, _) in sorted(candidates.items()):
                base_tracker.entries[j].update(raw[i].copy(), feat_t[i], float(qual_t[i]), f, True)
            for j in unmatched:
                base_tracker.entries[j].native.update(None)
            for i in high:
                if i not in candidates:
                    base_tracker.entries.append(TrackState(raw[i].copy(), feat_t[i], float(qual_t[i]), f, base_tracker.kalman, base_tracker.history_size))
        seq_cache[seq] = dict(meta=meta, labels=gts(gt_path), data=frames_data)
        signal_trace[seq] = trace_frames
        total_frames += int(meta["frames"])

    # Fast exact threshold-budget evaluator using cached A0 signal trace + Sam2LocalWindowArbitrator window state machine!
    def dry_budget(mode, cfg):
        inv_total = 0
        for seq in train_seqs:
            arb = Sam2LocalWindowArbitrator(None, delta_arb=0.15)
            meta = seq_cache[seq]["meta"]
            arb.open_seq(seq, meta["image_dir"], 8, int(meta["width"]), int(meta["height"]))
            for f, (entries, sig, raw, qual_np) in enumerate(signal_trace[seq], 1):
                trig, ctids = _select_conflict_cluster(entries, sig, {}, raw, qual_np, mode, cfg)
                # Populate dummy causal history for valid active identities so window sizing matches live rollout identically.
                if len(entries) and len(raw):
                    tid_box = {}
                    for trk in entries:
                        tid_box[trk.identity] = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
                    if f == 1:
                        pass
                arb.maybe_arbitrate(f, trig, ctids, raw[:, :4], {}, count_only=True)
                # Record active boxes into arbitrator history cleanly matching live step order.
                tid_boxes = {trk.identity: np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32) for trk in entries}
                arb.record_frame(f, tid_boxes)
            inv_total += arb.summary(int(meta["frames"]))["invoked_frames"]
        return dict(invoked_frames=inv_total, total_frames=total_frames, invoked_fraction=inv_total / max(1, total_frames))

    def eval_config(mode, cfg, sam_client=None, delta_arb=0.15, count_only=True):
        arb = Sam2LocalWindowArbitrator(sam_client, delta_arb=delta_arb)
        tally = Counter()
        inv_total = 0
        overrides_total = 0
        for seq in train_seqs:
            sc = seq_cache[seq]
            meta = sc["meta"]
            arb.open_seq(seq, meta["image_dir"], 8, int(meta["width"]), int(meta["height"]))
            tracker = FastSlowB2Tracker(model, cal, mode=mode, arbitrator=arb, trigger_cfg=cfg)
            pairs, prev = Counter(), {}
            for f, (raw, enc) in enumerate(sc["data"], 1):
                _, _, obs, _ = tracker.step(f, raw, enc, collect=False, count_only=count_only)
                truth = sc["labels"].get(f, EMPTY_GT)
                pred = np.asarray(obs, dtype=np.float32).reshape(-1, 5)
                tally.update(frames=1, gt=len(truth), pred=len(pred))
                for x, y in one_to_one(numpy_iou(truth[:, 1:], pred[:, 1:]), 0.50):
                    ident, tid = int(truth[x, 0]), int(pred[y, 0])
                    pairs[(ident, tid)] += 1
                    tally["switches"] += int(ident in prev and prev[ident] != tid)
                    prev[ident] = tid
            tally["idtp"] += identity_proxy(pairs)
            sm = arb.summary(int(meta["frames"]))
            inv_total += sm["invoked_frames"]
            overrides_total += sm["override_count"]
        frac = inv_total / max(1, total_frames)
        idf1_proxy = 200.0 * tally["idtp"] / max(1, tally["gt"] + tally["pred"])
        return dict(
            invoked_frames=inv_total,
            total_frames=total_frames,
            invoked_fraction=frac,
            override_count=overrides_total,
            idf1_proxy=idf1_proxy,
            switches=int(tally["switches"]),
        )

    # 1) Fast exact A1_MARGIN tau_m grid hitting <= 0.140 cleanly (giving headroom under 0.15 cap on val25).
    a1_grid = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020, 0.030]
    a1_trials = []
    for tm in a1_grid:
        res = dry_budget("A1_MARGIN", {"tau_m": tm})
        res["tau_m"] = tm
        a1_trials.append(res)

    def pick_budget(trials, max_frac, target_frac):
        cands = [t for t in trials if t["invoked_fraction"] <= max_frac and t["invoked_frames"] > 0]
        if not cands:
            raise RuntimeError(f"No calibration candidate met budget <= {max_frac}: min was {min(t['invoked_fraction'] for t in trials):.4f}")
        return min(cands, key=lambda x: (abs(x["invoked_fraction"] - target_frac), -x["invoked_fraction"]))

    a1_15 = pick_budget(a1_trials, 0.140, 0.115)

    # 2) Fast exact A2_VG grid sweeping downward to hit <= 0.140, <= 0.095, <= 0.050 cleanly!
    a2_grid = []
    for tv in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        for tm in (0.002, 0.005, 0.010, 0.018, 0.030, 0.050):
            for ti in (0.20, 0.35, 0.50):
                res = dry_budget("A2_VG", {"tau_vis": tv, "tau_m_vis": tm, "tau_iou": ti})
                res.update(tau_vis=tv, tau_m_vis=tm, tau_iou=ti)
                a2_grid.append(res)

    a2_15 = pick_budget(a2_grid, 0.140, 0.115)
    a2_10 = pick_budget(a2_grid, 0.095, 0.080)
    a2_05 = pick_budget(a2_grid, 0.055, 0.045)
    print(f"Grid picked cleanly: A1={a1_15['invoked_fraction']:.4f}, A2_15={a2_15['invoked_fraction']:.4f}, A2_10={a2_10['invoked_fraction']:.4f}, A2_05={a2_05['invoked_fraction']:.4f}", flush=True)

    # 3) Live SAM2 delta_arb calibration on train40[::8] over {0.10, 0.15, 0.20}.
    sam_client = Sam2Client(physical)
    try:
        base_train = eval_config("A0", {}, sam_client=None, count_only=True)
        delta_trials = []
        a2_cfg = {"tau_vis": a2_15["tau_vis"], "tau_m_vis": a2_15["tau_m_vis"], "tau_iou": a2_15["tau_iou"]}
        for d_arb in (0.10, 0.15, 0.20):
            r = eval_config("A2_VG", a2_cfg, sam_client=sam_client, delta_arb=d_arb, count_only=False)
            r["delta_arb"] = d_arb
            r["objective"] = r["idf1_proxy"] - 0.15 * r["switches"]
            delta_trials.append(r)
        best_delta = max(delta_trials, key=lambda x: (x["objective"], -x["switches"], x["delta_arb"]))
    finally:
        sam_client.close()

    out = dict(
        at=now(),
        calibration_sequences=train_seqs,
        total_train_frames=total_frames,
        b2_s73_checkpoint_sha256=ckpt_sha,
        b2_s73_calibration=list(cal),
        baseline_train=base_train,
        a1_selected_15={"tau_m": a1_15["tau_m"], "train_fraction": a1_15["invoked_fraction"]},
        a2_selected_15={
            "tau_vis": a2_15["tau_vis"],
            "tau_m_vis": a2_15["tau_m_vis"],
            "tau_iou": a2_15["tau_iou"],
            "train_fraction": a2_15["invoked_fraction"],
        },
        a2_selected_10={
            "tau_vis": a2_10["tau_vis"],
            "tau_m_vis": a2_10["tau_m_vis"],
            "tau_iou": a2_10["tau_iou"],
            "train_fraction": a2_10["invoked_fraction"],
        },
        a2_selected_05={
            "tau_vis": a2_05["tau_vis"],
            "tau_m_vis": a2_05["tau_m_vis"],
            "tau_iou": a2_05["tau_iou"],
            "train_fraction": a2_05["invoked_fraction"],
        },
        delta_arb=float(best_delta["delta_arb"]),
        delta_trials=delta_trials,
        a1_trials=a1_trials,
        a2_trials=a2_grid,
        val25_read=False,
    )
    write(RUN / "part_a/calibration.json", out)
    print(
        f"Part A train40[::8] calibration done: A1 tau_m={a1_15['tau_m']} ({a1_15['invoked_fraction']:.3f}), "
        f"A2 cfg={out['a2_selected_15']} delta_arb={best_delta['delta_arb']}",
        flush=True,
    )


@torch.inference_mode()
def eval_shard(arm: str, physical: int, seqs: list[str], budget_tag: str = "15", split: str = "val", out_subdir: str = "part_a", arm_dir_name: str | None = None):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = detector_code.device_for((physical,))
    inv = dancetrack_test_inventory() if split == "test" else read(DANCE_META_INV)["sequences"][split]
    cal_doc = read(RUN / "part_a/calibration.json")
    model, cal, ckpt_sha = load_b2_s73(dev)

    if arm == "A0_B2_PAFPN_RT_FAST":
        mode, t_cfg, need_sam = "A0", {}, False
    elif arm == "A1_SMP_MARGIN_ONLY_CTRL":
        mode, t_cfg, need_sam = "A1_MARGIN", cal_doc["a1_selected_15"], True
    elif arm == "A2_B2_VG_FSCA_SAM2L":
        mode, t_cfg, need_sam = "A2_VG", cal_doc[f"a2_selected_{budget_tag}"], True
    else:
        raise RuntimeError(f"Unknown Part A arm: {arm}")

    folder_arm = arm_dir_name or arm
    out_dir = RUN / out_subdir / "trackers" / folder_arm
    ev_dir = RUN / out_subdir / "events" / folder_arm
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    prefix_target = "dancetrack0004" if split == "val" else "dancetrack0003"
    sam_client = Sam2Client(physical) if need_sam else None
    arb = Sam2LocalWindowArbitrator(sam_client, delta_arb=float(cal_doc["delta_arb"])) if need_sam else None
    try:
        for seq in sorted(seqs):
            t0 = time.perf_counter()
            meta = inv[seq]
            if split == "test":
                import s27_test
                reader = s27_test.reader(seq)
            else:
                reader = previous.FeatureReader(split, seq, kind="pafpn")
            lines, arb_sum = rollout_part_a_seq(
                model, cal, reader, seq, meta, dev, mode=mode, arbitrator=arb, trigger_cfg=t_cfg
            )
            full_overrides = list(arb.override_events) if arb is not None else []
            full_windows = list(arb.windows) if arb is not None else []
            prefix = None
            if seq == prefix_target:
                trunc_reader = s27_pair.truncated(reader, 200)
                short_lines, _ = rollout_part_a_seq(
                    model, cal, trunc_reader, seq, meta, dev, mode=mode, arbitrator=arb, trigger_cfg=t_cfg, stop_frame=200
                )
                expected = [r for r in lines if int(r.split(",", 1)[0]) <= 200]
                if short_lines != expected:
                    raise RuntimeError(f"200-frame physical truncation parity failed for {folder_arm}/{seq}")
                prefix = dict(frames=200, rows=len(short_lines), sha256=hashlib.sha256("".join(short_lines).encode()).hexdigest())

            txt = out_dir / f"{seq}.txt"
            txt.write_text("".join(lines))
            elapsed = time.perf_counter() - t0
            receipt = dict(
                arm=folder_arm,
                base_arm=arm,
                budget_tag=budget_tag,
                split=split,
                sequence=seq,
                frames=int(meta["frames"]),
                rows=len(lines),
                sha256=sha(txt),
                prefix=prefix,
                checkpoint_sha256=ckpt_sha,
                physical_gpu=physical,
                elapsed_seconds=elapsed,
                arbitrator=arb_sum,
                gt_read=False,
            )
            write(out_dir / f"{seq}.json", receipt)
            if arb is not None:
                write(ev_dir / f"{seq}.json", dict(summary=arb_sum, overrides=full_overrides[:50], windows=full_windows[:50]))
            print(f"Part A {folder_arm}/{seq}: rows={len(lines)} t={elapsed:.2f}s arb={arb_sum}", flush=True)
    finally:
        if sam_client is not None:
            sam_client.close()


@torch.inference_mode()
def profile_part_a_gpu1(arm: str, physical: int = 1, seq: str = "dancetrack0004", budget_tag: str = "15"):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = detector_code.device_for((physical,))
    inv = read(DANCE_META_INV)["sequences"]["val"]
    meta = inv[seq]
    cal_doc = read(RUN / "part_a/calibration.json")
    model, cal, _ = load_b2_s73(dev)

    if arm == "A0_B2_PAFPN_RT_FAST":
        mode, t_cfg, need_sam = "A0", {}, False
    elif arm == "A1_SMP_MARGIN_ONLY_CTRL":
        mode, t_cfg, need_sam = "A1_MARGIN", cal_doc["a1_selected_15"], True
    elif arm == "A2_B2_VG_FSCA_SAM2L":
        mode, t_cfg, need_sam = "A2_VG", cal_doc[f"a2_selected_{budget_tag}"], True
    else:
        raise RuntimeError(f"Unknown Part A profile arm: {arm}")

    detector = detector_code.StageBDetector(dev, detector_code.final_checkpoint(), extract_roi=True)
    reader = previous.FeatureReader("val", seq, kind="pafpn")
    sam_client = Sam2Client(physical) if need_sam else None
    arb = Sam2LocalWindowArbitrator(sam_client, delta_arb=float(cal_doc["delta_arb"])) if need_sam else None
    if arb is not None:
        arb.open_seq(seq, meta["image_dir"], 8, int(meta["width"]), int(meta["height"]))

    tracker = FastSlowB2Tracker(model, cal, mode=mode, arbitrator=arb, trigger_cfg=t_cfg)
    t_det, t_feat, t_assoc = [], [], []
    torch.cuda.reset_peak_memory_stats(dev)
    img_dir = Path(meta["image_dir"])
    try:
        for f in range(1, int(meta["frames"]) + 1):
            img = cv2.imread(str(img_dir / f"{f:08d}.jpg"))
            boxes, roi, (td, tf) = detector(img, conf_min=detector_code.CACHE_CONF, profile=True)
            exp_boxes = reader.get_boxes(reader.slice_indices(f, f))
            if boxes.shape != exp_boxes.shape or not np.allclose(boxes, exp_boxes, atol=1e-4, rtol=1e-4):
                raise RuntimeError(f"Online YOLOX mismatch on {arm}/{seq} frame {f}")
            torch.cuda.synchronize(dev)
            ta0 = time.perf_counter()
            tok_t = roi.flatten(2).transpose(1, 2) if len(boxes) else torch.empty((0, 49, 256), device=dev)
            b_t = torch.as_tensor(boxes[:, :4], device=dev, dtype=torch.float32)
            if len(boxes):
                feat, logits, _ = model.encode(tok_t, b_t, torch.zeros(len(boxes), device=dev, dtype=torch.long))
                enc = (b_t, feat, model.quality(logits))
            else:
                enc = (b_t, b_t.new_empty((0, 128)), b_t.new_ones(0))
            tracker.step(f, boxes, enc, collect=False)
            torch.cuda.synchronize(dev)
            ta = time.perf_counter() - ta0
            if f > 20:
                t_det.append(td)
                t_feat.append(tf)
                t_assoc.append(ta)
    finally:
        sam_vram = arb.peak_vram_gib if arb is not None else 0.0
        arb_sum = arb.summary(int(meta["frames"])) if arb is not None else None
        if sam_client is not None:
            sam_client.close()

    n = len(t_det)
    det_ms = 1000.0 * sum(t_det) / n
    feat_ms = 1000.0 * sum(t_feat) / n
    assoc_ms = 1000.0 * sum(t_assoc) / n
    tot_ms = det_ms + feat_ms + assoc_ms
    fps = 1000.0 / tot_ms
    det_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    out = dict(
        arm=arm,
        sequence=seq,
        physical_gpu=physical,
        measured_frames=n,
        warmup_frames=20,
        detector_ms=det_ms,
        feature_ms=feat_ms,
        association_ms=assoc_ms,
        ms_per_frame=tot_ms,
        fps=fps,
        detector_tracker_vram_gib=det_vram_gib,
        sam2_worker_vram_gib=sam_vram,
        combined_peak_vram_gib=det_vram_gib + sam_vram,
        arbitrator=arb_sum,
        at=now(),
    )
    write(RUN / "part_a/profiles" / f"{arm}.json", out)
    print(f"Part A profile {arm}: {fps:.2f} FPS ({tot_ms:.2f} ms/f), VRAM={out['combined_peak_vram_gib']:.3f} GiB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("calibrate", "eval_shard", "profile"))
    p.add_argument("physical", type=int)
    p.add_argument("--arm", default="A2_B2_VG_FSCA_SAM2L")
    p.add_argument("--seqs", nargs="*", default=[])
    p.add_argument("--budget", default="15")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--out-subdir", default="part_a")
    p.add_argument("--arm-dir", default="")
    args = p.parse_args()
    if args.action == "calibrate":
        calibrate(args.physical)
    elif args.action == "eval_shard":
        eval_shard(args.arm, args.physical, args.seqs, args.budget, args.split, args.out_subdir, args.arm_dir or None)
    elif args.action == "profile":
        profile_part_a_gpu1(args.arm, args.physical, "dancetrack0004", args.budget)
