"""Shared localized short-window SAM 2.1 Large conflict arbitrator (Part A & Part B1)."""

from collections import deque
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import linear_sum_assignment

from s33_common import FDTA_REPO, ROOT, RUN, SAM, UUID


class Sam2Client:
    """Managed persistent SAM 2.1 Large worker bound cleanly to one allowed GPU UUID."""

    def __init__(self, physical_gpu: int):
        if physical_gpu in (0, 5) or physical_gpu not in UUID:
            raise RuntimeError(f"Forbidden physical GPU for Sam2Client: {physical_gpu}")
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = UUID[int(physical_gpu)]
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = f"{ROOT / 'scripts'}:{FDTA_REPO}"
        self.proc = subprocess.Popen(
            [str(SAM), str(ROOT / "scripts/s33_sam2_worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
            cwd=ROOT,
        )
        ping = self._rpc({"cmd": "ping"})
        if not ping.get("ok"):
            raise RuntimeError(f"SAM2 worker ping failed: {ping}")

    def _rpc(self, payload: dict) -> dict:
        if self.proc.poll() is not None:
            raise RuntimeError(f"SAM2 worker exited unexpectedly with code {self.proc.returncode}")
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("SAM2 worker closed stdout unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"SAM2 worker error: {resp}")
        return resp

    def open_seq(self, seq: str, img_dir: str, digits: int, width: int, height: int):
        return self._rpc(
            {
                "cmd": "open_seq",
                "seq": seq,
                "img_dir": str(img_dir),
                "digits": int(digits),
                "width": int(width),
                "height": int(height),
            }
        )

    def arbitrate(self, frame: int, t_pre: int, track_ids, pre_boxes, det_boxes):
        return self._rpc(
            {
                "cmd": "arbitrate",
                "frame": int(frame),
                "t_pre": int(t_pre),
                "track_ids": [int(x) for x in track_ids],
                "pre_boxes": [[float(v) for v in b[:4]] for b in pre_boxes],
                "det_boxes": [[float(v) for v in b[:4]] for b in det_boxes],
            }
        )

    def close(self):
        if self.proc.poll() is None:
            try:
                self._rpc({"cmd": "close"})
            except Exception:
                self.proc.terminate()
            self.proc.wait(timeout=10)


def boxes_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0.0).prod(axis=-1)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0.0).prod(axis=-1)[:, None]
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0.0).prod(axis=-1)[None, :]
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


class Sam2LocalWindowArbitrator:
    """
    Causal local short-window SAM 2.1 Large arbitrator:
    - Records clean pre-conflict track states strictly up to current frame t.
    - When a conflict fires at t_trig on K in [2, 6] tracks, selects pre-conflict clean
      anchor t_pre ~ max(t_start, t_trig - 6) (window len <= 20, merge gap <= 8).
    - Extends causally frame-by-frame up to min(t_end, last_trig + 8, t_pre + 19).
    - Applies conservative 1-to-1 permutation override ONLY when SAM 2.1 mask overlap
      contradicts the fast tracker with margin >= delta_arb.
    """

    def __init__(self, client: Sam2Client | None, delta_arb: float = 0.15, max_window_len: int = 20, merge_gap: int = 8):
        self.client = client
        self.delta_arb = float(delta_arb)
        self.max_window_len = int(max_window_len)
        self.merge_gap = int(merge_gap)

        # Causal track observation history: tid -> deque of (frame, box4, max_iou, quality)
        self.history = {}
        self.active_window = None  # dict(t_pre, t_trig_first, t_trig_last, t_expire, track_ids, pre_boxes, events)

        self.invoked_frames = set()
        self.sam_steps = 0
        self.windows = []
        self.override_events = []
        self.skip_events = []
        self.sam_time_ms = 0.0
        self.peak_vram_gib = 0.0
        self.sam_calls = 0

    def open_seq(self, seq: str, img_dir: str, digits: int, width: int, height: int):
        self.history.clear()
        self.active_window = None
        self.invoked_frames = set()
        self.sam_steps = 0
        self.windows = []
        self.override_events = []
        self.skip_events = []
        self.sam_time_ms = 0.0
        self.peak_vram_gib = 0.0
        self.sam_calls = 0
        if self.client is not None:
            self.client.open_seq(seq, img_dir, digits, width, height)

    def record_frame(self, frame: int, tid_to_box: dict, qualities: dict | None = None):
        """Strictly causal state recording AFTER frame t decisions are finalized."""
        tids = sorted(tid_to_box.keys())
        if not tids:
            return
        boxes = np.asarray([tid_to_box[t][:4] for t in tids], dtype=np.float32)
        iou_mat = boxes_iou(boxes, boxes)
        np.fill_diagonal(iou_mat, 0.0)
        max_ious = iou_mat.max(axis=1) if len(tids) > 1 else np.zeros(len(tids), dtype=np.float32)
        for idx, tid in enumerate(tids):
            hist = self.history.setdefault(int(tid), deque(maxlen=40))
            q = float(qualities.get(tid, 1.0)) if qualities is not None else 1.0
            hist.append((int(frame), boxes[idx].copy(), float(max_ious[idx]), q))

    def _select_t_pre_and_boxes(self, t_cur: int, track_ids: list[int]):
        """Select clean pre-conflict anchor frame near max(1, t_cur - 6), within [t_cur - 19, t_cur - 1]."""
        earliest_allowed = max(1, t_cur - (self.max_window_len - 1))
        per_track = {}
        common_frames = None
        for tid in track_ids:
            hist = self.history.get(int(tid))
            if not hist:
                continue
            fmap = {f: (b, ov, q) for (f, b, ov, q) in hist if earliest_allowed <= f < t_cur}
            if fmap:
                per_track[int(tid)] = fmap
                s = set(fmap.keys())
                common_frames = s if common_frames is None else (common_frames & s)

        valid_tids = sorted(per_track.keys())
        if len(valid_tids) < 2:
            return None, [], []

        if common_frames:
            target = max(1, t_cur - 6)

            def score_anchor(f):
                # Prefer clean low-overlap frame closest to t_cur - 6 (strictly < t_cur).
                max_ov = max(per_track[t][f][1] for t in valid_tids)
                mean_q = sum(per_track[t][f][2] for t in valid_tids) / len(valid_tids)
                clean_pen = 0 if max_ov < 0.30 else 1
                return (clean_pen, abs(f - target), max_ov, -mean_q, -f)

            t_pre = min(sorted(common_frames), key=score_anchor)
            pre_boxes = [per_track[t][t_pre][0] for t in valid_tids]
            return int(t_pre), valid_tids, pre_boxes

        # Fallback if tracks entered at slightly staggered frames within [t_cur - 19, t_cur - 1]:
        # anchor at max common-or-latest pre frame before t_cur.
        best_frames = {t: max(per_track[t].keys()) for t in valid_tids}
        t_pre = max(earliest_allowed, min(best_frames.values()))
        # Only keep tracks whose frame is close enough or has a valid obs at/near t_pre
        chosen_tids = [t for t in valid_tids if abs(best_frames[t] - t_pre) <= 4 or t_pre in per_track[t]]
        if len(chosen_tids) < 2:
            return None, [], []
        pre_boxes = [per_track[t][t_pre][0] if t_pre in per_track[t] else per_track[t][best_frames[t]][0] for t in chosen_tids]
        return int(t_pre), chosen_tids, pre_boxes

    def _close_window(self):
        if self.active_window is not None:
            w = self.active_window
            self.windows.append(
                dict(
                    t_pre=w["t_pre"],
                    t_trig_first=w["t_trig_first"],
                    t_trig_last=w["t_trig_last"],
                    t_end=w["t_last_eval"],
                    length=w["t_last_eval"] - w["t_pre"] + 1,
                    track_ids=w["track_ids"],
                    overrides=w["overrides"],
                )
            )
            self.active_window = None

    def maybe_arbitrate(
        self,
        frame: int,
        triggered: bool,
        conflict_track_ids: list[int],
        det_boxes: np.ndarray,
        fast_det_to_tid: dict[int, int],
        eligible_mask: np.ndarray | None = None,
        tid_to_col_idx: dict[int, int] | None = None,
        count_only: bool = False,
    ) -> tuple[dict[int, int], dict]:
        """
        Either evaluate causal SAM 2.1 window (or dry-run count_only during budget calibration)
        and return conservatively overridden {det_idx: tid} plus metadata.
        """
        if self.active_window is not None and (
            frame > self.active_window["t_expire"]
            or (frame - self.active_window["t_pre"] + 1) > self.max_window_len
        ):
            self._close_window()

        win = self.active_window
        used_window = False

        if triggered:
            clean_tids = sorted({int(t) for t in conflict_track_ids if int(t) in self.history})[:6]
            if win is not None and len(set(clean_tids) & set(win["track_ids"])) >= 2 and (frame - win["t_pre"] + 1) <= self.max_window_len:
                win["t_trig_last"] = frame
                win["t_expire"] = min(frame + self.merge_gap, win["t_pre"] + self.max_window_len - 1)
                used_window = True
            elif len(clean_tids) >= 2:
                t_pre, valid_tids, pre_boxes = self._select_t_pre_and_boxes(frame, clean_tids)
                if t_pre is not None and len(valid_tids) >= 2:
                    self._close_window()
                    win = dict(
                        t_pre=t_pre,
                        t_trig_first=frame,
                        t_trig_last=frame,
                        t_last_eval=frame,
                        t_expire=min(frame + self.merge_gap, t_pre + self.max_window_len - 1),
                        track_ids=valid_tids[:6],
                        pre_boxes=pre_boxes[:6],
                        overrides=0,
                    )
                    self.active_window = win
                    used_window = True
        elif win is not None and frame <= win["t_expire"] and (frame - win["t_pre"] + 1) <= self.max_window_len:
            # Post-conflict exit check inside active local window.
            used_window = True

        if not used_window or win is None:
            return dict(fast_det_to_tid), dict(invoked=False, override=False)

        win["t_last_eval"] = frame
        self.invoked_frames.add(int(frame))

        if count_only or self.client is None or len(det_boxes) == 0:
            return dict(fast_det_to_tid), dict(invoked=True, override=False, count_only=True, t_pre=win["t_pre"])

        # Restrict detections to candidates near ANY track in this conflict cluster (plus already-matched dets).
        track_set = set(win["track_ids"])
        # Use previous known boxes of cluster tracks to filter candidate dets if M is large, or pass all local M dets.
        # On DanceTrack/SportsMOT M <= ~25 so passing det_boxes directly is tiny (~microseconds).
        resp = self.client.arbitrate(frame, win["t_pre"], win["track_ids"], win["pre_boxes"], det_boxes[:, :4])
        self.sam_calls += 1
        self.sam_steps += int(resp["mem_steps"])
        self.sam_time_ms += float(resp["elapsed_ms"])
        self.peak_vram_gib = max(self.peak_vram_gib, float(resp["peak_vram_gib"]))

        iou = np.asarray(resp["iou"], dtype=np.float32)  # (K, M)
        cov = np.asarray(resp["cov"], dtype=np.float32)  # (K, M)
        areas = np.asarray(resp["mask_areas"], dtype=np.float32)  # (K,)
        sam_mat = 0.70 * iou + 0.30 * cov  # (K, M)

        # Restrict to legal detections if eligible_mask is supplied.
        k_tids = resp["obj_ids"]
        m_cnt = len(det_boxes)
        valid_mat = sam_mat.copy()
        for k_idx, tid in enumerate(k_tids):
            if areas[k_idx] < 64.0:
                valid_mat[k_idx, :] = -1.0
                continue
            if eligible_mask is not None and tid_to_col_idx is not None and tid in tid_to_col_idx:
                col = tid_to_col_idx[tid]
                for m_idx in range(m_cnt):
                    if not eligible_mask[m_idx, col] and sam_mat[k_idx, m_idx] < 0.35:
                        valid_mat[k_idx, m_idx] = -1.0

        # Identify local fast pairs involving this track cluster.
        fast_tid_to_det = {tid: det for det, tid in fast_det_to_tid.items() if tid in track_set}
        fast_dets_local = set(fast_tid_to_det.values())

        # Solve 1-to-1 SAM2 assignment across cluster tracks and detections NOT committed to outside tracks.
        outside_locked_dets = {det for det, tid in fast_det_to_tid.items() if tid not in track_set}
        cand_dets = [m for m in range(m_cnt) if m not in outside_locked_dets]
        if not cand_dets:
            return dict(fast_det_to_tid), dict(invoked=True, override=False, reason="no_candidate_dets")

        sub_cost = np.where(valid_mat[:, cand_dets] >= 0.12, -valid_mat[:, cand_dets], 100.0)
        ri, ci = linear_sum_assignment(sub_cost)
        sam_tid_to_det = {}
        for r, c in zip(ri, ci):
            d = cand_dets[int(c)]
            if valid_mat[int(r), d] >= 0.18:
                sam_tid_to_det[k_tids[int(r)]] = int(d)

        # Check difference vs fast tracker on local cluster tracks.
        diff_tids = [t for t in k_tids if sam_tid_to_det.get(t) != fast_tid_to_det.get(t)]
        if not diff_tids:
            return dict(fast_det_to_tid), dict(invoked=True, override=False, reason="agrees")

        # Require unambiguous confidence gain >= delta_arb on BOTH cluster average and every changed pair.
        k_pos = {tid: i for i, tid in enumerate(k_tids)}
        sam_scores, fast_scores, margins = [], [], []
        valid_override = True
        for t in k_tids:
            ki = k_pos[t]
            d_sam = sam_tid_to_det.get(t)
            d_fast = fast_tid_to_det.get(t)
            s_sam = float(sam_mat[ki, d_sam]) if d_sam is not None else 0.0
            s_fast = float(sam_mat[ki, d_fast]) if d_fast is not None else 0.0
            sam_scores.append(s_sam)
            fast_scores.append(s_fast)
            if t in diff_tids:
                margin_t = s_sam - s_fast
                margins.append(margin_t)
                if d_sam is None or s_sam < 0.28 or margin_t < self.delta_arb:
                    valid_override = False

        mean_gain = (sum(sam_scores) - sum(fast_scores)) / max(1, len(diff_tids))
        if not valid_override or mean_gain < self.delta_arb or not margins:
            self.skip_events.append(
                dict(
                    frame=frame,
                    t_pre=win["t_pre"],
                    track_ids=k_tids,
                    diff_tids=diff_tids,
                    mean_gain=mean_gain,
                    min_pair_margin=min(margins) if margins else 0.0,
                    reason="below_delta_arb",
                )
            )
            return dict(fast_det_to_tid), dict(invoked=True, override=False, mean_gain=mean_gain)

        # Construct conservatively overridden mapping preserving outside tracks.
        new_map = {det: tid for det, tid in fast_det_to_tid.items() if tid not in track_set}
        for tid in k_tids:
            d_new = sam_tid_to_det.get(tid)
            if d_new is not None:
                if d_new in new_map:
                    # Safety guard: never assign two tracks to one detection.
                    return dict(fast_det_to_tid), dict(invoked=True, override=False, reason="collision_guard")
                new_map[d_new] = tid

        win["overrides"] += 1
        ev = dict(
            frame=frame,
            t_pre=win["t_pre"],
            track_ids=k_tids,
            diff_tids=diff_tids,
            fast_local={str(t): fast_tid_to_det.get(t) for t in k_tids},
            sam_local={str(t): sam_tid_to_det.get(t) for t in k_tids},
            mean_gain=mean_gain,
            min_pair_margin=min(margins),
        )
        self.override_events.append(ev)
        return new_map, dict(invoked=True, override=True, event=ev)

    def summary(self, total_frames: int) -> dict:
        self._close_window()
        n_inv = len(self.invoked_frames)
        return dict(
            total_frames=int(total_frames),
            invoked_frames=n_inv,
            invoked_fraction=n_inv / max(1, int(total_frames)),
            sam_calls=self.sam_calls,
            sam_steps=self.sam_steps,
            windows_count=len(self.windows),
            override_count=len(self.override_events),
            skip_count=len(self.skip_events),
            sam_time_ms=self.sam_time_ms,
            peak_vram_gib=self.peak_vram_gib,
            delta_arb=self.delta_arb,
        )
