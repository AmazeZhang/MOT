"""Offline-only pixel teacher/student agreement for S30 v2; no tracker receives GT or masks."""
import argparse

import numpy as np
from scipy.stats import rankdata
import torch

import s26_trackers as native
from s30_v2_common import RUN, now, read, sha, worker_device, write
from s30_v2_student import bind, root_for


def statistics(pred, target):
    p = np.concatenate(pred).astype(np.float64).ravel()
    t = np.concatenate(target).astype(np.float64).ravel()
    if not len(p):
        return dict(cells=0, L1=None, BCE=None, Pearson_r=None, AUROC=None)
    y = t >= 0.5
    positive = int(y.sum())
    negative = len(y) - positive
    auc = float((rankdata(p)[y].sum() - positive * (positive + 1) / 2) / (positive * negative)) if positive and negative else None
    cp = np.clip(p, 1e-7, 1 - 1e-7)
    return dict(
        cells=len(p),
        L1=float(np.abs(p - t).mean()),
        BCE=float(-(t * np.log(cp) + (1 - t) * np.log1p(-cp)).mean()),
        Pearson_r=float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else None,
        AUROC=auc,
        positive_cells=positive,
        negative_cells=negative,
        mean_prediction=float(p.mean()),
        mean_reference=float(t.mean()),
    )


@torch.inference_mode()
def run(physical):
    dev = worker_device(physical)
    pre = read(RUN / "preflight.json")
    results, cases = [], []
    pools = {(target, scope): ([], []) for target in ("Y2", "SAM2") for scope in ("overall", "volleyball")}
    case_sequences = {seq for scope, seq in pre["alignment_val"] if scope == "dance_val"}
    case_sequences = set(sorted(case_sequences)[:3])
    for sport in ("basketball", "football", "volleyball"):
        case_sequences.add(next(seq for scope, seq in pre["alignment_val"] if scope == "sports_val" and pre["sequences"][scope][seq]["sport"] == sport))

    for scope, seq in pre["alignment_val"]:
        domain = "dance" if scope == "dance_val" else "sports"
        folder = RUN / "masks" / scope / seq
        summary = read(folder / "summary.json")
        if sha(folder / "masks.npz") != summary["mask_sha256"]:
            raise RuntimeError("Offline teacher mask changed")
        with np.load(folder / "masks.npz", allow_pickle=False) as a:
            targets = a["det_targets"]
            gts = a["gt"]
        per_frame = {int(f): targets[targets[:, 0] == f] for f in np.unique(targets[:, 0])}
        overlaps = {(int(r[0]), int(r[1])): float(r[6]) for r in gts}
        if not len(targets):
            raise RuntimeError("No matched offline alignment targets")
        matched = {(int(r[0]), int(r[2])) for r in targets}
        triplets = [r for r in gts if all((int(r[0]) + delta, int(r[1])) in matched for delta in (-2, 0, 2))]
        candidates = triplets or [r for r in gts if (int(r[0]), int(r[1])) in matched]
        highest = sorted(candidates, key=lambda r: (-r[6], r[0], r[1]))[0]
        center = int(highest[0])
        ident = int(highest[1])
        case_frames = {max(1, center - 2), center, min(pre["sequences"][scope][seq]["frames"], center + 2)}

        for seed in (13, 37, 73):
            for target in ("Y2", "SAM2"):
                bind(domain, target, seed)
                root = root_for(domain, target, seed)
                if domain == "dance" and target == "Y2":
                    record = pre["baselines"][f"B2_PAFPN_RT_s{seed}"]["fit"]
                else:
                    record = read(root / "pair_fit/B2_PAFPN_RT/summary.json")
                if sha(record["checkpoint"]) != record["checkpoint_sha256"]:
                    raise RuntimeError("Alignment checkpoint changed")
                model = native.build_pair_model(native.B2_PAFPN).to(dev).eval()
                model.load_state_dict(torch.load(record["checkpoint"], map_location="cpu", weights_only=True), strict=True)
                reader = native.FeatureReader("val", seq)
                values = {group: ([], []) for group in ("all", "unoccluded", "high_occlusion")}
                for frame, rows in sorted(per_frame.items()):
                    sel = reader.slice_indices(frame, frame)
                    raw = reader.get_boxes(sel)
                    tok = reader.get_tokens(sel)
                    box = torch.as_tensor(raw[:, :4], device=dev)
                    _, logit, _ = model.encode(torch.from_numpy(tok).to(dev), box, torch.zeros(len(raw), dtype=torch.long, device=dev))
                    pred = logit.sigmoid().cpu().numpy()
                    start = int(reader.offsets[frame - 1])
                    for row in rows:
                        det = int(row[1]) - start
                        gtid = int(row[2])
                        p = pred[det]
                        t = row[3:]
                        ov = overlaps[(frame, gtid)]
                        for group, include in [("all", True), ("unoccluded", ov < 0.05), ("high_occlusion", ov >= 0.30)]:
                            if include:
                                values[group][0].append(p)
                                values[group][1].append(t)
                        for scope_name in ("overall", "volleyball"):
                            if scope_name == "overall" or pre["sequences"][scope][seq].get("sport") == "volleyball":
                                pools[(target, scope_name)][0].append(p)
                                pools[(target, scope_name)][1].append(t)
                        if seq in case_sequences and seed == 13 and frame in case_frames and gtid == ident:
                            cases.append(
                                dict(
                                    scope=scope,
                                    sequence=seq,
                                    frame=frame,
                                    gt_id=gtid,
                                    seed=seed,
                                    student=target,
                                    reference=t.reshape(7, 7).tolist(),
                                    prediction=p.reshape(7, 7).tolist(),
                                    max_gt_iou=ov,
                                    role="offline diagnostic only; SAM2 teacher is not human pixel ground truth",
                                )
                            )
                results.append(
                    dict(
                        scope=scope,
                        sequence=seq,
                        sport=pre["sequences"][scope][seq].get("sport"),
                        seed=seed,
                        target=target,
                        groups={k: statistics(*v) for k, v in values.items()},
                        checkpoint_sha256=record["checkpoint_sha256"],
                    )
                )
                del model

    combined = {}
    for target in ("Y2", "SAM2"):
        combined[target] = {}
        for sport in ("overall", "volleyball"):
            combined[target][sport] = statistics(*pools[(target, sport)])
    gates = dict(
        volleyball_lower_l1=combined["SAM2"]["volleyball"]["L1"] < combined["Y2"]["volleyball"]["L1"],
        overall_higher_auroc=combined["SAM2"]["overall"]["AUROC"] > combined["Y2"]["overall"]["AUROC"],
    )
    write(
        RUN / "visibility_alignment.json",
        dict(
            status="COMPLETED",
            at=now(),
            per_sequence_seed=results,
            summary=combined,
            gates=gates,
            all_primary_metrics_better=all(
                combined["SAM2"][s][k] < combined["Y2"][s][k] for s in ("overall", "volleyball") for k in ("L1", "BCE")
            )
            and all(
                combined["SAM2"][s][k] > combined["Y2"][s][k] for s in ("overall", "volleyball") for k in ("Pearson_r", "AUROC")
            ),
            aggregation="pooled cell-level metrics, all3seeds and fixed11videos; per-video/seed metrics also returned",
            auroc_binary_reference_rule="SAM2 soft cell visibility>=0.50",
            independence="correlated cells; no statistical significance or human-mask accuracy claim",
            teacher_role="offline SAM2 pseudo-reference; never read during tracker inference",
            cases=cases,
            case_rule="first3Dance and first1perSport in fixed11; maximum box-overlap matched object with available -2/0/+2 triplet (otherwise available matched center with gaps disclosed), seed13 both models",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--physical", type=int, required=True)
    a = p.parse_args()
    run(a.physical)
