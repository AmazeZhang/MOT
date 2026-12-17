"""S48 arithmetic only. No server I/O, CUDA, inference, CLEAR or TrackEval."""
from collections import Counter

FRAMES = dict(zip(
    ("dancetrack" + s for s in "0012 0020 0024 0033 0037 0044 0053 0086".split()),
    (1203, 583, 763, 803, 1203, 1203, 1204, 603),
))
PROFILE_IDSW = {"S0": 925, "S7": 813, "S4": 847}


def sequence_scores(scores):
    """Adapt the S47 'scores' object to the argument used at s47r_residuals:441."""
    if len(scores) != 34:
        raise ValueError("expected all 34 conditions")
    result = {}
    for condition, record in scores.items():
        by_seq = record["per_sequence"]
        if set(by_seq) != set(FRAMES):
            raise ValueError(f"incomplete scores for {condition}")
        counts = [row["IDSW"] for row in by_seq.values()]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError(f"invalid IDSW in {condition}")
        if sum(counts) != record["COMBINED_SEQ"]["IDSW"]:
            raise ValueError(f"inconsistent IDSW in {condition}")
        result[condition] = by_seq
    for arm, total in PROFILE_IDSW.items():
        if sum(row["IDSW"] for row in result[arm + "_MIX"].values()) != total:
            raise ValueError(f"unexpected {arm} IDSW")
    return result


def check_switches(rows, by_seq):
    """Validate all 24 counts, including strata with no switches."""
    seen, counts = set(), Counter()
    for row in rows:
        arm, seq = row["arm"], row["sequence"]
        frame, gt = int(row["frame"]), int(row["gt_id"])
        key = arm, seq, frame, gt
        if key in seen or arm not in PROFILE_IDSW or not 1 <= frame <= FRAMES[seq]:
            raise ValueError(f"invalid switch key {key}")
        if not 1 <= int(row["previous_frame"]) < frame or int(row["gap"]) != frame - int(row["previous_frame"]) - 1:
            raise ValueError(f"invalid switch gap {key}")
        if int(row["previous_tid"]) == int(row["current_tid"]):
            raise ValueError(f"unchanged switch {key}")
        seen.add(key)
        counts[arm, seq] += 1
    for arm in PROFILE_IDSW:
        for seq in FRAMES:
            if counts[arm, seq] != by_seq[arm + "_MIX"][seq]["IDSW"]:
                raise ValueError(f"switch count mismatch {arm}/{seq}")
    return len(seen)


def _owners(matches):
    """Map active track -> detection (-1 unmatched) to detection -> track."""
    owners = {}
    for tid, det in matches.items():
        if type(tid) is not int or tid <= 0 or type(det) is not int or det < -1:
            raise ValueError("expected positive integer tid and detector index >= -1")
        if det >= 0:
            if det in owners:
                raise ValueError("duplicate detection ownership")
            owners[det] = tid
    return owners


def conflict(on, off):
    """Blind, whole-frame decision. Never takes GT or partial candidate lists."""
    if on.keys() != off.keys():
        raise ValueError("inconsistent active tracks")
    a, b = _owners(on), _owners(off)
    return any(a[d] != b[d] for d in a.keys() & b.keys())


def outcomes(on, off, targets):
    """Post-lock offline only. targets = eligible tid -> current reference det."""
    flag = conflict(on, off)
    if not targets.keys() <= on.keys() or len(_owners(targets)) != len(targets):
        raise ValueError("invalid reference mapping")
    counts = Counter(eligible=len(targets))
    for t, ref in targets.items():
        a, b = int(on[t] == ref), int(off[t] == ref)
        counts["on"] += a
        counts["off"] += b
        counts["switch"] += b if flag else a
        counts["on_only"] += a * (1 - b)
        counts["off_only"] += b * (1 - a)
        counts["both"] += a * b
        counts["neither"] += (1 - a) * (1 - b)
    return flag, counts


def decision(rows):
    """One summed row per (video, conflict flag), with explicit zero rows."""
    totals, seen = {s: Counter() for s in FRAMES}, set()
    for r in rows:
        seq, flag = r["sequence"], r["conflict"]
        if seq not in FRAMES or type(flag) is not bool or (seq, flag) in seen:
            raise ValueError("invalid stratum key")
        seen.add((seq, flag))
        keys = "eligible on off switch on_only off_only both neither".split()
        if any(type(r[k]) is not int or r[k] < 0 for k in keys):
            raise ValueError("invalid count")
        if (r["eligible"] != sum(r[k] for k in keys[4:])
                or r["on"] != r["on_only"] + r["both"]
                or r["off"] != r["off_only"] + r["both"]
                or r["switch"] != r["off" if flag else "on"]):
            raise ValueError("inconsistent attribution")
        totals[seq].update({k: r[k] for k in keys})
    if len(seen) != 2 * len(FRAMES):
        raise ValueError("incomplete coverage")
    n = sum(totals.values(), Counter())
    if any(not v["eligible"] for v in totals.values()) or n["on_only"] + n["off_only"] < 30:
        return "INSUFFICIENT"
    for control in ("on", "off"):
        if n["switch"] - n[control] < 10 or sum(v["switch"] > v[control] for v in totals.values()) < 4:
            return "STOP"
    return "REVIEW_ONLY"
