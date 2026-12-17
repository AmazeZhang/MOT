"""Replay S47 v2 score arithmetic after a partial handoff without resuming Stage C."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from s47r_common import read_csv_dicts, read_json, sha256_file, write_csv, write_json
from s47v2_report import CONDITIONS, compute_effects, score_views
from s47v2_runtime import REPORT, protocol


def derive(report: Path) -> tuple[dict, dict[str, list]]:
    evidence = report / "evidence"
    source = evidence / "scores_all_34_compact.json"
    raw = read_json(source)
    aggregate, by_sequence = score_views(raw["scores"])
    spec = protocol()
    seqs = list(spec["data"]["frame_counts"])
    order = spec["execution"]["decision_tiebreak"]
    assert raw["conditions"] == CONDITIONS and raw["seqs"] == seqs
    assert set(aggregate) == set(by_sequence) == set(CONDITIONS)
    assert all(set(rows) == set(seqs) for rows in by_sequence.values())
    anchors = read_csv_dicts(evidence / "anchor_parity.csv")
    assert len(anchors) == 36 and all(r["passed"] == "True" for r in anchors)

    def rank_key(arm: str) -> tuple:
        score = aggregate[f"{arm}_MIX"]
        return -score["HOTA"], -score["AssA"], -score["IDF1"], score["IDSW"], order.index(arm)

    ranked = sorted(order, key=rank_key)
    leader = f"{ranked[0]}_MIX"
    cfg = spec["evaluation"]["gate_all_against_each"]
    gates = []
    paired = []
    summaries = []
    for ref in spec["evaluation"]["comparators"]:
        for metric in ("HOTA", "AssA", "IDF1", "DetA", "IDSW"):
            value = aggregate[leader][metric] - aggregate[ref][metric]
            is_count = metric == "IDSW"
            cap = cfg[f"{metric}_{'max' if is_count else 'min'}_delta"]
            gates.append(dict(condition=leader, comparator=ref, metric=metric, value=value,
                              operator="<=" if is_count else ">=", threshold=cap,
                              passed=value <= cap if is_count else value >= cap))
        deltas = {seq: by_sequence[leader][seq]["HOTA"] - by_sequence[ref][seq]["HOTA"] for seq in seqs}
        wins, ties, losses = (sum(check(d) for d in deltas.values()) for check in (lambda d: d > 0, lambda d: d == 0, lambda d: d < 0))
        cap = cfg["strictly_better_HOTA_videos_min"]
        gates.append(dict(condition=leader, comparator=ref, metric="HOTA_strict_wins", value=wins,
                          operator=">=", threshold=cap, passed=wins >= cap))
        paired.extend(dict(condition=leader, comparator=ref, sequence=seq, hota_delta=d) for seq, d in deltas.items())
        summaries.append(dict(comparator=ref, wins=wins, ties=ties, losses=losses, median_hota_delta=statistics.median(deltas.values()),
                              worst_two=[{s: deltas[s]} for s in sorted(seqs, key=deltas.get)[:2]]))
    effects, paired_effects = compute_effects(aggregate, by_sequence, seqs)
    metadata = dict(source="evidence/scores_all_34_compact.json", source_sha256=sha256_file(source),
                    scope="Read-only score arithmetic after the Stage C stop. No GT or re-evaluation.",
                    formal_decision=read_json(report / "run_manifest.json")["decision"],
                    mix_score_leader=leader, metrics=aggregate[leader], mix_rank=[f"{arm}_MIX" for arm in ranked],
                    numeric_gates_passed=sum(g["passed"] for g in gates), numeric_gates_planned=len(gates),
                    matched_anchor_rows=len(anchors), video_comparisons=summaries)
    return metadata, {"score_only_gates.csv": gates, "score_only_paired_videos.csv": paired,
                      "score_only_effects.csv": effects, "score_only_effect_paired_videos.csv": paired_effects}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--write", action="store_true", help="Write only the score-only replay tables")
    args = parser.parse_args()
    summary, tables = derive(args.report)
    folder = args.report / "evidence"
    if args.write:
        write_json(folder / "score_only_replay.json", summary)
        for name, rows in tables.items():
            write_csv(folder / name, list(rows[0]), rows)
    else:
        assert read_json(folder / "score_only_replay.json") == summary
        for name, rows in tables.items():
            assert read_csv_dicts(folder / name) == [{k: str(v) for k, v in row.items()} for row in rows]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
