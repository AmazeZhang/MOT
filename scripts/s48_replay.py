"""Read-only validation of S48's partial Stage B handoff."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from s47r_common import EXECUTION_ORDER, read_csv_dicts, read_json
from s48_identity_contract import FRAMES
from s48_runtime import REPORT, check_inventory


def check_tables(evidence: Path) -> dict:
    keys = {(arm, seq) for arm in EXECUTION_ORDER for seq in FRAMES}
    tables = []
    for name in ('coverage.csv', 'k_age_and_recovery_crosstab.csv'):
        rows = read_csv_dicts(evidence/name)
        indexed = {(row['arm'], row['sequence']): row for row in rows}
        assert len(rows) == len(indexed) == 88 and set(indexed) == keys
        tables.append(indexed)
    coverage, age = tables
    reads = {arm: Counter() for arm in EXECUTION_ORDER}
    for arm,seq in sorted(keys):
        c, k = coverage[arm,seq], age[arm,seq]
        assert int(c['frames']) == FRAMES[seq]
        ks = [int(k[f'k{i}_reads']) for i in range(1,7)]
        birth = {int(d): n for d,n in json.loads(k['birth_anchor_age_frequency']).items()}
        extra = {int(d): n for d,n in json.loads(k['extra_anchor_age_frequency']).items()}
        n, multi = sum(ks), sum(ks[1:])
        assert min(ks) >= 0 and all(d > 0 and type(v) is int and v > 0 for d,v in birth.items())
        assert all(d >= 16 and type(v) is int and v > 0 for d,v in extra.items())
        assert n == sum(birth.values()) == int(c['active_object_steps']) == int(k['active_steps'])
        assert multi == int(c['acm_extra_reads']) == int(k['actual_k2_plus_reads'])
        assert sum(i * count for i,count in enumerate(ks)) == sum(extra.values())
        assert int(c['recoveries']) == int(k['recoveries'])
        reads[arm].update(frames=int(c['frames']), active_reads=n, multi_anchor_reads=multi,
                          extra_anchor_instances=sum(extra.values()), lost_recoveries=int(k['recoveries']))
    return {'coverage_rows':len(coverage),'k_age_rows':len(age),'frame_steps':sum(r['frames'] for r in reads.values()),
            'by_arm':{arm:dict(r) for arm,r in reads.items()}}


def replay(report: Path) -> dict:
    manifest = read_json(report/'run_manifest.json')
    entries = read_json(report/'artifacts.json')['files']
    expected = {item['path']: item for item in entries}
    assert len(entries) == len(expected)
    assert set(expected) == {str(p.relative_to(report)) for p in report.rglob('*') if p.is_file() and p != report/'artifacts.json'}
    count = check_inventory(report, expected)
    checks = check_tables(report/'evidence')
    assert checks == read_json(report/'evidence/partial_table_summary.json')
    assert manifest['status'] == 'PARTIAL' and manifest['decision'] == 'INCONCLUSIVE'
    assert manifest['stages']['B']=='PARTIAL' and manifest['stages']['G0']==manifest['stages']['D']=='NOT_RUN'
    return {'status':'PASS','artifacts_verified':count,'decision':manifest['decision'],**checks}


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--report',type=Path,default=REPORT)
    print(json.dumps(replay(cli.parse_args().report),indent=2))
