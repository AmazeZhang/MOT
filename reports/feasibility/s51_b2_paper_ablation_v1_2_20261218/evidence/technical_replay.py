from collections import Counter
from decimal import Decimal
import csv
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

from s51_common import LEARNED, PUBLIC, REPORT, ROOT, RUN, S26, SPEC, PROTOCOL_SHA, read_json, sha
from s51_score import METRICS

attempt=Path(sys.argv[1])
read_csv=lambda p:list(csv.DictReader(p.open(newline='')))
report=REPORT
score=attempt/'stage_d'
asset=read_json(attempt/'stage_a0/asset_locks.json')
blind_path=attempt/'stage_c/blind_lock_all.json'
seal=read_json(blind_path)
assert (seal['total_predictions'],seal['gt_read'])==(225,False)
assert read_json(score/'gt_open_authorization.json')['blind_lock_sha256']==sha(blind_path)
assert read_json(score/'gt_open_authorization.json')['at']>=seal['at']
truth=read_json(S26/'input_inventory.json')['sequences']['val']
S=ScoreReplay=read_json(report/'evidence/official_and_anchors.json')
aggregate=read_csv(report/'aggregate_metrics.csv')
seqs=read_csv(report/'per_sequence_metrics.csv')
assert len(aggregate)==20 and len(seqs)==500
assert Counter(r['evidence_role'] for r in aggregate)=={'new_official':9,'historical_official':11}
assert Counter(r['evidence_role'] for r in seqs)=={'new_official':225,'historical_official':275}
conditions=Counter((r['condition'],r['seed'],r['sequence']) for r in aggregate+seqs)
assert set(conditions.values())=={1}
# Replay every exported decimal representation and every new sealed prediction from disk.
for row in aggregate+seqs:
    key=row['condition'] if row['seed']=='NA' else f'{row["condition"]}_s{row["seed"]}'
    source=S[key]; seq=row['sequence']; combined=seq=='COMBINED_SEQ';
    selected=source['scores'][seq] if combined else source['scores']['per_sequence'][seq]
    source_clear=source['clear']['combined'] if combined else source['clear']['per_sequence'][seq]
    for m in METRICS:
        assert Decimal(row[m])==Decimal(str(selected[m])),(key,seq,m)
    assert int(row['high_overlap_idsw'])==source_clear['high_overlap'] and int(row['after_gap_idsw'])==source_clear['after_gap']
    assert int(row['num_frames'])==(25508 if combined else truth[seq]['frames'])
    if row['evidence_role']=='new_official' and not combined:
        srow=seal['conditions'][key]
        trajectory=Path(srow['trackers'])/f'{seq}.txt'
        sound=srow['sequences'][seq]
        assert sha(trajectory)==sound['sha256'] and sound['gt_read'] is False
        assert len(trajectory.read_text().splitlines())==sound['rows']

for a in read_json(report/'artifacts.json')['files'].values():
    p=report/a['path']; assert p.stat().st_size==a['bytes'] and sha(p)==a['sha256']
intake=read_json(attempt/'stage_a0/preflight.json')
assert intake['protocol_sha256']==PROTOCOL_SHA and intake['asset_locks_sha256']==sha(attempt/'stage_a0/asset_locks.json')
fit=read_csv(report/'evidence/fit_summary.csv'); curve=read_csv(report/'learning_curves.csv'); cal=read_csv(report/'evidence/calibration_grid.csv')
assert len(fit)==7 and len(curve)==42 and len(cal)==189
m=read_json(report/'run_manifest.json')
assert m['coverage']['historical_anchors']==11 and m['coverage']['completed_official_aggregate']==9
assert {r['seed'] for r in fit}=={'13','37','73'}
assert {(r['condition'],int(r['seed'])) for r in fit}==set(LEARNED)
for a,s in LEARNED:
    hist=[r for r in curve if r['condition']==a and r['seed']==str(s)]
    items=[r for r in cal if r['condition']==a and r['seed']==str(s)]
    sealed=read_json(attempt/'stage_b/blind_lock_b.json')['arms'][f'{a}_s{s}']
    p=Path(sealed['receipt']).parent/'pair_fit'/a
    assert len(hist)==6 and len(items)==27 and len({tuple(x[k] for k in ('appearance_weight','high','low')) for x in items})==27
    assert all(int(r['epoch_samples'])==20355 for r in hist) and hist[-1]['samples']=='122130' and hist[-1]['step']=='40710'
    assert {r['frames'] for r in items}=={'640'} and sum(r['selected']=='True' for r in items)==1
    assert hist[-1]['checkpoint_sha256']==sha(p/'final.pt')
proc=read_json(report/'evidence/process_receipts.json')
expected=SPEC['gpu_safety']['six_gpu_uuids']
for label,r in proc.items():
    if r['logical_devices']:
        code=r['logical_devices']['cuda:0']; assert code['physical_index'] in expected and expected[code['physical_index']]==r['cuda_visible_devices']
        assert code['uuid']==r['cuda_visible_devices'] and r['cuda_device_order']=='PCI_BUS_ID' and r['exit_code']==0
    else:
        assert r['cuda_visible_devices']=='' and r['gpu_seconds']==0
outcome=read_json(report/'diagnostics.json')
results=[]
for seed in (13,37,73):
    a=S[f'B2_PAFPN_RT_s{seed}']['scores']['COMBINED_SEQ']; b=S[f'PAFPN_B2_K0_s{seed}']['scores']['COMBINED_SEQ']
    results.append((seed,a['HOTA']-b['HOTA'],a['AssA']-b['AssA']))
from statistics import mean
same_seeds=[s for s,x,y in results if x>0 and y>0]
assert same_seeds==outcome['same_positive_seeds']
assert mean(x for _,x,_ in results)==outcome['paired_mean']['HOTA']
assert mean(y for _,_,y in results)==outcome['paired_mean']['AssA']
assert bool(mean(x for _,x,_ in results)>=.5 and mean(y for _,_,y in results)>=.8 and len(same_seeds)>=2)==outcome['neighbor_claim_supported']
print(json.dumps(dict(official_aggregate=9,official_sequences=225,prior_anchors=11,returned_metric_cells=len(aggregate+seqs)*11,prediction_hashes=225,
    learning_curves=42,calibration_trials=189,seed_deltas=results,same_positive_seeds=same_seeds,gpu_processes=sum(bool(r['logical_devices']) for r in proc.values()),
    report_hashes=len(read_json(report/'artifacts.json')['files']),decision=m['decision'],gpu_hours=m['resources']['gpu_hours']),sort_keys=True))
