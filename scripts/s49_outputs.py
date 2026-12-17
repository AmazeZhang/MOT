"""CPU validation and MIX-only rendering for sealed blind rollouts."""
from __future__ import annotations

import numpy as np
from pathlib import Path

from s47r_common import render_three_views_from_cache, rows_to_mot_text, sha256_file, write_json
from s47v2_worker import inspect_rollout
from s49_runtime import OLD, RUN, config, inv, read_gzip, read_json, rehash


def compare_prefix(new, historical, prefix):
    with np.load(new,allow_pickle=False) as a,np.load(historical,allow_pickle=False) as h:
        assert set(a.files)==set(h.files)
        ai=a['frames']<=prefix; hi=h['frames']<=prefix
        for f in a.files:
            x,y=(a[f][ai],h[f][hi]) if f!='img_wh' else (a[f],h[f])
            assert x.shape==y.shape and x.dtype==y.dtype, (f,x.shape,y.shape,x.dtype,y.dtype)
            if x.tobytes()!=y.tobytes():
                changed=(x.view('uint8').reshape(len(x),-1)!=y.view('uint8').reshape(len(y),-1)).any(axis=1)
                idx=int(np.where(changed)[0][0])
                key=(int(a['frames'][ai][idx]),int(a['tids'][ai][idx])) if f!='img_wh' else None
                raise AssertionError(f'Historical S4 prefix differs in {f}, first row {idx}, frame/tid {key}, comparison through frame {prefix}')
    return {'passed':True,'through_frame':prefix,'compared_arrays':len(a.files)}


def validate_job(directory: Path, stage_b=None):
    item=read_json(directory/'job.json')
    assert item['status']=='COMPLETED' and not item['gt_read']
    assert rehash(directory,item['files'])==3
    policy,seq,frames=item['policy'],item['sequence'],item['frames']
    npz=directory/'cache.npz'; ledger=directory/'ledger.json.gz'
    inspect=inspect_rollout(npz,ledger,policy,seq,frames)
    hist_dir=RUN/'stage_a0/input_lock.json'
    hl=read_json(hist_dir)['S4_history_by_sequence'][seq]
    hist_cache=OLD/f'stage_b/caches/S4/{seq}.npz'
    hist_ledger=OLD/f'stage_b/ledgers/S4/{seq}_ledger.json.gz'
    assert sha256_file(hist_cache)==hl['cache_sha256'] and sha256_file(hist_ledger)==hl['ledger_sha256']
    telemetry=read_json(directory/'ownership.json')
    assert telemetry['policy']==policy
    first=telemetry['first_edit']
    prefix=frames if first is None else first
    check=compare_prefix(npz,hist_cache,prefix)
    historical=read_gzip(hist_ledger)['frames']
    new=read_gzip(ledger)['frames']
    disagreements=[]
    winners=0
    by_t={r['t']:r for r in new}
    for current,prior in zip(new,historical):
        t=current['t']; own=current['ownership']
        assert t==prior['t']==own['frame']
        assert len(own['writers'])==len(set(own['writers'])) and set(own['encoded'])==set(own['writers'])
        assert sum(own['K_active'].values())==own['active']==current['pre_m_active_count']
        assert set(own['edited'])<=set(map(str,own['writers']))
        assert own['candidate_counts']['JOINT']<=own['candidate_counts']['ROBUST']==own['candidate_counts']['MATCH']
        assert own['candidate_counts']['SELF']<=own['candidate_counts']['ROBUST']
        assert sum(own['edited'].values())==(0 if policy=='A1' else own['candidate_counts'][policy])
        assert all(0<=v<=own['on_positive'] for v in own['candidate_counts'].values())
        winners+=own['on_positive']
        current_assignments={tid:(m['pass'],m['det_id']) for tid,m in current['match_passes'].items()}
        prior_assignments={tid:(m['pass'],m['det_id']) for tid,m in prior['match_passes'].items()}
        if current_assignments!=prior_assignments:
            assert t>prefix, f'Pre-intervention assignment differs {seq}/{t}'
            disagreements.append(t)
    for event in telemetry['first_spatial_reads_of_edits']:
        write,tid,read,kind=(event[k] for k in ('write_frame','tid','read_frame','spatial_source'))
        assert write<read and str(tid) in by_t[write]['ownership']['edited']
        assert write in by_t[read]['ownership']['spatial_sources'][str(tid)][kind]
    for e in telemetry['qualifying_reads']:
        row=by_t[e['write_frame']]['ownership']
        assert all(row[k]>0 for k in ('robust_not_joint','robust_not_self','robust_match_symdiff'))
    note={'cache_prefix':check,'seq':seq,'policy':policy,'first_write':first,
          'first_assignment_divergence_vs_historical':min(disagreements) if disagreements else None,
          'assignment_comparison':'structural frame decisions; IDs are local after rollout divergence',
          'frame_ownership_rows':len(new),'on_foreground_pixels':winners,'row_keys_and_detection_ownership':inspect,
          'qualifying_reads':len(telemetry['qualifying_reads']),'historical_validation_external_cpu':True}
    if stage_b is not None:
        path=stage_b/'predictions'/f'{policy}_MIX'/f'{seq}.txt'
        path.parent.mkdir(parents=True,exist_ok=True)
        text=rows_to_mot_text(render_three_views_from_cache(npz)['MIX'])
        with path.open('x',encoding='utf-8') as out: out.write(text)
        note['prediction']=str(path.relative_to(RUN))
    else:
        text=rows_to_mot_text(render_three_views_from_cache(npz)['MIX'])
        note['rendered_bytes']=len(text.encode())
    return note


def lock_b(stage_b,directories):
    assert len(directories)==32
    seen=set(); paths=[]; checks=[]
    for directory in directories:
        row=validate_job(directory,stage_b)
        key=(row['policy'],row['seq']); assert key not in seen
        seen.add(key); checks.append(row)
        paths.extend([directory/n for n in ('cache.npz','ledger.json.gz','ownership.json','job.json')])
        paths.append(RUN/row['prediction'])
    assert seen=={(p,s) for p in config()['methods']['order'] for s in config()['data']['frame_counts']}
    write_json(stage_b/'prefix_and_output_checks.json',checks)
    data=inv(RUN,paths)
    assert len(data)==160
    write_json(stage_b/'prediction_lock.json',{'at':__import__('s49_runtime').now(),'gt_read':False,'inventory':data})
    return checks
