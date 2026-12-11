"""Official CPU S31 tracking metrics and exact frozen promotion arithmetic."""
import argparse
import os
from pathlib import Path
import statistics
from s31_common import *


def score(phase):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU-only official scoring')
    from run_s15_motip import evaluate_trackers
    from export_s16_c import trackeval_dataset
    from run_s16_b1 import clear_event_trace
    pre=read(RUN/'preflight.json')
    for domain in ('dance','sports'):
        scope=domain+'_val';meta=pre['sequences'][scope];seqs=sorted(meta);receipts={};identities={};locations={}
        targets=[('OCC',s) for s in (13,37,73)] if phase=='occ' else [('B0',0)]+[(t,s) for t in ('B1','Y2') for s in (13,37,73)]
        if phase=='hybrid' and read(RUN/'track2_decision.json')['hybrid_occ_trigger']:targets += [('OCC',s) for s in (13,37,73)]
        for target,seed in targets:
            name=f'{target}_s{seed}'
            if phase=='occ':
                root=RUN/'students'/domain/'OCC'/f'seed{seed}';receipt=read(root/'evaluation_receipt.json');folder=root/'val_trackers/B2_PAFPN_RT';condition='B2_PAFPN_RT_SAM2_OCC_ONLY'
            else:
                from s31_track import identity
                root=RUN/'hybrid'/domain/target/f'seed{seed}';receipt=read(root/'receipt.json');folder=root/'trackers';condition=identity(target)
            if receipt['gt_read'] or set(receipt['sequences'])!=set(seqs):raise RuntimeError('Evaluation scope/GT boundary mismatch')
            for seq,row in receipt['sequences'].items():
                if sha(folder/f'{seq}.txt')!=row['sha256']:raise RuntimeError('Immutable trajectory hash changed')
            locations[name]=folder;receipts[name]=receipt;identities[name]=dict(condition=condition,seed=seed)
        root=RUN/'score_inputs'/phase/domain;root.mkdir(parents=True,exist_ok=False)
        for name,folder in locations.items():(root/name).symlink_to(folder,target_is_directory=True)
        strata={sport:[s for s in seqs if meta[s]['sport']==sport] for sport in ('basketball','football','volleyball')} if domain=='sports' else None
        dest=RUN/'official'/phase/domain
        scores=evaluate_trackers(root,sorted(locations),seqs,dest,data_root=Path(meta[seqs[0]]['path']).parent,strata=strata)
        dataset=trackeval_dataset(root,dest,data_root=Path(meta[seqs[0]]['path']).parent,conditions=sorted(locations))
        clear={};case_events={}
        for name in locations:
            details={};events={}
            for seq in seqs:
                data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,seq),'pedestrian');trace=clear_event_trace(data);rows=trace['idsw_events']
                if len(rows)!=scores[name]['per_sequence'][seq]['IDSW']:raise RuntimeError('CLEAR events disagree with official IDSW')
                details[seq]=dict(idsw=len(rows),high_overlap=sum(r['heavy_gt_overlap_iou030'] for r in rows),after_gap=sum(r['gap_unmatched_frames']>0 for r in rows))
                events[seq]=rows
            clear[name]=dict(per_sequence=details,combined={k:sum(r[k] for r in details.values()) for k in ('idsw','high_overlap','after_gap')})
            case_events[name]=events
        write(dest/'clear_events.json',case_events)
        write(dest/'bundle.json',dict(scores=scores,identities=identities,receipts=receipts,sequences=seqs,strata=strata,frames=sum(m['frames'] for m in meta.values()),clear=clear,
              baseline_bundle=dict(path=str(S30/'official'/domain/'bundle.json'),sha256=sha(S30/'official'/domain/'bundle.json')),
              gt_hashes={s:sha(Path(meta[s]['path'])/'gt/gt.txt') for s in seqs},provenance='CROSS_TRACKING_DETECTOR_TRANSFER' if domain=='sports' else 'S26_TRAIN40_ONLY'))
    decisions(phase)
    # This is existing-evidence handoff bookkeeping, not another evaluation.
    import subprocess
    write(RUN/'status.json',dict(stage='B_TRACK2_COMPLETED' if phase=='occ' else 'C_HYBRID_COMPLETED',status='RUNNING',at=now(),next='automatic next frozen stage'))
    with (RUN/f'{phase}_progress_report.log').open('xb') as log:
        subprocess.run(command('s31_report'),cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,check=True)


def decisions(phase):
    mean=statistics.mean;seeds=(13,37,73)
    new={d:read(RUN/'official'/phase/d/'bundle.json')['scores'] for d in ('dance','sports')}
    old={d:read(S30/'official'/d/'bundle.json')['scores'] for d in ('dance','sports')}
    def values(scores,target,metric='HOTA',stratum=None):
        return [scores[f'{target}_s{s}']['strata'][stratum][metric] if stratum else scores[f'{target}_s{s}']['COMBINED_SEQ'][metric] for s in seeds]
    if phase=='occ':
        comparisons={};gate=True;trigger=False
        for d in ('dance','sports'):
            deltas={}
            for metric in ('HOTA','AssA'):
                deltas[metric]=[a-b for a,b in zip(values(new[d],'OCC',metric),values(old[d],'SAM2',metric))]
                gate &= mean(deltas[metric])>0
            y2=[a-b for a,b in zip(values(new[d],'OCC'),values(old[d],'Y2'))]
            trigger |= mean(y2)>0
            comparisons[d]=dict(vs_silhouette=deltas,hota_vs_y2=y2)
        volleyball=[a-b for a,b in zip(values(new['sports'],'OCC',stratum='volleyball'),values(old['sports'],'Y2',stratum='volleyball'))]
        write(RUN/'track2_decision.json',dict(at=now(),mechanism_numerical_gate_pass=bool(gate),comparisons=comparisons,volleyball_delta_y2=volleyball,
              volleyball_bonus_pass=mean(volleyball)>=.5 and all(v>0 for v in volleyball),hybrid_occ_trigger=bool(trigger),
              claim_boundary='whole supervision target change, independently trained heads and train-tail calibration; numerical gate is not proof that det_quality is the sole causal mediator'))
    else:
        b2=values(new['dance'],'Y2');b1=values(new['dance'],'B1');b0=new['dance']['B0_s0']['COMBINED_SEQ']['HOTA']
        original=values(old['dance'],'Y2');profiles=[read(RUN/'efficiency'/f'B2_HYBRID_PAFPN_RT_s{s}.json') for s in seeds]
        gates=dict(hota_mean_ge_6040=mean(b2)>=60.4,mean_vs_s27_b2_ge_080=mean(a-b for a,b in zip(b2,original))>=.8,
          mean_vs_b1_ge_150=mean(a-b for a,b in zip(b2,b1))>=1.5,all_seeds_beat_b0_b1=all(a>b and a>b0 for a,b in zip(b2,b1)),fps_ge_17=all(r['fps']>=17 for r in profiles))
        # Protocols contain a shorter ZIP-trigger restatement; use the full named promotion gate.
        write(RUN/'decision.json',dict(at=now(),track1_gates=gates,track1_pass=all(gates.values()),test35_trigger=all(gates.values()),
              b2_hybrid_hota=b2,b1_hybrid_hota=b1,b0_hybrid_hota=b0,deltas_vs_y2=[a-b for a,b in zip(b2,original)],
              deltas_vs_b1=[a-b for a,b in zip(b2,b1)],gpu1_fps=[r['fps'] for r in profiles],track2=read(RUN/'track2_decision.json'),
              independence='same benchmarks previously exposed; no local val tuning; no component-only ORU attribution',next='Complete authorized MOT17 lane if clean input resolved, then Stage E STOP'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['occ','hybrid']);a=p.parse_args();score(a.phase)
