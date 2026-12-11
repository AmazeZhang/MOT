"""MOT17 lane orchestration; never substitutes a detector without scientific authorization."""
import argparse
import configparser
import csv
import math
from pathlib import Path
import os
import subprocess
import time
from s31_common import *


def split_data(available,detector):
    sequences={'train':{},'val':{}}
    for seq,meta in sorted(available['sequences'].items()):
        source=Path(meta['path']);n=meta['frames'];mid=n//2
        for split,first,last in (('train',1,mid),('val',mid+1,n)):
            dest=RUN/'mot17_split'/split/seq;(dest/'img1').mkdir(parents=True,exist_ok=False)
            for f in range(first,last+1):(dest/'img1'/f'{f-first+1:06d}.jpg').symlink_to(source/'img1'/f'{f:06d}.jpg')
            conf=configparser.ConfigParser();conf.read(source/'seqinfo.ini');conf['Sequence']['seqLength']=str(last-first+1);conf['Sequence']['imDir']='img1'
            with (dest/'seqinfo.ini').open('w') as stream:conf.write(stream)
            (dest/'gt').mkdir()
            with (source/'gt/gt.txt').open() as inp,(dest/'gt/gt.txt').open('w') as out:
                for row in csv.reader(inp):
                    f=int(row[0])
                    if first<=f<=last:row[0]=str(f-first+1);out.write(','.join(row)+'\n')
            sequences[split][seq]=dict(path=str(dest),frames=last-first+1,width=meta['width'],height=meta['height'],digits=6,
                gt_sha256=sha(dest/'gt/gt.txt'),seqinfo_sha256=sha(dest/'seqinfo.ini'),source_sequence=str(source),source_frames=[first,last])
    write(RUN/'mot17_runtime_lock.json',dict(at=now(),detector=detector,sequences=sequences,
        protocol='first floor(N/2) train, remaining val; remap eachhalf to1',calibration='last15percent of every train-half sequence',
        source_caveats=['Detector half-train provenance is documented by official model zoo, not a cryptographically attested image manifest.',
            'Dance pretrained association heads learned on Dance features from S26 detector with full-MOT17 pretraining; historical upstream exposure is disclosed.',
            'Transfer lane reuses Dance head weights but calibrates on MOT17 train-tail GT; this is calibrated transfer, not zero-label transfer.']))
    return sequences


def execute():
    g=guard()
    while not (RUN/'mot17_resolution.json').exists():
        if (RUN/'mot17_availability.json').exists() and read(RUN/'mot17_availability.json')['status']=='BLOCKED_UNAVAILABLE_MOT17':
            write(RUN/'mot17_lane.json',dict(status='BLOCKED_UNAVAILABLE_MOT17',at=now(),stage_d_skipped=True));return
        g.assert_budget()
        write(RUN/'status.json',dict(stage='D_WAITING_MOT17_SCIENTIFIC_INPUT_CHOICE',status='WAITING_USER',at=now(),independent_tracks='completed'))
        time.sleep(15)
    resolution=read(RUN/'mot17_resolution.json')
    if resolution['decision']=='SKIP_PROVENANCE':
        write(RUN/'mot17_lane.json',dict(status='SKIPPED_PROVENANCE_BY_USER',at=now(),reason=resolution,gt_overlap_claim=False));return
    if resolution['decision']!='APPROVED_ABLATION':raise RuntimeError('Unknown MOT17 scientific input resolution')
    while not (RUN/'mot17_availability.json').exists() or read(RUN/'mot17_availability.json')['status'] in ('ACQUISITION_RESUMING','ACQUISITION_RUNNING'):g.assert_budget();time.sleep(10)
    available=read(RUN/'mot17_availability.json')
    if available['status']=='BLOCKED_UNAVAILABLE_MOT17':write(RUN/'mot17_lane.json',available);return
    result_path=RUN/'acquisition/ablation_candidate/result.json'
    while not result_path.exists():g.assert_budget();time.sleep(10)
    candidate=read(result_path)
    coco=False
    if candidate['status']!='DOWNLOADED':
        candidate=resolution['fallback'];coco=True
        if sha(candidate['path'])!=candidate['sha256']:raise RuntimeError('Authorized COCO fallback checksum differs')
    elif candidate['sha256']!=resolution['primary']['sha256'] or sha(candidate['path'])!=candidate['sha256']:raise RuntimeError('Approved ablation checksum changed')
    # CPU strict-load verification against unchanged person YOLOX-X architecture before GPU use.
    import torch
    from s26_assets import experiment
    exp=experiment()
    if coco:exp.num_classes=80
    model=exp.get_model();model.load_state_dict(torch.load(candidate['path'],map_location='cpu',weights_only=True)['model'],strict=True);del model
    detector=dict(path=candidate['path'],sha256=candidate['sha256'],official_model='COCO_ONLY_ZERO_MOT17_DETECTOR' if coco else 'ByteTrack_ablation',num_classes=80 if coco else 1,person_class=0,authorized_resolution=resolution)
    sequences=split_data(available,detector)
    freeze('d_mot17_runtime',dict(detector=detector,half_split='floor_N/2',train_tail=.15,
          transfer='frozen Dance heads, train-tail-calibrated on MOT17; no head optimizer',indomain='6epochs B1/B2 seeds13,37,73; same weights evaluated plain and Hybrid',
          matrix_resolution='include B1Hybrid transfer as requested in task text; scientific controls unchanged',val_tuning=False))
    for split in ('train','val'):
        meta=sequences[split]
        g.parallel([(f's31_d_features_{split}_gpu{c}_v1',(c,),command('s31_mot17_worker','extract','--split',split,'--sequences',','.join(names),'--physical',c),None)
             for c,names in g.distribute(meta,weight_fn=lambda s:meta[s]['frames']).items()])
    for lane in ('transfer','indomain'):
        g.parallel([(f's31_d_{lane}_{target}_s{seed}_v1',(c,),command('s31_mot17_worker','head','--lane',lane,'--target',target,'--seed',seed,'--physical',c),None)
             for (target,seed),c in zip([(t,s) for t in ('B1','Y2') for s in (13,37,73)],GPU)])
    g.launch('s31_d_controls_v1',(1,),command('s31_mot17_worker','controls','--physical',1))
    from s31_pipeline import cpu
    cpu('d_mot17_official','s31_mot17','score',scorer=True)
    write(RUN/'mot17_lane.json',dict(status='COMPLETED',at=now(),sequences=7,lanes=['calibrated_transfer','indomain'],detector=detector))


def score():
    import statistics
    from run_s15_motip import evaluate_trackers
    lock=read(RUN/'mot17_runtime_lock.json');names=sorted(lock['sequences']['val']);root=RUN/'score_inputs/mot17';root.mkdir(parents=True,exist_ok=False);identities={};receipts={}
    for lane in ('transfer','indomain'):
        for target in ('B1','Y2'):
            arm='B1_PAFPN_RT' if target=='B1' else 'B2_PAFPN_RT'
            for seed in (13,37,73):
                for mode in ('plain','hybrid'):
                    name=f'{lane}_{target}_{mode}_s{seed}';source=RUN/'mot17_heads'/lane/target/f'seed{seed}'/mode;rec=read(source/'receipt.json')
                    if rec['gt_read'] or set(rec['sequences'])!=set(names):raise RuntimeError('MOT17 rollout/GT scope differs')
                    folder=source/'val_trackers'/arm
                    for seq,row in rec['sequences'].items():
                        if sha(folder/f'{seq}.txt')!=row['sha256']:raise RuntimeError('MOT17 trajectory hash changed')
                    (root/name).symlink_to(folder,target_is_directory=True);receipts[name]=rec
                    identities[name]=dict(lane=lane,condition=('B1' if target=='B1' else 'B2')+('_HYBRID_PAFPN_RT' if mode=='hybrid' else '_PAFPN_RT'),seed=seed)
    for condition in ('B0_OCSORT_USEBYTE','B0_HYBRID_MOTION'):
        folder=RUN/'mot17_controls'/condition;rec=read(folder/'receipt.json');(root/condition).symlink_to(folder,target_is_directory=True);identities[condition]=dict(lane='shared_control',condition=condition,seed=0);receipts[condition]=rec
    scores=evaluate_trackers(root,sorted(identities),names,RUN/'official/mot17',data_root=RUN/'mot17_split/val')
    write(RUN/'official/mot17/bundle.json',dict(scores=scores,identities=identities,receipts=receipts,sequences=names,frames=sum(r['frames'] for r in lock['sequences']['val'].values()),provenance=lock))
    comparisons={}
    for lane in ('transfer','indomain'):
        for mode in ('plain','hybrid'):
            delta={metric:[scores[f'{lane}_Y2_{mode}_s{s}']['COMBINED_SEQ'][metric]-scores[f'{lane}_B1_{mode}_s{s}']['COMBINED_SEQ'][metric] for s in (13,37,73)] for metric in ('HOTA','AssA','IDF1','IDSW')}
            comparisons[lane+'/'+mode]=dict(deltas=delta,mean_deltas={k:statistics.mean(v) for k,v in delta.items()},all3_hota_positive=all(v>0 for v in delta['HOTA']),mean_hota_positive=statistics.mean(delta['HOTA'])>0)
    decision=read(RUN/'decision.json');decision['track3']=dict(status='COMPLETED',detector=lock['detector'],comparisons=comparisons,
        primary='indomain/plain',primary_positive_gate=comparisons['indomain/plain']['mean_hota_positive'],
        scope='7FRCNN half-val; documentary current detector pretraining and explicit historical transfer lineage; not a full MOT17 benchmark submission')
    write(RUN/'decision.json',decision)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['execute','score']);a=p.parse_args()
    if a.action=='execute':execute()
    else:score()
