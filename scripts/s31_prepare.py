"""Read-only S26/S27/S30v2 lineage and input lock for S31."""
import os
from pathlib import Path
from s31_common import *


def prepare():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU preparation required')
    import s27_prepare
    inventory,refs=s27_prepare.verify_references();caches=s27_prepare.verify_caches(inventory)
    report=ROOT/'reports/feasibility'/S30.name
    index={r['path']:r['sha256'] for r in read(report/'artifacts.json')['files'] if r['location']=='server'}
    pre=read(S30/'preflight.json')
    terminal=read(S30/'execution_terminal.json')
    if terminal['status']!='COMPLETED':raise RuntimeError('S30v2 predecessor not completed')
    verified={}
    for path in (S30/'preflight.json',S30/'official/dance/bundle.json',S30/'official/sports/bundle.json',S30/'decision.json'):
        digest=sha(path)
        if str(path) in index and digest!=index[str(path)]:raise RuntimeError('S30v2 provenance anchor differs')
        verified[str(path)]=digest
    if sha(pre['detector_s21']['path'])!=pre['detector_s21']['sha256']:raise RuntimeError('S21 weight differs')
    if sha(pre['projection']['path'])!=pre['projection']['sha256']:raise RuntimeError('Frozen projection differs')
    baselines={}
    for domain in ('dance','sports'):
        for target in ('B1','Y2','SAM2'):
            arm='B1_PAFPN_RT' if target=='B1' else 'B2_PAFPN_RT'
            for seed in (13,37,73):
                if domain=='dance' and target in ('B1','Y2'):
                    root=S26 if seed==13 else S27/'conditions'/f'seed{seed}'
                else:root=S30/'students'/domain/target/f'seed{seed}'
                fit=read(root/'pair_fit'/arm/'summary.json');cal=read(root/'calibration'/arm/'summary.json')
                if sha(fit['checkpoint'])!=fit['checkpoint_sha256'] or cal['checkpoint_sha256']!=fit['checkpoint_sha256']:raise RuntimeError('Frozen student/calibration mismatch')
                baselines[f'{domain}_{target}_s{seed}']=dict(fit=fit,calibration=cal,root=str(root))
    masks={}
    for scope in ('dance_train','sports_train'):
        masks[scope]={}
        for seq,meta in sorted(pre['sequences'][scope].items()):
            folder=S30/'masks'/scope/seq;rec=read(folder/'summary.json')
            if sha(folder/'masks.npz')!=rec['mask_sha256']:raise RuntimeError('Archived mask checksum differs')
            if sha(Path(meta['path'])/'gt/gt.txt')!=meta['gt_sha256']:raise RuntimeError('TrainGT changed')
            masks[scope][seq]=dict(source=str(folder/'masks.npz'),sha256=rec['mask_sha256'],objects=rec['objects'])
        print('Frozen mask coverage verified',scope,len(masks[scope]),flush=True)
    output=dict(pre,at=now(),status='PASS',protocol_id=ID,predecessor_references=verified,reused_weights=baselines,
          archived_masks=masks,s26_references=refs,s26_cache_checks=caches,
          no_sam2_extraction=True,no_detector_training=True,
          provenance_notes=['SAM2 masks are archived model pseudo-labels, not human pixel GT.',
             'S27 PolicyTracker already uses OC-SORT KalmanFilterNew ORU through missing-observation update(None); ORU is shared, not a newly absent baseline component.',
             'MOT17 detector provenance conflict is isolated pending a versioned resolution; do not use full-train test detector as clean half-val.'])
    write(RUN/'preflight.json',output)
    print('S31 immutable dependencies PASS',flush=True)


if __name__=='__main__':prepare()
