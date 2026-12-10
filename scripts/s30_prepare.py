"""Verify S30 frozen dependencies without modifying predecessor assets/environments."""
import os
from pathlib import Path
import subprocess
from s30_common import *


def prepare():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise RuntimeError('CPU-only preparation required')
    import s27_prepare
    inventory, references = s27_prepare.verify_references()
    caches = s27_prepare.verify_caches(inventory)
    old = read(S24/'source_audit.json')
    detector = old['detector']['s21']
    if sha(detector['path']) != detector['sha256']: raise RuntimeError('Frozen S21 detector changed')
    source_report = ROOT/'reports/feasibility/s24_recal_test35_and_sportsmot_20261208'
    index = {r['path']:r['sha256'] for r in read(source_report/'artifacts.json')['files'] if r['location']=='server'}
    if sha(S24/'source_audit.json') != index[str(S24/'source_audit.json')]: raise RuntimeError('S24 detector lineage anchor changed')
    sports = read(S24/'acquisition/sportsmot/result.json')
    if sports['status'] != 'AVAILABLE': raise RuntimeError('SportsMOT unavailable')
    sequences = {'dance_train':inventory['sequences']['train'], 'dance_val':inventory['sequences']['val'], **sports['sequences']}
    for scope, videos in sequences.items():
        for seq, meta in videos.items():
            for filename, key in (('gt/gt.txt','gt_sha256'),('seqinfo.ini','seqinfo_sha256')):
                if sha(Path(meta['path'])/filename) != meta[key]: raise RuntimeError(f'Input changed: {scope}/{seq}/{filename}')
            meta.setdefault('digits',8)
        print('Verified scope',scope,len(videos),flush=True)
    for a,b in (('dance_train','dance_val'),('sports_train','sports_val')):
        if set(sequences[a]) & set(sequences[b]): raise RuntimeError('Train/val overlap')
    diagnostics = [('dance_train',s) for s in sorted(sequences['dance_train'])[:2]]
    diagnostics += [('sports_train',next(s for s,m in sorted(sequences['sports_train'].items()) if m['sport']==sport))
                    for sport in ('basketball','football','volleyball')]
    heldout = [('dance_val',s) for s in sorted(sequences['dance_val'])[:5]]
    heldout += [('sports_val',s) for sport in ('basketball','football','volleyball')
                for s in [s for s,m in sorted(sequences['sports_val'].items()) if m['sport']==sport][:2]]
    baselines = {}
    # Verify exact fitted S27 native PAFPN checkpoints and calibration lineage, all three seeds.
    for seed in (13,37,73):
        for arm in ('B1_PAFPN_RT','B2_PAFPN_RT'):
            root = S26 if seed==13 else S27/'conditions'/f'seed{seed}'
            fit = read(root/'pair_fit'/arm/'summary.json')
            cal = read(root/'calibration'/arm/'summary.json')
            if sha(fit['checkpoint']) != fit['checkpoint_sha256'] or fit['checkpoint_sha256'] != cal['checkpoint_sha256']:
                raise RuntimeError('S27 reused checkpoint/calibration changed')
            baselines[f'{arm}_s{seed}'] = dict(fit=fit,calibration=cal)
    record = dict(status='PASS',at=now(),sequences=sequences,diagnostic_train=diagnostics,alignment_val=heldout,
                  detector_s21=detector,detector_s26=references['detector'],projection=inventory['pafpn_proj'],
                  caches_verified=caches,baselines=baselines,references=references,
                  sports_provenance='CROSS_TRACKING_DETECTOR_TRANSFER',test35_gt_read=False,
                  sam2_commit=subprocess.check_output(['git','-C',str(SAM_REPO),'rev-parse','HEAD'],text=True).strip(),
                  sam2_weight=dict(path=str(WEIGHT),sha256=sha(WEIGHT)))
    write(RUN/'preflight.json',record)
    print('S30 frozen input and PAFPN baseline verification PASS',flush=True)


if __name__=='__main__': prepare()
