"""S30 bounded continuation: immutable gates, resource guard, automatic B--E then stop."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import traceback
from s30_common import *


def status(stage,**extra):write(RUN/'status.json',dict(stage=stage,at=now(),status='RUNNING',**extra))


def cpu(label,module,*args,scorer=False):
    argv=[str(SCORER if scorer else MOT),str(ROOT/'scripts'/f'{module}.py'),*map(str,args)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(ROOT/'scripts'))
    with (RUN/f'{label}.log').open('xb') as out:subprocess.run(argv,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)


def prepare_memory(stack):
    pre=read(RUN/'preflight.json');bindings={};estimated=0
    for scope in ('sports_train','sports_val'):
        bindings[scope]={}
        for seq in sorted(pre['sequences'][scope]):
            old=read(S24/'external'/scope/'s21/detections'/seq/'summary.json')
            if old['gt_read'] or old['checkpoint_sha256']!=pre['detector_s21']['sha256']:raise RuntimeError('Sports feature sizing source mismatch')
            estimated+=old['boxes']*256*49*2
            fd=os.memfd_create(f's30-{scope}-{seq}',os.MFD_CLOEXEC);stack.callback(os.close,fd)
            bindings[scope][seq]=f'/proc/{os.getpid()}/fd/{fd}'
    available=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    if available<estimated*1.2+128*2**30:raise RuntimeError('Insufficient RAM for exact transient PAFPN caches')
    record=dict(at=now(),bindings=bindings,estimated_roi_bytes=estimated,available_memory_bytes=available,
                reason='Exact float16 ROI features exceed35GiB disk cap; use same anonymous-memory method as S24, no precision/sample change',
                persistence='Exact bytes and SHA checked before release; ROI raw arrays are transient and cannot be recovered after controller exits; images/detector/projection remain reproducible',
                outputs_persistent=['boxes.bin','index.npz','summary.json','weights','curves','metrics','trajectories','SAM2 targets'])
    write(RUN/'sports_feature_memory_lock.json',record)
    return record


def stage_b(g,stack):
    pre=read(RUN/'preflight.json')
    old_rows=[read(p) for p in (S26/'detector_features/train').glob('*/summary.json')]
    feature_rate=sum(r['elapsed_seconds'] for r in old_rows)/sum(r['frames'] for r in old_rows)
    feature_hours=0.
    for scope in ('sports_train','sports_val'):
        loads=[0.]*6
        for m in sorted(pre['sequences'][scope].values(),key=lambda m:-m['frames']):
            i=min(range(6),key=lambda i:(loads[i],i));loads[i]+=m['frames']*feature_rate
        feature_hours+=max(loads)/3600*1.25
    mask_hours=read(RUN/'teacher_mask_audit.json')['projected_mask_stage_b_hours']
    budget=dict(at=now(),mask_hours=mask_hours,feature_hours=feature_hours,total_hours=mask_hours+feature_hours,
                limit_hours=3.,feature_estimate='historical exact S26 same YOLOX-X/PAFPN architecture seconds/frame,25%margin',
                status='PASS' if mask_hours+feature_hours<=3 else 'FAIL')
    write(RUN/'stage_b_budget_gate.json',budget)
    if budget['status']!='PASS':raise RuntimeError('STAGE_B_COMBINED_EXTRACTION_BUDGET_GATE_NOT_MET')
    status('B_OFFLINE_EXTRACTION')
    # Native predeclared topology: all6 cards sharded, one read-only frozen detector per worker.
    memory=prepare_memory(stack)
    jobs=[]
    for scope in ('sports_train','sports_val'):
        names=pre['sequences'][scope]
        jobs.extend((f's30_b_feature_{scope}_gpu{c}_v1',(c,),command('s30_features','--scope',scope,'--sequences',','.join(seqs),'--physical',c),None)
                    for c,seqs in g.distribute(names,weight_fn=lambda s:names[s]['frames']).items())
        g.parallel(jobs);jobs=[]
    # Verify complete finite, GT-free feature caches before GT-based offline target construction.
    total=0
    for scope in ('sports_train','sports_val'):
        for seq,meta in pre['sequences'][scope].items():
            folder=RUN/'sports_features'/scope/seq;rec=read(folder/'summary.json')
            if rec['gt_read'] or rec['frames']!=meta['frames']:raise RuntimeError('Sports feature coverage mismatch')
            for filename,wanted in rec['sha256'].items():
                if sha(folder/filename)!=wanted:raise RuntimeError('Feature SHA mismatch')
            total+=rec['boxes']
    write(RUN/'sports_feature_gate.json',dict(status='PASS',sequences=90,boxes=total,gt_read=False,roi_bytes=total*256*49*2))
    masks=[]
    for scope in ('dance_train','sports_train'):
        masks.extend((scope,seq) for seq in pre['sequences'][scope])
    masks+=list(map(tuple,pre['alignment_val']))
    # Reuse exact A1 Dance masks (already carry exact frozen-detection targets).
    pending=[]
    for scope,seq in masks:
        prior=RUN/'a1_masks'/scope/seq
        if scope=='dance_train' and (prior/'summary.json').exists():
            dest=RUN/'masks'/scope/seq;dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(prior,target_is_directory=True)
        else:pending.append((scope,seq))
    shards=g.distribute(pending,weight_fn=lambda pair:pre['sequences'][pair[0]][pair[1]]['frames'])
    # One worker process per sequence keeps immutable source/launch/failure identity.
    cancel=threading.Event()
    def shard(c,pairs):
        for scope,seq in pairs:
            g.launch(f's30_b_mask_{scope}_{seq}_v1',(c,),command('s30_masks','extract','--physical',c,'--scope',scope,'--sequence',seq,sam=True),cancel_event=cancel)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(shard,c,pairs) for c,pairs in shards.items()]
        for future in futures:future.result()
    for scope,seq in masks:
        rec=read(RUN/'masks'/scope/seq/'summary.json')
        meta=pre['sequences'][scope][seq]
        if rec['frames']!=meta['frames'] or rec['supervised_frames']!=(meta['frames']+1)//2 or rec['peak_vram_gib']>18:
            raise RuntimeError('Full SAM2 mask coverage/memory gate failed')
        if sha(RUN/'masks'/scope/seq/'masks.npz')!=rec['mask_sha256']:raise RuntimeError('SAM2 targets changed')
    write(RUN/'stage_b_gate.json',dict(status='PASS',train_sequences=85,diagnostic_val_sequences=11,feature_sequences=90,
          masks_coverage='100% supervised odd frames',gt_usage='training targets and isolated offline11 diagnostic only',memory=memory))


def stage_c(g):
    status('C_STUDENT_TRAINING_EVALUATION')
    freeze('c_runtime',dict(seeds=[13,37,73],epochs=6,student_inference_sam2=False,only_scientific_variable='Y2 visibility target vs exact SAM2 soft target; B1 no-mask control',
          calibration='STRICT_HIGH_EMIT; train-only reserved tails',checkpoint='fixed final epoch6 only'))
    jobs=[]
    conditions=[('sports',target,s) for target in ('B1','Y2','SAM2') for s in (13,37,73)]
    conditions += [('dance','SAM2',s) for s in (13,37,73)]
    for index,(domain,target,seed) in enumerate(conditions):
        card=GPU[index%6]
        jobs.append((f's30_c_{domain}_{target}_s{seed}_v1',(card,),command('s30_student','fit_eval','--domain',domain,'--target',target,'--seed',seed,'--physical',card),None))
        if len(jobs)==6:g.parallel(jobs);jobs=[]
    if jobs:g.parallel(jobs)
    g.launch('s30_c_sports_controls_v1',(1,),command('s30_student','controls','--physical',1))
    for seed in (13,37,73):g.launch(f's30_c_dance_profile_s{seed}_v1',(1,),command('s30_student','profile','--seed',seed,'--physical',1))
    cpu('c_official','s30_scoring','students',scorer=True)
    cpu('c_decision','s30_scoring','decisions',scorer=True)


def stage_d(g):
    status('D_ALIGNMENT_TEACHER_AND_CONDITIONAL_TEST35')
    freeze('d_runtime',dict(auroc_reference='SAM2 soft cell>=0.50',alignment='all3seeds, pooled cells plus per-sequence metrics; descriptive correlated cells',
          teacher='causal150-frame chunks with previous-frame mask carry; current/earlier detector prompts, no GT, IoU>=.30, new>=.60, maxage30',
          teacher_emission='matched/new frozen detection boxes only; no propagated unmatched boxes',test35='conditional gate only; never upload'))
    g.launch('s30_d_alignment_v1',(1,),command('s30_alignment','--physical',1))
    cpu('d_decision','s30_scoring','decisions',scorer=True)
    pre=read(RUN/'preflight.json');first=min(pre['sequences']['dance_val'])
    # One declared profile doubles as the speed/budget probe, not a checkpoint/threshold search.
    g.launch('s30_d_teacher_profile_v1',(1,),command('s30_teacher','--sequences',first,'--physical',1,'--profile',sam=True))
    rec=read(RUN/'teacher_profile'/f'{first}.json')
    rate=rec['elapsed_seconds']/rec['frames'];sequences=sorted(pre['sequences']['dance_val'])
    projected=sum(m['frames'] for m in pre['sequences']['dance_val'].values())*rate/6/3600*1.15
    if projected>2:sequences=sequences[:10]
    write(RUN/'teacher_scope_lock.json',dict(at=now(),sequences=sequences,full25_projection_hours=projected,
          rule='full25 unless six-card15%margin estimate>2h, then first10; no score inspected',score_seen=False))
    # Reuse the authoritative full first-sequence profile trajectory, no repeated evaluation.
    dest=RUN/'teacher_trackers';dest.mkdir()
    for ext in ('txt','json'):shutil.copyfile(RUN/'teacher_profile'/f'{first}.{ext}',dest/f'{first}.{ext}')
    shards=g.distribute(sequences[1:],weight_fn=lambda s:pre['sequences']['dance_val'][s]['frames'])
    g.parallel([(f's30_d_teacher_gpu{c}_v1',(c,),command('s30_teacher','--sequences',','.join(names),'--physical',c,sam=True),None) for c,names in shards.items()])
    cpu('d_teacher_official','s30_scoring','teacher',scorer=True)
    if read(RUN/'decision.json')['test35_packaging_trigger']:
        g.parallel([(f's30_d_test35_s{s}_v1',(c,),command('s30_test','rollout','--seed',s,'--physical',c),None) for s,c in zip((13,37,73),GPU)])
        cpu('d_test35_package','s30_test','package')
    else:write(RUN/'test35_submissions.json',dict(status='NOT_TRIGGERED',reason='frozen val25/repair gate not met',uploaded=False))


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU-only controller required')
    g=guard();failure=None
    with ExitStack() as stack:
        try:
            while not (RUN/'teacher_mask_audit.json').exists():
                if (RUN/'stage_a_failure_v1.json').exists():raise RuntimeError('Stage A1 failed; no dependent stage allowed')
                g.assert_budget();time.sleep(5)
            audit=read(RUN/'teacher_mask_audit.json')
            if audit['status']!='PASS':raise RuntimeError('A1_TEACHER_MASK_GATE_NOT_MET')
            freeze('b_runtime',dict(mask_audit_sha256=sha(RUN/'teacher_mask_audit.json'),storage='exact float16 anonymous RAM for Sports ROI; persistent compact masks/detection/index/metrics'))
            stage_b(g,stack);stage_c(g);stage_d(g)
        except BaseException as exc:
            failure=dict(at=now(),error=repr(exc),traceback=traceback.format_exc())
            write(RUN/'pipeline_failure_v1.json',failure)
        finally:
            # Report/hash verification occurs while transient ROI descriptors still exist.
            write(RUN/'execution_terminal.json',dict(status='STOPPED_GATE_OR_FAILURE' if failure else 'COMPLETED',at=now(),failure=failure,usage=g.resources(),disk=g.disk_usage(fresh=True),next='Stage E report/audit then stop; no automatic new experiments'))
            cpu('e_report','s30_report')
    write(RUN/'status.json',dict(stage='E_EXPORTED_STOPPED',status='PARTIAL' if failure else 'COMPLETED',at=now(),next='fresh semantic reviews and research-side handoff; no additional GPU work'))


if __name__=='__main__':main()
