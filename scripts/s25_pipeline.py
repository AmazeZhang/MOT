#!/usr/bin/env python3
"""Continue S25 through its frozen detector and association promotion gates."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import time

from s25_assets import DEIM, PROTOCOL, ROOT, RUN, SPEC, git, read, sha, write
from s25_guard import GPU, SCORER, assert_budget, command, cpu, launch, now, resources


DETECTOR_EPOCHS = 12
FIT_BATCH = 4
FIT_STEPS = (41796 // len(GPU) + FIT_BATCH - 1) // FIT_BATCH
SMOKE = 's25_stage_a_detector100_v2'
ASSOCIATION = 's25_stage_a_association_v1'


def wait_pass(run_id):
    path = RUN / 'guards' / run_id / 'result.json'
    while not path.is_file():
        assert_budget()
        time.sleep(5)
    result = read(path)
    if result['status'] != 'COMPLETED':
        raise RuntimeError(f'{run_id} did not pass: {result["reason"]}')
    return result


def source_lock(modules,label):
    sources={}
    for module in modules:
        name=f'scripts/{module}.py'
        target=RUN/'sources'/label/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
        sources[name]=sha(target)
    return sources


def runtime_lock():
    smoke=wait_pass(SMOKE)
    association=wait_pass(ASSOCIATION)
    tested=read(RUN/'stage_a_association.json')
    summaries=[read(RUN/'detector_training'/SMOKE/f'rank{rank}_summary.json') for rank in range(6)]
    if any(s['steps']!=100 or s['physical']!=gpu for s,gpu in zip(summaries,GPU)) or tested['parameter_gap']>.05:
        raise RuntimeError('S25 smoke rank coverage or association capacity differed')
    projected=resources()
    detector_training_h=max(s['elapsed_seconds'] for s in summaries)/100*DETECTOR_EPOCHS*FIT_STEPS*1.4/3600
    projected.update(detector_training_wall_h=detector_training_h, detector_training_gpu_h=6*detector_training_h)
    if (projected['wall_hours']+detector_training_h+1 > SPEC['budgets']['hard_stop_wall_hours'] or
        projected['gpu_hours']+6*detector_training_h+4 > SPEC['budgets']['hard_stop_gpu_hours']):
        raise RuntimeError(f'minimum detector run would exceed the frozen resource cap: {projected}')
    source=source_lock(('s25_backup','s25_assets','s25_guard','s25_detector','s25_association','s25_scoring','s25_pipeline'),'a_b')
    upstream=read(RUN/'upstream_receipt.json')
    motip=Path(SPEC['upstream']['motip_local_checkout'])
    if git(DEIM,'rev-parse','HEAD')!=upstream['checkout_commit'] or git(DEIM,'status','--porcelain','-uno'):
        raise RuntimeError('official DEIM checkout changed before the runtime lock')
    lock=dict(status='PASS',locked_at=now(),protocol_sha256=sha(PROTOCOL),head=git(ROOT,'rev-parse','HEAD'),
        sources=source,deim=upstream['checkout_commit'],motip_commit=git(motip,'rev-parse','HEAD'),
        motip_id_decoder_sha256=sha(motip/'models/motip/id_decoder.py'),trackeval_tree=git(motip,'rev-parse','HEAD:TrackEval'),
        input_inventory=sha(RUN/'input_inventory.json'),coco_training_json=sha(RUN/'train40_coco.json'),
        weight_sha256=upstream['checkpoint_sha256'],detector_smoke=smoke,association_smoke=association,
        association_precheck=tested,train_40_only=True,physical_gpus=GPU,seed=13,objective='upstream DEIM criterion',
        detector_epochs=DETECTOR_EPOCHS,detector_fit_batch=FIT_BATCH*6,detector_steps_per_epoch=FIT_STEPS,
        detector_ckpt_rule='fixed final EMA, irrespective of val25, maximum prescribed DetA gate only sets shared detector cutoff',
        runtime_budget_projection=projected,dependencies={name:version(name) for name in (
            'torch','torchvision','faster-coco-eval','calflops','transformers','accelerate','einops','pyarrow')})
    write(RUN/'runtime_lock.json',lock)
    print('Stage A accepted',projected,flush=True)
    return lock


def verify_locked(lock):
    for name,digest in lock['sources'].items():
        if sha(ROOT/name)!=digest or sha(RUN/'sources/a_b'/name)!=digest:
            raise RuntimeError(f'locked S25 source changed: {name}')
    if sha(RUN/'input_inventory.json')!=lock['input_inventory'] or sha(RUN/'train40_coco.json')!=lock['coco_training_json']:
        raise RuntimeError('S25 locked train40 inputs changed')


def extraction(scope, record, module, payload):
    ordered=sorted(record,key=lambda name:(-record[name]['frames'],name))
    groups={gpu:[] for gpu in GPU}
    assigned=dict.fromkeys(GPU,0)
    for seq in ordered:
        chosen=min(assigned,key=assigned.get)
        groups[chosen].append(seq)
        assigned[chosen]+=record[seq]['frames']
    write(RUN/f'{scope}_shards.json',dict(shards=groups,weights=assigned))
    with ThreadPoolExecutor(max_workers=len(GPU)) as pool:
        futures=[pool.submit(launch,f's25_{scope}_g{gpu}_v1',(gpu,),command(module,*payload(gpu,seqs)))
                 for gpu,seqs in groups.items()]
        for future in futures:
            future.result()


def stage_b(lock):
    verify_locked(lock)
    run='s25_stage_b_v1'
    launch(run,GPU,command('s25_detector','train',run,'--epochs',DETECTOR_EPOCHS,ddp=6))
    details=read(RUN/'input_inventory.json')['sequences']['val']
    extraction('stage_b_detect',details,'s25_detector',lambda gpu,names:('detect',gpu,'cache',*names))
    launch('s25_stage_b_profile_gpu1_v1',(1,),command('s25_detector','detect',1,'profile','dancetrack0004'))
    cpu('stage_b_detector_cpu',command('s25_scoring','detector',python=SCORER))
    cpu('stage_b_motion_rollout_cpu',command('s25_scoring','native'))
    cpu('stage_b_motion_official_cpu',command('s25_scoring','motion',python=SCORER))
    gate=read(RUN/'stage_b_detector_gate.json')
    print('Stage B decision',gate['status'],'val25 DetA',gate['deta'],flush=True)
    return gate


def execute():
    with (RUN/'.pipeline.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/'terminal.json').exists() or (RUN/'runtime_lock.json').exists():
            raise RuntimeError('the main S25 execution attempt has already been registered')
        state='FAILED'
        stage='A'
        failure=None
        try:
            lock=runtime_lock()
            stage='B'
            outcome=stage_b(lock)
            if outcome['status']=='DETECTOR_GATE_NOT_MET':
                state='DETECTOR_GATE_NOT_MET'
            else:
                stage='C'
                from s25_stage_c import stage_c
                stage_c(lock)
                stage='D'
                cpu('stage_d_gate_cpu',command('s25_scoring','gate',python=SCORER))
                state=read(RUN/'stage_d_gate.json')['status']
        except Exception as exc:
            failure=str(exc)
            print('S25 stopped',stage,failure,flush=True)
        write(RUN/'terminal.json',dict(status=state,completed_scope=stage,stop_after='E',ended_at=now(),
            failure=failure,resources=resources()))
        cpu('stage_e_report',command('s25_report',python=SCORER))
        if failure:
            raise RuntimeError(failure)


if __name__=='__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('S25 controller starts CUDA disabled')
    execute()
