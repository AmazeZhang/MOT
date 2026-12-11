"""S31 bounded automatic continuation, frozen gates, no submissions or Git writes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
import subprocess
import time
import traceback
from s31_common import *


def status(stage):write(RUN/'status.json',dict(stage=stage,status='RUNNING',at=now()))
def cpu(label,module,*args,scorer=False):
    with (RUN/f'{label}.log').open('xb') as out:
        subprocess.run(command(module,*args,scorer=scorer),cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=f'{ROOT / "scripts"}:{S26 / "python_deps"}',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=out,stderr=subprocess.STDOUT,check=True)


def memory(stack):
    pre=read(RUN/'preflight.json');bindings={};total=0
    for scope in ('sports_train','sports_val'):
        bindings[scope]={}
        for seq in sorted(pre['sequences'][scope]):
            old=read(S30/'sports_features'/scope/seq/'summary.json');total+=old['boxes']*256*49*2
            fd=os.memfd_create(f's31-{scope}-{seq}',os.MFD_CLOEXEC);stack.callback(os.close,fd);bindings[scope][seq]=f'/proc/{os.getpid()}/fd/{fd}'
    available=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    if available<total*1.2+128*2**30:raise RuntimeError('S31 RAM cache budget insufficient')
    write(RUN/'sports_feature_memory_lock.json',dict(at=now(),bindings=bindings,estimated_bytes=total,available_bytes=available,precision='exact float16, hash-equal S30v2',lifetime='ROI RAM released at controller exit; detection/index/receipt persist'))


def stage_b(g,stack):
    pre=read(RUN/'preflight.json');status('B_TRACK2_FEATURES_AND_TRAINING');memory(stack)
    def targets(pair):
        from s31_occ import build
        scope,seq=pair;old=RUN/'a_occ_audit'/scope/seq
        if old.exists():
            dest=RUN/'occ_targets'/scope/seq;dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(old,target_is_directory=True)
        else:build(scope,seq)
    pairs=[(scope,seq) for scope in ('dance_train','sports_train') for seq in sorted(pre['sequences'][scope])]
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(targets,pairs))
    freeze('b_training_runtime',dict(target='1-max(otherSAM2exclusive28x28 crop area fraction)',seeds=[13,37,73],epochs=6,loss_recipe='exact S26/S27/S30v2',checkpoint='fixed final epoch6',sam2_calls=0,detector_training=0))
    for scope in ('sports_train','sports_val'):
        names=pre['sequences'][scope];shards=g.distribute(names,weight_fn=lambda s:names[s]['frames'])
        g.parallel([(f's31_b_features_{scope}_gpu{c}_v1',(c,),command('s31_features','--scope',scope,'--sequences',','.join(v),'--physical',c),None) for c,v in shards.items()])
    g.parallel([(f's31_b_{domain}_OCC_s{s}_v1',(c,),command('s31_runtime','--domain',domain,'--seed',s,'--physical',c),None)
                for (domain,s),c in zip([(d,s) for d in ('sports','dance') for s in (13,37,73)],GPU)])
    cpu('b_official','s31_scoring','occ',scorer=True)


def stage_c(g):
    status('C_TRACK1_HYBRID_CALIBRATION_EVALUATION')
    freeze('c_hybrid_runtime',dict(calibration='exact S24/S27 penalized train-tail grid with STRICT_HIGH_EMIT',heads='frozen S27 Dance and S30v2 Sports',conditional_occ='3-seed mean HOTA above Y2 in either domain triggers both-domain HybridOCC',stop='one route only, no val tuning'))
    jobs=[(d,t,s) for d in ('dance','sports') for t,s in [('B0',0)]+[(t,s) for t in ('B1','Y2') for s in (13,37,73)]]
    if read(RUN/'track2_decision.json')['hybrid_occ_trigger']:jobs += [(d,'OCC',s) for d in ('dance','sports') for s in (13,37,73)]
    for start in range(0,len(jobs),6):
        g.parallel([(f's31_c_{d}_{t}_s{s}_v1',(c,),command('s31_track','run','--domain',d,'--target',t,'--seed',s,'--physical',c),None) for (d,t,s),c in zip(jobs[start:start+6],GPU)])
    for target,seed in [('B0',0)]+[('Y2',s) for s in (13,37,73)]:
        g.launch(f's31_c_profile_{target}_s{seed}_v1',(1,),command('s31_track','profile','--target',target,'--seed',seed,'--physical',1))
    cpu('c_official','s31_scoring','hybrid',scorer=True)
    if read(RUN/'decision.json')['test35_trigger']:
        package_jobs=[('B0',0),('B1',73)]+[('Y2',s) for s in (13,37,73)]
        if read(RUN/'track2_decision.json')['hybrid_occ_trigger']:package_jobs.append(('OCC',73))
        g.parallel([(f's31_c_test_{t}_s{s}_v1',(c,),command('s31_test','rollout','--target',t,'--seed',s,'--physical',c),None) for (t,s),c in zip(package_jobs,GPU)])
        cpu('c_test_package','s31_test','package')
    else:write(RUN/'test35_submissions.json',dict(status='NOT_TRIGGERED',reason='frozen realtime Hybrid gate not met',uploaded=False))


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU controller required')
    g=guard();failure=None
    with ExitStack() as stack:
        try:
            if read(RUN/'stage_a_gate.json')['status']!='PASS':raise RuntimeError('S31 Stage A failed')
            stage_b(g,stack);stage_c(g)
            status('D_MOT17_GENERALIZATION')
            # Only a recorded scientific-input resolution can enable the third benchmark.
            cpu('d_mot17','s31_mot17','execute')
        except BaseException as exc:
            failure=dict(at=now(),error=repr(exc),traceback=traceback.format_exc());write(RUN/'pipeline_failure_v1.json',failure)
        finally:
            write(RUN/'execution_terminal.json',dict(status='COMPLETED' if failure is None else 'STOPPED_PARTIAL',at=now(),failure=failure,usage=g.resources(),disk=g.disk_usage(fresh=True)))
            cpu('e_report','s31_report')
    write(RUN/'status.json',dict(stage='E_EXPORTED_STOPPED',status='PARTIAL' if failure else 'COMPLETED',at=now(),next='fresh semantic reviews, research-side reconciliation; no more experiments'))


if __name__=='__main__':main()
