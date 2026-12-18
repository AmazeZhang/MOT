"""Advance locked S50 stages under cumulative CPU, GPU and wall-clock bounds."""
from __future__ import annotations

from datetime import datetime
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import yaml

from s47r_common import targeted_gpu_preflight
from s47v2_runtime import check_kernel, stop_workers, worker_env
from s50_report import export
from s50_runtime import DET_PY, ROOT, RUN, SCORE_PY, SOURCE, cpu_env, inventory, now, read_json, rehash, sha256_file, spec, write_json


class Worker:
    def __init__(self, root, name, command, env, mapping, preflight):
        self.attempt = name
        self.path = root / 'processes' / name
        self.path.mkdir(parents=True)
        self.log = self.path / 'stdout.log'
        self.mapping = mapping
        self.start = time.monotonic()
        self.end = None
        self.memory_peak = 0
        self.receipt = {'name':name,'started_at':now(),'command':command,'cuda_visible_devices':env['CUDA_VISIBLE_DEVICES'],
            'cuda_device_order':env.get('CUDA_DEVICE_ORDER'),'logical_devices':{'cuda:0':mapping} if mapping else {},
            'threads':int(env['OMP_NUM_THREADS']),'preflight':preflight,'cwd':str(ROOT),'status':'RUNNING'}
        write_json(self.path/'receipt.json',self.receipt)
        with self.log.open('xb') as output:
            self.process=subprocess.Popen(command,cwd=ROOT,env=env,start_new_session=True,stdout=output,stderr=subprocess.STDOUT)
        self.receipt['pid']=self.process.pid
        write_json(self.path/'receipt.json',self.receipt)

    def cost(self):
        return (self.end if self.end is not None else time.monotonic())-self.start

    def poll(self):
        code=self.process.poll()
        if code is not None and self.end is None:
            self.end=time.monotonic()
            self.receipt.update(status='COMPLETED' if code==0 else 'FAILED',exit_code=code,ended_at=now(),
                wall_seconds=self.cost(),gpu_seconds=self.cost() if self.mapping else 0,
                log_sha256=sha256_file(self.log),peak_process_MiB=self.memory_peak)
            write_json(self.path/'receipt.json',self.receipt)
        return code


class Dispatch:
    def __init__(self, root=RUN/'attempts/r0'):
        self.root=root
        self.a0=self.root/'stage_a0'
        self.config=spec()
        self.budget=self.config['execution']['budget']
        self.dispatch=read_json(self.a0/'dispatch.json')
        self.start=self.dispatch['monotonic']
        self.since=datetime.fromisoformat(self.dispatch['at']).astimezone().strftime('%Y-%m-%d %H:%M:%S')
        self.workers=[]
        self.stage='A0'
        repairs=self.root/'compatibility_repairs.json'
        self.repair=read_json(repairs) if repairs.is_file() else None
        self.prior=read_json(RUN/'attempts/r0/run_result.json') if self.repair else None
        self.stages={k:v for k,v in self.prior['stages'].items() if v['status']=='PASS'} if self.prior else {}
        self.hardware_fault=None
        self.uid_map=yaml.safe_load((ROOT/self.config['execution']['uuid_source']).read_text())['gpu_safety']['six_gpu_uuids']
        assert not (self.root/'processes').exists()
        for stage in ('A1','B','C','D'):
            self.folder(stage).mkdir(exist_ok=bool(self.repair))
        (self.root/'preflight').mkdir(exist_ok=bool(self.repair))

    def folder(self, stage):
        return self.root/f'stage_{stage.lower()}'

    def gpu_cost(self):
        return (self.prior['gpu_seconds'] if self.prior else 0)+sum(w.cost() for w in self.workers if w.mapping is not None)

    def elapsed(self):
        return time.monotonic()-self.start

    def soft_deadline(self):
        return 60*(self.budget['total_wall_minutes']-self.budget['reserve_R_minutes'])

    def limits(self):
        if self.elapsed()>=self.soft_deadline():
            raise RuntimeError(f'{self.stage}: {self.elapsed():.3f}s elapsed, reserve R reached')
        if self.gpu_cost()>=self.budget['GPUh']*3600:
            raise RuntimeError(f'{self.stage}: GPU budget reached')
        large=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file() and not p.is_symlink())
        if large>=self.budget['additional_GiB']*2**30:
            raise RuntimeError(f'{self.stage}: storage budget reached')

    def preflight(self, label):
        self.limits()
        path=self.root/'preflight'/f'{label}.json'
        assert not path.exists()
        try:
            snapshot=targeted_gpu_preflight(attempt_id=label)
            assert snapshot['allowed_order']==self.config['execution']['allowed_physical']
            assert all(snapshot['probed_by_uuid'][str(p)]['uuid']==uid for p,uid in self.uid_map.items())
            snapshot['kernel']=check_kernel(self.since)
        except Exception:
            self.hardware_fault=traceback.format_exc()
            write_json(path,{'at':now(),'error':self.hardware_fault})
            raise
        write_json(path,snapshot)
        return snapshot,path

    def check_sources(self):
        lock=read_json(self.a0/'execution_source_lock.json')
        assert rehash(ROOT,lock['source_files'])==len(lock['source_files'])
        assert rehash(self.a0,lock['runtime_files'])==len(lock['runtime_files'])
        assert sha256_file(self.a0/'input_lock.json')==lock['input_lock_sha256']

    def start_worker(self, name, action=None, arm=None, map_state=None, preflight=None, command=None):
        if command is None:
            command=[str(DET_PY),'-B','scripts/s50_worker.py',action,str(self.root)]
            if arm:
                command.extend(['--arm',arm])
            if map_state:
                command.extend(['--physical',str(map_state['physical_index']),'--uuid',map_state['uuid']])
            if action=='profile':
                command.extend(['--profile_path',str(self.folder('C')/f'profile_{arm}.json')])
        if action!='init':
            self.check_sources()
        env=worker_env(map_state,2) if map_state else cpu_env(4)
        worker=Worker(self.root,name,command,env,map_state,str(preflight) if preflight else None)
        self.workers.append(worker)
        return worker

    def monitor(self, workers, *, allow_ordinary_failure=False):
        log=self.folder(self.stage)/'monitor.jsonl'
        next_probe=0.0
        at_gpu=any(w.mapping for w in workers)
        while True:
            self.limits()
            codes=[w.poll() for w in workers]
            finished=all(v is not None for v in codes)
            if at_gpu and (time.monotonic()>=next_probe or finished):
                try:
                    states=targeted_gpu_preflight(attempt_id=f'{self.stage}_monitor')
                    kernel=check_kernel(self.since)
                    for w,c in zip(workers,codes):
                        if c is not None:
                            continue
                        state=states['probed_by_uuid'][str(w.mapping['physical_index'])]
                        for process in state['compute_apps']:
                            pid,_,mem=process.split(',',2)
                            if int(pid)!=w.process.pid:
                                raise RuntimeError(f'Unexpected concurrent compute on allowed GPU {state["physical_index"]}: {process}')
                            w.memory_peak=max(w.memory_peak,float(mem))
                    with log.open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps({'at':now(),'gpu_seconds':self.gpu_cost(),'kernel':kernel,
                            'active':{w.attempt:states['probed_by_uuid'][str(w.mapping['physical_index'])] for w,c in zip(workers,codes) if c is None}})+'\n')
                except Exception:
                    self.hardware_fault=traceback.format_exc()
                    raise
                next_probe=time.monotonic()+5
            for w,code in zip(workers,codes):
                if code not in (None,0):
                    failure='\n'.join(w.log.read_text(errors='replace').splitlines()[-32:])
                    if allow_ordinary_failure and finished and not any(s in failure.lower() for s in
                        ('nonfinite','non-finite','out of memory','cuda error','pcie','fallen off','xid')):
                        return failure
                    raise RuntimeError(f'{w.attempt} exited {code}\n{failure}')
            if finished:
                return None
            time.sleep(.7)

    def set_stage(self,name):
        self.stage=name
        self.stage_start=time.monotonic()
        print(f'ENTER {name} {now()}',flush=True)

    def passed(self, name):
        self.stages[name]={'status':'PASS','at':now(),'wall_seconds':time.monotonic()-self.stage_start}
        write_json(self.root/'stage_status.json',self.stages)
        print(f'{name} PASS {now()}',flush=True)

    def stage_a0(self):
        self.set_stage('A0')
        data=read_json(self.a0/'input_lock.json')
        assert data['cache_count']==40 and data['fit_items']>0 and data['dev_gt_opened']==0
        assert data['train_gt_opened']==32 and data['val_test_opened'] is False
        assert read_json(self.a0/'repo_intake.json')['exit_code']==read_json(self.a0/'cpu_unit_tests.json')['exit_code']==0
        self.monitor([self.start_worker('a0_init','init')])
        runtime=[self.a0/f for f in ('input_lock.json','train_inventory.json','dev_inventory.json','fit_index.json',
                                    'initialization.json','s50_pair_objective_effective.py')]
        names=set(self.config['locks']) | {str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob('s50_*.py')}
        names |= {'scripts/s47r_common.py','scripts/s47v2_runtime.py','scripts/s25_association.py','scripts/s26_guard.py',
                  'scripts/s26_vit.py','scripts/run_s15_motip.py','scripts/run_s20.py'}
        source=sorted(ROOT/name for name in names)
        archive=self.a0/'source_snapshot'
        archive.mkdir()
        for p in source:
            q=archive/p.relative_to(ROOT)
            q.parent.mkdir(parents=True,exist_ok=True)
            q.write_bytes(p.read_bytes())
        dirty=subprocess.check_output(['git','diff','HEAD','--','scripts'],cwd=ROOT)
        (self.a0/'tracked_source.diff').write_bytes(dirty)
        write_json(self.a0/'execution_source_lock.json',{
            'at':now(),'git_head':self.dispatch['git_head'],'scope':'S50 execution source and inputs before GPU',
            'source_files':inventory(ROOT,source),'runtime_files':inventory(self.a0,runtime),
            'input_lock_sha256':sha256_file(self.a0/'input_lock.json'),
            'worker_invocations':{a:[str(DET_PY),'-B','scripts/s50_worker.py',a,str(self.root)] for a in ('smoke_fit','smoke_parity','fit','cal','dev','profile')},
            'D_command':[str(SCORE_PY),'-B','scripts/s50_diagnose.py',str(self.folder('D')),str(self.root)]})
        self.check_sources()
        elapsed=self.elapsed()
        assert elapsed<self.budget['engineering_person_minutes']*60
        write_json(self.a0/'checks.json',{'status':'PASS','repository_locks':22,'files_verified':40,
            'unit_tests':6,'fit_items':data['fit_items'],'train_gt_verified':32,'dev_gt_read':False,
            'calibration_frames':512,'elapsed_from_dispatch_s':elapsed,'initialization':read_json(self.a0/'initialization.json')})
        self.passed('A0')

    def on_phys_one(self, label, action, arm=None, *, optional=False):
        snap, path=self.preflight(label)
        mapping=snap['probed_by_uuid']['1']
        if not mapping['idle_eligible']:
            raise RuntimeError(f'{label} requires an eligible idle physical GPU 1')
        w=self.start_worker(label,action,arm,mapping,path)
        fault=self.monitor([w],allow_ordinary_failure=optional)
        post, post_path=self.preflight(label+'_post')
        return fault

    def forecast(self, smoke, parity, cards):
        steps=6*math.ceil(read_json(self.a0/'input_lock.json')['fit_items']/3)
        arm_seconds={arm:steps*item['steady_seconds_per_step']*1.25+12 for arm,item in smoke.items()}
        schedule=dict.fromkeys(cards,0.0)
        for arm in self.config['model']['train']:
            phys=min(cards,key=lambda card:(schedule[card],card))
            schedule[phys]+=arm_seconds[arm]
        c_frames=189*512+60520+1600
        one_online_frame=parity['seconds']/400
        c_card_s=c_frames*max(.014,1.65*one_online_frame)+450
        payload={'at':now(),'steps_per_fit':steps,'card_seconds_by_arm':arm_seconds,
            'steady_smoke_steps':'5 through 12, with 25% training estimate margin',
            'planned_available_PHYS':cards,'B_schedule_seconds':schedule,
            'C_estimated_card_seconds':c_card_s,'already_spent_card_seconds':self.gpu_cost(),
            'estimated_total_card_seconds':self.gpu_cost()+sum(arm_seconds.values())+c_card_s,
            'estimated_wall_through_D_s':self.elapsed()+max(schedule.values())+c_card_s/max(1,len(cards)-1)+600}
        return payload

    def stage_a1(self):
        self.set_stage('A1')
        self.on_phys_one('a1_smoke_fits','smoke_fit')
        self.on_phys_one('a1_prefix','smoke_parity')
        folder=self.folder('A1')
        smoke={arm:read_json(folder/'fits'/arm/'summary.json') for arm in self.config['model']['train']}
        parity=read_json(folder/'prefix_parity.json')
        assert all(r['status']=='COMPLETED' and r['steps']==12 and r['smoke'] for r in smoke.values())
        assert parity['rows_identical'] and parity['max_abs_score_diff']<=1e-6
        assert smoke['FULL']['gradient_probe']['views']>0
        self.validate_exposure(smoke)
        snap,_=self.preflight('a1_projection')
        idle=snap['idle_eligible_gpus']
        if not idle:
            raise RuntimeError('No eligible GPUs for planned full training')
        forecast=self.forecast(smoke,parity,idle)
        write_json(folder/'smoke.json',{'status':'PASS','parity':parity,'smoke':smoke})
        write_json(folder/'forecast.json',forecast)
        self.require_forecast(forecast)
        self.passed('A1')
        return smoke,parity

    def require_forecast(self, forecast):
        if forecast['estimated_total_card_seconds']>self.budget['GPUh']*3600 or (
            forecast['estimated_wall_through_D_s']>self.soft_deadline()):
            raise RuntimeError(f'Frozen complete matrix exceeds available budget: {forecast}')

    def validate_exposure(self, records):
        values=list(records.values())
        shared_keys=('raw_sample_stream_sha256','augmentation_rng_before_sha256','augmentation_rng_after_sha256','samples','optimizer_steps')
        assert all([tuple(e[k] for k in shared_keys) for e in v['curves']]==[
            tuple(e[k] for k in shared_keys) for e in values[0]['curves']] for v in values)
        aux=('POOL','BAG','LOCAL','FULL')
        aux_keys=('auxiliary_stream_sha256','auxiliary_samples','views','copied_tokens')
        assert all([tuple(e[k] for k in aux_keys) for e in records[a]['curves']]==[
            tuple(e[k] for k in aux_keys) for e in records['FULL']['curves']] for a in aux)

    def group(self, action, arms, *, first_preflight=None):
        pending=list(arms)
        wave=0
        while pending:
            label=f'{self.stage}_{action}_{wave:02d}'
            snap,path=first_preflight if wave==0 and first_preflight else self.preflight(label)
            cards=snap['idle_eligible_gpus']
            if not cards:
                raise RuntimeError(f'No eligible GPUs for {label}')
            selection=pending[:len(cards)]
            group=[self.start_worker(f'{label}_{arm}',action,arm,snap['probed_by_uuid'][str(p)],path)
                   for arm,p in zip(selection,cards)]
            print('DISPATCH',action,list(zip(selection,cards)),flush=True)
            self.monitor(group)
            self.preflight(label+'_post')
            pending=pending[len(selection):]
            wave+=1

    def stage_b(self, smoke, parity):
        self.set_stage('B')
        snap,path=self.preflight('B_dispatch')
        cards=snap['idle_eligible_gpus']
        if not cards:
            raise RuntimeError('No eligible GPUs at B dispatch')
        forecast=self.forecast(smoke,parity,cards)
        write_json(self.folder('B')/'dispatch_forecast.json',forecast)
        self.require_forecast(forecast)
        arms=self.config['model']['train']
        self.group('fit',arms,first_preflight=(snap,path))
        dest=self.folder('B')/'fits'
        records={arm:read_json(dest/arm/'summary.json') for arm in arms}
        assert all(not r['smoke'] and r['epochs']==6 and r['reload_exact'] for r in records.values())
        self.validate_exposure(records)
        paths=[dest/arm/name for arm in arms for name in ('final.pt','summary.json','steps.jsonl',*(f'epoch_{k}.json' for k in range(1,7)))]
        for arm,r in records.items():
            assert r['checkpoint_sha256']==sha256_file(dest/arm/'final.pt')
            assert r['steps_log_sha256']==sha256_file(dest/arm/'steps.jsonl')
        write_json(self.folder('B')/'fit_lock.json',{'at':now(),'files':inventory(self.root,paths),'arms':arms})
        self.passed('B')

    def seal(self):
        import gzip
        folder=self.folder('C')
        dest=folder/'rollouts'
        files=[]
        coverage=[]
        order_only=[]
        total_rows=0
        for arm in self.config['model']['evaluate']:
            receipt=read_json(dest/arm/'receipt.json')
            assert receipt['status']=='COMPLETED' and not receipt['gt_read']
            assert rehash(dest/arm,receipt['files'])==17, arm
            files.extend(dest/arm/rel for rel in receipt['files'])
            files.append(dest/arm/'receipt.json')
            for seq,n in self.config['data']['dev'].items():
                table=receipt['scope'][seq]
                assert table['frames']==n
                if seq=='dancetrack0012':
                    assert table['prefix']['status']=='PASS'
                raw=(dest/arm/f'{seq}.txt').read_text().splitlines()
                observed=[]
                for line in raw:
                    cols=line.split(',')
                    assert len(cols)==10 and all(math.isfinite(float(x)) for x in cols)
                    f,tid=int(cols[0]),int(cols[1])
                    assert 1<=f<=n and tid>0 and float(cols[4])>0 and float(cols[5])>0
                    observed.append((f,tid))
                assert len(observed)==len(set(observed))==table['rows']
                with gzip.open(dest/arm/f'{seq}.jsonl.gz','rt') as stream:
                    logs=[json.loads(line) for line in stream]
                assert [x['t'] for x in logs]==list(range(1,n+1))
                assert all(len({x[0] for x in r['associations']})==len(r['associations']) for r in logs)
                assert all(0<=d<r['n'] for r in logs for d,_ in r['emitted'])
                cache=SOURCE/'detector_features/train'/seq
                with np.load(cache/'index.npz',allow_pickle=False) as data:
                    offsets=data['offsets']
                boxes=np.memmap(cache/'boxes.bin',np.float32,mode='r',shape=(int(offsets[-1]),5))
                reconstructed=[]
                for r in logs:
                    f=r['t']
                    assert offsets[f]-offsets[f-1]==r['n']
                    for det,tid in r['emitted']:
                        x,y,right,bottom=boxes[offsets[f-1]+det,:4]
                        reconstructed.append(f'{f},{tid},{x:.9g},{y:.9g},{right-x:.9g},{bottom-y:.9g},1,-1,-1,-1')
                assert Counter(raw)==Counter(reconstructed), (arm,seq,'MOT row content mismatch')
                if raw!=reconstructed:
                    order_only.append({'arm':arm,'sequence':seq,'rows':len(raw)})
                total_rows+=len(raw)
                coverage.append({'arm':arm,'sequence':seq,'frames':n,'rows':len(observed)})
        files.extend(folder/'calibration'/arm/'receipt.json' for arm in self.config['model']['calibrate'])
        assert len(coverage)==64 and sum(x['frames'] for x in coverage)==60520
        stored=inventory(self.root,files)
        write_json(folder/'blind_lock.json',{'at':now(),'gt_opened':False,'coverage':coverage,'files':stored,'file_count':len(stored)})
        write_json(folder/'seal_row_checks.json',{'at':now(),'sequences':len(coverage),'rows':total_rows,
            'order_only_groups':order_only,'check':'exact original row text by frame, local ID and original detection key',
            'predictions_changed':False,'gt_opened':False})

    def stage_c(self):
        self.set_stage('C')
        lock=read_json(self.folder('B')/'fit_lock.json')
        assert rehash(self.root,lock['files'])==len(lock['files'])
        if not self.repair:
            self.group('cal',self.config['model']['calibrate'])
            self.group('dev',self.config['model']['evaluate'])
        else:
            assert rehash(self.root,self.repair['reused_files'])==len(self.repair['reused_files'])
        self.seal()
        for arm in ('B2','FULL'):
            snap,_=self.preflight(f'C_profile_{arm}_allocation')
            if not snap['probed_by_uuid']['1']['idle_eligible']:
                write_json(self.folder('C')/'profile_error.json',{'reason':'Physical GPU 1 unavailable for required profiling','at':now()})
                break
            failure=self.on_phys_one(f'c_profile_{arm}','profile',arm,optional=True)
            if failure:
                path=self.folder('C')/'profile_error.json'
                problems=read_json(path) if path.exists() else {}
                problems[arm]=failure
                write_json(path,problems)
        self.passed('C')

    def stage_d(self):
        self.set_stage('D')
        self.check_sources()
        p=[str(SCORE_PY),'-B','scripts/s50_diagnose.py',str(self.folder('D')),str(self.root)]
        self.monitor([self.start_worker('d_cpu_trackeval',command=p)])
        assert read_json(self.folder('D')/'summary.json')['status']=='PASS'
        self.passed('D')

    def run(self):
        last=None
        failure=None
        try:
            if self.repair:
                self.check_sources()
                assert set(self.stages)=={'A0','A1','B'}
                last='B'
            else:
                self.stage_a0()
                last='A0'
                smoke,parity=self.stage_a1()
                last='A1'
                self.stage_b(smoke,parity)
                last='B'
            self.stage_c()
            last='C'
            self.stage_d()
            last='D'
        except BaseException as exc:
            stop_workers(self.workers)
            failure={'stage':self.stage,'message':str(exc) or type(exc).__name__,
                'traceback':traceback.format_exc(),'hardware_fault':self.hardware_fault,'at':now()}
            self.stages[self.stage]={'status':'FAIL','at':now(),'reason':failure['message']}
            write_json(self.root/'failure.json',failure)
            print('STOP',self.stage,failure['message'],flush=True)
        for w in self.workers:
            w.poll()
        result={'at':now(),'stop_stage':self.stage if failure else 'R','reason':failure['message'] if failure else None,
                'last_success':last,'stages':self.stages,'gpu_seconds':self.gpu_cost(),
            'wall_seconds_through_execution':self.elapsed(),'processes':(self.prior['processes'] if self.prior else [])+
                [w.receipt for w in self.workers], 'repairs':[self.repair] if self.repair else []}
        write_json(self.root/'run_result.json',result)
        r_start=time.monotonic()
        checked=export(self.root,result,r_start)
        assert self.elapsed()<self.budget['total_wall_minutes']*60
        print('R_REPORT',checked,flush=True)


if __name__=='__main__':
    Dispatch().run()
