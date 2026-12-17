"""Execute the S49 dispatch with a single clock and immutable stage attempts."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time
import traceback

from s47r_common import targeted_gpu_preflight
from s47v2_runtime import check_hardware, check_kernel, host_memory_gib, stop_workers
from s49_outputs import lock_b, validate_job
from s49_report import report
from s49_runtime import (ROOT, RUN, SAM_PY, SCORE_PY, SPEC_SHA, bytes_in, config, cpu_env, freeze_sources,
                         now, read_json, rehash, sha256_file, worker_env, write_json)


class Attempt:
    def __init__(self, name, cmd, env, mapping=None, preflight=None):
        self.attempt, self.mapping = name, mapping
        self.path = RUN/'attempts'/name
        self.path.mkdir(parents=True)
        self.log = self.path/'stdout.log'
        self.started = time.monotonic()
        self.finished = None
        self.peak_mib = 0.0
        self.record = {'attempt_id':name,'stage':name.split('_')[0],'started_at':now(),'command':cmd,'cwd':str(ROOT),
            'cuda_visible_devices':env['CUDA_VISIBLE_DEVICES'],'cuda_device_order':env.get('CUDA_DEVICE_ORDER'),
            'logical_devices':{'cuda:0':mapping} if mapping else {},'preflight':preflight,'status':'RUNNING',
            'compatibility_repair':0,'parent_attempt':None}
        write_json(self.path/'attempt.json',self.record)
        with self.log.open('xb') as log:
            self.process = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=env,start_new_session=True)
        self.record['pid']=self.process.pid
        write_json(self.path/'attempt.json',self.record)

    def cost(self):
        return (self.finished if self.finished is not None else time.monotonic())-self.started

    def poll(self):
        code=self.process.poll()
        if code is not None and self.finished is None:
            self.finished=time.monotonic()
            self.record.update(ended_at=now(),exit_code=code,status='COMPLETED' if code==0 else 'FAILED',
                wall_seconds=self.cost(),gpu_seconds=self.cost() if self.mapping else 0.0,
                peak_process_mib=self.peak_mib,log_sha256=sha256_file(self.log))
            write_json(self.path/'attempt.json',self.record)
        return code


class Dispatch:
    def __init__(self, started_at, start_mono):
        self.spec=config()
        self.resources=self.spec['resources']
        self.deadlines=self.resources['deadlines_from_start_s']
        self.start=start_mono
        self.since=datetime.fromisoformat(started_at).astimezone().strftime('%Y-%m-%d %H:%M:%S')
        self.attempts=[]
        self.stage='A0'
        self.host_peak=0.0
        self.disk_peak=0
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 0<=self.elapsed()<self.deadlines['B_end']
        RUN.mkdir(exist_ok=False)
        write_json(RUN/'start.json',{'at':started_at,'monotonic':start_mono,'launched_at':now(),
            'protocol_sha256':SPEC_SHA,'resources':self.resources})
        self.folders={stage:RUN/f'stage_{stage.lower()}' for stage in ('A0','A1','B','C')}
        for folder in self.folders.values(): folder.mkdir()

    def elapsed(self):
        return time.monotonic()-self.start

    def gpu_cost(self):
        return sum(w.cost() for w in self.attempts if w.mapping)

    def budget(self):
        elapsed=self.elapsed()
        limit=self.deadlines['C_end' if self.stage=='C' else 'B_end']
        if elapsed>=limit:
            raise RuntimeError(f'{self.stage} wall budget reached at {elapsed:.3f} s with stage cap {limit} s')
        gpu=self.gpu_cost()
        if gpu>=self.resources['total']['gpu_s'] or (self.stage=='A1' and gpu>=self.resources['A1_gpu_s']):
            raise RuntimeError(f'{self.stage} card-time budget reached at {gpu:.3f} card seconds')
        self.disk_peak=max(self.disk_peak,bytes_in(RUN))
        if self.disk_peak>self.resources['total']['disk_GiB']*2**30:
            raise RuntimeError(f'S49 disk cap reached at {self.disk_peak} bytes')

    def preflight(self, label):
        self.budget()
        folder=self.folders[self.stage]
        try:
            snapshot=targeted_gpu_preflight(folder/f'{label}_gpu_preflight.json',label)
            write_json(folder/f'{label}_kernel_preflight.json',check_kernel(self.since))
        except Exception:
            write_json(folder/f'{label}_preflight_failure.json',{'at':now(),'reason':traceback.format_exc()})
            raise
        return snapshot

    def launch(self, name, command, threads, snapshot=None, mapping=None):
        environment=worker_env(mapping,threads) if mapping else cpu_env(threads)
        attempt=Attempt(name,command,environment,mapping,snapshot)
        self.attempts.append(attempt)
        return attempt

    def monitor(self, group):
        folder=self.folders[self.stage]
        gpu=any(w.mapping for w in group)
        next_sample=0.0
        sample_file=folder/'monitor.jsonl'
        import json
        while True:
            codes=[w.poll() for w in group]
            if any(c not in (None,0) for c in codes):
                first=next(w for w,c in zip(group,codes) if c not in (None,0))
                raise RuntimeError(f'{first.attempt} exited {first.process.returncode}. Terminal output follows.\n'+
                    '\n'.join(first.log.read_text(errors='replace').splitlines()[-22:]))
            self.budget()
            end=all(c==0 for c in codes)
            if end or time.monotonic()>=next_sample:
                rss=host_memory_gib(group)
                self.host_peak=max(self.host_peak,rss)
                sample={'at':now(),'elapsed_s':self.elapsed(),'gpu_seconds':self.gpu_cost(),'rss_gib':rss,
                    'disk_bytes_upper_observed':self.disk_peak}
                if gpu:
                    snapshot=targeted_gpu_preflight(attempt_id=f'{self.stage}_monitor')
                    active=[w for w,c in zip(group,codes) if c is None]
                    check_hardware(active,snapshot)
                    sample['kernel']=check_kernel(self.since)
                    sample['own_cards']={str(w.mapping['physical_index']):snapshot['probed_by_uuid'][str(w.mapping['physical_index'])]
                        for w in active}
                    sample['heartbeats']={w.attempt:read_json(w.path/'heartbeat.json') for w in active
                        if (w.path/'heartbeat.json').is_file()}
                with sample_file.open('a',encoding='utf-8') as stream: stream.write(json.dumps(sample)+'\n')
                next_sample=time.monotonic()+5
            if end: return
            time.sleep(0.6)

    def stage_a0(self):
        folder=self.folders['A0']
        command=[str(SCORE_PY),'-B','scripts/s49_stage_a0.py',str(folder)]
        self.console_c=[str(SCORE_PY),'-B','scripts/s49_stage_c.py',str(self.folders['C'])]
        self.sources=freeze_sources(folder,{'A0':command,'C':self.console_c,
            'A1/B':[str(SAM_PY),'-B','scripts/s49_worker.py','<immutable attempt dir>','<queue.json>','<physical>','<uuid>'],
            'R':[str(SCORE_PY),'-B','scripts/s49_report.py']})
        self.monitor([self.launch('A0_000',command,2)])
        assert read_json(folder/'summary.json')['status']=='PASS'
        self.check_sources()
        print('A0 PASS',read_json(folder/'summary.json'),flush=True)

    def check_sources(self):
        assert rehash(ROOT,self.sources['sources'])==len(self.sources['sources'])
        config()

    def launch_queue(self, name, jobs, threads, snapshot, mapping):
        self.check_sources()
        queue=self.folders[self.stage]/f'{name}_queue.json'
        write_json(queue,jobs)
        command=[str(SAM_PY),'-B','scripts/s49_worker.py',str(RUN/'attempts'/name),str(queue),
                 str(mapping['physical_index']),mapping['uuid']]
        return self.launch(name,command,threads,snapshot=f'{snapshot}.json',mapping=mapping)

    def stage_a1(self):
        self.stage='A1'
        folder=self.folders['A1']
        snapshot=self.preflight('A1_000')
        mapping=snapshot['selected_first_idle']
        if mapping is None:
            raise RuntimeError('A1 preflight found no eligible idle card in the frozen allowlist')
        params=self.spec['stages']['A1']
        arm,seq,n='A1',params['sequence'],params['prefix']
        attempt=self.launch_queue('A1_000',[{'policy':arm,'sequence':seq,'frames':n}],2,'A1_000_gpu_preflight',mapping)
        print(f'A1 START physical {mapping["physical_index"]} {seq} {n} frames',flush=True)
        self.monitor([attempt])
        p=attempt.path/f'{arm}__{seq}'
        validation_start=time.monotonic()
        checks=validate_job(p)
        summary={'status':'PASS','scope':'engineering no-op prefix','checks':checks,
            'job':read_json(p/'job.json'),'ownership':read_json(p/'ownership.json'),
            'attempt':attempt.record,'init':read_json(attempt.path/'init.json'),
            'validation_s':time.monotonic()-validation_start}
        write_json(folder/'summary.json',summary)
        self.budget()
        print('A1 PASS',checks,flush=True)
        return summary

    def forecast(self, cards, smoke):
        frames=self.spec['data']['frame_counts']
        queues={p:[] for p in cards}
        totals=dict.fromkeys(cards,0)
        for arm in self.spec['methods']['order']:
            for seq,length in frames.items():
                phys=min(cards,key=lambda p:(totals[p],p))
                queues[phys].append({'policy':arm,'sequence':seq,'frames':length})
                totals[phys]+=length
        assert sum(totals.values())==30260 and sum(map(len,queues.values()))==32
        job=smoke['job']
        step=job['worker_job_s']/job['frames']
        start=max(smoke['init']['seconds'],smoke['attempt']['wall_seconds']-job['worker_job_s'])
        cpu=smoke['validation_s']/job['frames']*30260
        runtime={p:start+length*step for p,length in totals.items()}
        return {'at':now(),'frames_by_phys':totals,'queues':queues,'card_seconds_by_phys':runtime,
            'measured_200_card_seconds':smoke['attempt']['gpu_seconds'],'card_seconds_per_frame_including_job_export':step,
            'init_seconds_per_card':start,'cpu_validation_render_estimate_s':cpu,
            'gpu_seconds_including_smoke':self.gpu_cost()+sum(runtime.values()),
            'wall_at_seal_estimate_s':self.elapsed()+max(runtime.values())+cpu}

    def stage_b(self, smoke):
        self.stage='B'
        folder=self.folders['B']
        for label in ('B_plan','B_dispatch'):
            snapshot=self.preflight(label)
            cards=snapshot['idle_eligible_gpus']
            if not cards:
                raise RuntimeError('B preflight found no eligible idle card in the frozen allowlist')
            plan=self.forecast(cards,smoke)
            write_json(folder/f'{label}_forecast.json',plan)
            if plan['gpu_seconds_including_smoke']>self.resources['total']['gpu_s'] or plan['wall_at_seal_estimate_s']>self.deadlines['B_end']:
                raise RuntimeError(f'{label} forecast exceeds budget. Expected card seconds {plan["gpu_seconds_including_smoke"]:.3f}; elapsed through B {plan["wall_at_seal_estimate_s"]:.3f} s')
        group=[]
        threads=max(1,(self.resources['total']['total_cpu_threads']-2)//len(cards))
        for phys,jobs in plan['queues'].items():
            group.append(self.launch_queue(f'B_000_gpu{phys}',jobs,threads,'B_dispatch_gpu_preflight',snapshot['probed_by_uuid'][str(phys)]))
        print('B START',plan['frames_by_phys'],'forecast GPU seconds',plan['gpu_seconds_including_smoke'],flush=True)
        self.monitor(group)
        directories=[p for w in group for p in sorted(w.path.iterdir()) if p.is_dir()]
        checks=lock_b(folder,directories)
        self.budget()
        write_json(folder/'summary.json',{'status':'PASS','frames':30260,'rollouts':len(checks),'gt_read':False,'at':now()})
        print('B PASS 32/32 sealed',flush=True)

    def stage_c(self):
        self.stage='C'
        self.check_sources()
        self.monitor([self.launch('C_000',self.console_c,8)])
        summary=read_json(self.folders['C']/'summary.json')
        assert summary['status']=='PASS'
        print('C PASS',summary,flush=True)
        return summary['decision']

    def run(self):
        try:
            self.stage_a0()
            smoke=self.stage_a1()
            self.stage_b(smoke)
            decision=self.stage_c()
            outcome={'status':'COMPLETED','decision':decision,'stage':'R','reason':'完成冻结范围的推理、封存、评分和判门。'}
        except BaseException as exc:
            stop_workers(self.attempts)
            reason=str(exc) or type(exc).__name__
            outcome={'status':'PARTIAL','decision':'INCONCLUSIVE','stage':self.stage,'reason':reason}
            write_json(RUN/'failure.json',{**outcome,'at':now(),'traceback':traceback.format_exc()})
            print(self.stage,'STOP',reason,flush=True)
        for attempt in self.attempts: attempt.poll()
        write_json(RUN/'resource_summary.json',{'wall_s':self.elapsed(),'gpu_s':self.gpu_cost(),
            'rss_peak_sample_gib':self.host_peak,'disk_peak_sample_bytes':self.disk_peak,'at':now()})
        verified=report(outcome,[a.record for a in self.attempts],self.elapsed())
        print('R VERIFIED',verified,flush=True)
        if self.elapsed()>self.deadlines['R_end']:
            raise RuntimeError('R exceeded wall limit')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--started-at',required=True)
    parser.add_argument('--start-mono',required=True,type=float)
    launch=parser.parse_args()
    Dispatch(launch.started_at,launch.start_mono).run()
