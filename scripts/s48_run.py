"""S48 stage supervisor. The data disk owns immutable attempts."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from s47r_common import ROOT, SCORE_PY, now, read_json, sha256_file, write_json
from s47v2_runtime import host_memory_gib, stop_workers
from s48_runtime import REPORT, RUN, STAGES, GIB, bytes_in, check_inventory, cpu_env, protocol, source_snapshot


def elapsed() -> float:
    return time.monotonic() - read_json(RUN/'start.json')['monotonic_s']


class Attempt:
    def __init__(self, stage, id, command, env, mapping=None):
        self.path = RUN / 'attempts' / id
        self.path.mkdir(parents=True, exist_ok=False)
        self.mapping = mapping
        self.peak_mib = 0
        self.started = time.monotonic()
        self.finished = None
        self.log = self.path / 'stdout.log'
        self.record = {'stage':stage,'attempt_id':id,'started_at':now(),'command':command,'status':'RUNNING',
                       'cuda_visible_devices':env.get('CUDA_VISIBLE_DEVICES'),'cuda_device_order':env.get('CUDA_DEVICE_ORDER'),
                       'logical_cuda0':mapping,'cwd':str(ROOT),'output':str(self.path)}
        write_json(self.path/'attempt.json',self.record)
        with self.log.open('xb') as stream:
            self.process = subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        self.record['pid'] = self.process.pid
        write_json(self.path/'attempt.json',self.record)

    def cost(self):
        return (self.finished if self.finished is not None else time.monotonic()) - self.started

    def poll(self):
        code = self.process.poll()
        if code is not None and self.finished is None:
            self.finished = time.monotonic()
            self.record.update(status='COMPLETED' if code == 0 else 'FAILED',exit_code=code, ended_at=now(),
                               wall_s=self.cost(), gpu_s=self.cost() if self.mapping else 0.0,
                               peak_process_mib=self.peak_mib, log_sha256=sha256_file(self.log))
            write_json(self.path/'attempt.json',self.record)
        return code


def resource_guard(workers, deadline):
    assert elapsed() < deadline, f'S48 wall deadline {deadline}s'
    rss = host_memory_gib(workers)
    assert rss <= protocol()['resources']['total']['total_host_rss_GiB']
    disk = (bytes_in(RUN) + bytes_in(REPORT)) / GIB
    assert disk <= protocol()['resources']['total']['disk_GiB'], disk
    return rss,disk


def save_stage(name, doc):
    path = RUN / f'status_{name}.json'
    assert not path.exists()
    write_json(path, {'stage':name,'at':now(),'elapsed_total_s':elapsed(),**doc})


def wait_cpu(stage, id, stem, files, *args, deadline=11700):
    path = RUN / 'attempts' / id
    command = [str(SCORE_PY),'-B',f'scripts/{stem}',str(path),*map(str,args)]
    lockdir = RUN / 'locks' / id
    lockdir.mkdir(parents=True,exist_ok=False)
    lock = source_snapshot(lockdir,files,{stage:command})
    peak = 0.0
    a = Attempt(stage,id,command,cpu_env(8))
    try:
        while a.poll() is None:
            peak = max(peak,resource_guard([a],deadline)[0])
            time.sleep(1)
        assert a.poll() == 0, f'{id} exited {a.poll()}; see {a.log}'
        resource_guard([],deadline)
        check_inventory(ROOT,lock['sources'])
    except BaseException:
        stop_workers([a])
        raise
    return path,peak


def progress(stage, status, evidence, next_step):
    with (ROOT/'docs/progress_log.md').open('a',encoding='utf-8') as f:
        f.write(f'\n- {now()} · S48 `{stage}` `{status}`。{evidence}。下一步{next_step}。\n')


def run_a(args):
    protocol()
    assert not REPORT.exists()
    RUN.mkdir(exist_ok=False)
    write_json(RUN/'start.json',{'at':args.started_at,'monotonic_s':args.start_monotonic,'dispatch':'user requested execution',
                                'recorded_at':now(),'supervisor_root':str(RUN)})
    try:
        path,peak=wait_cpu('A','a_r0','s48_stage_a.py',['s48_stage_a.py','s48_runtime.py','s48_run.py','s48_identity_contract.py'])
        result=read_json(path/'summary.json')
        assert result['status']=='PASS'
        save_stage('A',{'status':'PASS','attempt':'a_r0','peak_host_rss_gib':peak,'next':'B'})
        progress('A','PASS',f'校验来源与 GT，证据 `{path}/summary.json`','CPU 补齐 B 身份诊断')
        print(json.dumps({'stage':'A','path':str(path),'gt_frames':result['gt']['pedestrian_frames'],'gpu_inputs':result['gpu_inputs']},ensure_ascii=False))
        return 0
    except BaseException as exc:
        save_stage('A',{'status':'FAILED','attempt':'a_r0','reason':str(exc),'traceback':traceback.format_exc(),'next':'R'})
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase',choices=['A'])
    p.add_argument('--started-at',required=True)
    p.add_argument('--start-monotonic',required=True,type=float)
    args=p.parse_args()
    return run_a(args)


if __name__=='__main__':
    sys.exit(main())
