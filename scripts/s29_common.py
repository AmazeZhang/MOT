#!/usr/bin/env python3
"""S29 frozen inputs and UUID-scoped execution, without changing any upstream files."""

from datetime import datetime
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

sys.modules.setdefault('av', None)
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml'
SPEC=yaml.safe_load(PROTOCOL.read_text())
RUN=Path('/media/imc/data/mot-data/runs')/SPEC['protocol_id']
REPORT=ROOT/SPEC['report_directory']
UPSTREAM=Path(SPEC['upstream']['motip_local_checkout'])
ENV=str(Path(SPEC['upstream']['motip_env'])/'bin/python')
WEIGHT=Path(SPEC['upstream']['shared_init_checkpoint'])
EXPECTED_WEIGHT_SHA='c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800'
DATASET=Path('/media/imc/data/mot-data/datasets/dancetrack')
S26=RUN.parent/'s26_yolox_train40_realtime_and_motip_20261209'
GPU=(1,2,3,4,6,7)
UUID={int(i):u for i,u in SPEC['gpu_safety']['six_gpu_uuids'].items()}
ZERO='E2E_MOTIP_OFFICIAL_ZERO_FT'
BASE='E2E_MOTIP_BASE_FT'
OURS='E2E_MOTIP_VDA_FT'
ARMS=(BASE,OURS)

if str(UPSTREAM) not in sys.path: sys.path.insert(0,str(UPSTREAM))
from s26_assets import read as read, sha as sha, write as write  # noqa:E402
import s26_guard as guard  # noqa:E402
from s22_guard import hardware_mapping, target_state  # noqa:E402

guard.RUN,guard.SPEC,guard.GPU,guard.UUID,guard.ENV=RUN,SPEC,GPU,UUID,ENV
_original_environment=guard.env_for


def env_for(cards=(),extra=None):
    env=_original_environment(cards,extra)
    env['PYTHONPATH']=f'{ROOT / "scripts"}:{UPSTREAM}:{UPSTREAM / "models/ops"}'
    env['PYTHONUNBUFFERED']='1'
    return env


guard.env_for=env_for


def command(module,*args,ddp=None):
    if ddp:
        # PyTorch2.2/Python3.12 elastic c10d rendezvous crashes before workers start.
        # Use the previously verified S16-S19 static single-node launch topology.
        return [ENV,'-m','torch.distributed.run','--nnodes','1','--node_rank','0',
                '--master_addr','127.0.0.1','--master_port','29539','--nproc_per_node',str(ddp),
                str(ROOT/'scripts'/f'{module}.py'),*map(str,args)]
    return guard.command(module,*args,ddp=ddp,python=ENV)


def now(): return datetime.now().astimezone().isoformat()


def git(*args,cwd=ROOT):
    return subprocess.check_output(['git','-C',str(cwd),*args],text=True).strip()


def freeze(label,names,choices=None):
    records={}
    for name in names:
        source=ROOT/'scripts'/f'{name}.py'
        dest=RUN/'sources'/label/source.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,dest)
        records[str(source.relative_to(ROOT))]=sha(dest)
    write(RUN/f'{label}_lock.json',dict(at=now(),code_commit=git('rev-parse','HEAD'),
        protocol_sha256=sha(PROTOCOL),sources=records,choices=choices or {}))


def config(stage=None):
    cfg=yaml.safe_load(Path(SPEC['upstream']['upstream_config']).read_text())
    cfg.update(SEED=13,DATA_ROOT=str(RUN/'data'),NUM_WORKERS=2,PREFETCH_FACTOR=2,
        DATASETS=['DanceTrack'],DATASET_SPLITS=['train'],USE_WANDB=False,
        OUTPUTS_DIR=str(stage or RUN),EXP_NAME='S29',ONLY_DETR=False,
        LR=3e-5,WEIGHT_DECAY=.0005,MAX_CLIP_NORM=.1,LR_WARMUP_EPOCHS=0,
        INFERENCE_DATASET=None,INFERENCE_DTYPE='FP32')
    if cfg['SAMPLE_LENGTHS']!=[30] or cfg['DETR_NUM_TRAIN_FRAMES']!=4:
        raise RuntimeError('upstream native clip length/train frame count changed')
    return cfg


def prepare():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise RuntimeError('prepare requires CUDA disabled')
    if (RUN/'preflight.json').exists(): raise FileExistsError('S29 preflight is immutable')
    RUN.mkdir(parents=True,exist_ok=True)
    if git('rev-parse','HEAD',cwd=UPSTREAM)!=SPEC['upstream']['motip_commit']:
        raise RuntimeError('MOTIP commit mismatch')
    if git('status','--porcelain','-uno',cwd=UPSTREAM): raise RuntimeError('upstream tracked files dirty')
    if sha(WEIGHT)!=EXPECTED_WEIGHT_SHA: raise RuntimeError('official MOTIP checksum differs from S16')
    inv=read(S26/'input_inventory.json')
    splits={}
    for split,expected_n,expected_f in (('train',40,41796),('val',25,25508)):
        original=inv['sequences'][split]
        if set(p.name for p in (DATASET/split).iterdir() if p.is_dir())!=set(original):
            raise RuntimeError('official dataset sequence list differs from pinned S26 inventory')
        records={}
        for seq,meta in sorted(original.items()):
            path=DATASET/split/seq
            for file,wanted in (('gt/gt.txt',meta['gt_sha256']),('seqinfo.ini',meta['seqinfo_sha256'])):
                if sha(path/file)!=wanted: raise RuntimeError('train/val metadata or GT changed')
            images=sorted(p.name for p in (path/'img1').glob('*.jpg'))
            if images!=[f'{i:08d}.jpg' for i in range(1,meta['frames']+1)]:
                raise RuntimeError('train/val image frame coverage differs')
            records[seq]=dict(meta,path=str(path),image_dir=str(path/'img1'))
        if len(records)!=expected_n or sum(m['frames'] for m in records.values())!=expected_f:
            raise RuntimeError('S29 train40/val25 coverage differs')
        splits[split]=records
        alias=RUN/'data/DanceTrack'/split
        alias.parent.mkdir(parents=True,exist_ok=True)
        alias.symlink_to(DATASET/split,target_is_directory=True)
    if set(splits['train']) & set(splits['val']): raise RuntimeError('train/val overlap')
    mapping=hardware_mapping()
    if SPEC['gpu_safety']['physical_gpu_allowed']!=list(GPU) or any(mapping[i][0]!=UUID[i] for i in GPU):
        raise RuntimeError('GPU physical/PCI/UUID mapping mismatch')
    states={i:target_state(i) for i in GPU}
    packages={n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','scipy','accelerate','einops')}
    free=shutil.disk_usage(RUN).free
    if free<50*2**30: raise RuntimeError('less than50GiB free')
    write(RUN/'input_inventory.json',dict(sequences=splits,train_val_overlap=[],test_read=False,sportsmot_read=False))
    source=ROOT/'scripts/run_s16_b1.py'
    write(RUN/'preflight.json',dict(status='PASS',at=now(),code_commit=git('rev-parse','HEAD'),
        protocol_sha256=sha(PROTOCOL),checkpoint=str(WEIGHT),checkpoint_sha256=sha(WEIGHT),
        upstream_commit=git('rev-parse','HEAD',cwd=UPSTREAM),config_sha256=sha(Path(SPEC['upstream']['upstream_config'])),
        provenance='upstream release claim train40+CrowdHuman, no cryptographic dataset attestation',
        source_s16_b1=sha(source),packages=packages,gpu_states=states,
        physical_pci_uuid_mapping=mapping,disk_free_bytes=free,
        unresolved_scientific_issue='S29 det/newborn .50/.50 conflicts with S16 baseline .30/.60; user clarification requested',
        native_clip_length=30,native_detr_train_frames=4,cuda_started=False))
    shutil.copyfile(PROTOCOL,RUN/'protocol_v1_original.yaml')
    freeze('preparation',('s29_common',),dict(stage='CPU preparation, no CUDA workloads'))
    print('S29 CPU preflight PASS; train40=41796/val25=25508; six UUIDs verified; no test/SportsMOT reads',flush=True)


if __name__=='__main__': prepare()
