"""S31 fixed inputs, UUID-only guarded execution, and immutable records."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ID='s31_hybrid_motion_occ_mechanism_and_mot17_20261210'
DATA=Path('/media/imc/data/mot-data')
RUN=DATA/'runs'/ID
REPORT=ROOT/'reports/feasibility'/ID
PROTOCOL=ROOT/'manifests/protocols'/f'{ID}.yaml'
MOT=Path('/home/imc/anaconda3/envs/mot-det/bin/python')
SCORER=DATA/'envs/s01-motip/bin/python'
S30=DATA/'runs/s30_sam2_pixel_visibility_distillation_v2_20261210'
S26=DATA/'runs/s26_yolox_train40_realtime_and_motip_20261209'
S27=DATA/'runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209'
SUBMISSIONS=DATA/'submissions/s31'
GPU=(1,2,3,4,6,7)
UUID={1:'GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e',2:'GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d',3:'GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b',4:'GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05',6:'GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d',7:'GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c'}

def now():return datetime.now().astimezone().isoformat()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def command(module,*args,scorer=False):return [str(SCORER if scorer else MOT),str(ROOT/'scripts'/f'{module}.py'),*map(str,args)]
def freeze(label,choices=None):
    dest=RUN/'sources'/label;dest.mkdir(parents=True,exist_ok=False);sources={}
    for path in sorted((ROOT/'scripts').glob('s31_*.py')):
        shutil.copyfile(path,dest/path.name);sources[str(path.relative_to(ROOT))]=sha(path)
    write(RUN/f'{label}_lock.json',dict(at=now(),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),protocol_sha256=sha(PROTOCOL),sources=sources,choices=choices or {}))
def guard():
    import yaml
    import s26_guard as g
    spec=yaml.safe_load(PROTOCOL.read_text());limits=spec['resource_limits']
    spec['budgets']=dict(hard_stop_wall_hours=limits['max_wall_clock_hours'],hard_stop_gpu_hours=limits['max_total_gpu_hours'],extra_storage_gib_max=limits['max_extra_data_disk_gib'],minimum_remaining_free_gib=50.)
    g.RUN,g.SPEC,g.GPU,g.UUID,g.ENV=RUN,spec,GPU,UUID,str(MOT)
    old_env=g.env_for
    def env(cards=(),extra=None):
        v=old_env(cards,extra);v['PYTHONPATH']=f'{ROOT / "scripts"}:{S26 / "python_deps"}';v['PYTHONUNBUFFERED']='1';return v
    g.env_for=env
    old_storage=g.disk_usage
    def storage(fresh=False):
        v=dict(old_storage(fresh))
        if SUBMISSIONS.exists():v['used_bytes']+=int(subprocess.check_output(['du','-sb',str(SUBMISSIONS)],text=True).split()[0])
        return v
    g.disk_usage=storage
    return g
def worker_device(physical):
    if physical not in GPU or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID[physical] or os.environ.get('CUDA_DEVICE_ORDER')!='PCI_BUS_ID':raise RuntimeError('S31 GPU UUID visibility violation')
    import torch
    if torch.cuda.device_count()!=1:raise RuntimeError('S31 requires one verified allowed GPU per worker')
    torch.cuda.set_device(0);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch.device('cuda:0')
