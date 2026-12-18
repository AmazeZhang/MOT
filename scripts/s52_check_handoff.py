"""Verify S52 repository inputs only. Does not open data or select hardware."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import yaml

if __package__:
    from . import s52_design as rules
else:
    import s52_design as rules

ROOT = Path(__file__).resolve().parents[1]
ID = 's52_neighbor_value_v1_20261218'
PROTOCOL = ROOT / 'manifests/protocols' / (ID + '.yaml')


def require(value, msg):
    if not value:
        raise ValueError(msg)


def check():
    raw = PROTOCOL.read_bytes()
    spec = yaml.safe_load(raw)
    require(spec['protocol_id'] == ID and spec['version'] == '1.0', 'wrong version')
    data = spec['data']
    needed = {spec['task'], data['inventory'], data['split'], data['asset_lock'],
              'scripts/s52_neighbor.py', 'scripts/s52_check_handoff.py', 'scripts/s52_design.py',
              'tests/test_s52_design.py', 'tests/test_s52_neighbor.py', spec['safety']['uuid_source']}
    require(needed <= set(spec['locks']) and len(spec['locks']) == spec['lock_count'], 'incomplete locks')
    for name, h in spec['locks'].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == h, name)
    inv = json.loads((ROOT / data['inventory']).read_text())
    assets = json.loads((ROOT / data['asset_lock']).read_text())
    split = yaml.safe_load((ROOT / data['split']).read_text())
    train, val = inv['train'], inv['val']
    fit, dev = (set(split[k]['sequences']) for k in ('motion_train', 'motion_dev'))
    require(len(fit) == 32 and len(dev) == 8 and not fit & dev and fit | dev == set(train), 'dev split')
    require(len(val) == 25 and set(val).isdisjoint(train), 'val split')
    require({f'{k}/{s}': r['frames'] for k in ('train', 'val') for s,r in inv[k].items()}
            == {k: v['frames'] for k,v in assets['cache'].items()}, 'cache list mismatch')
    require(assets['detector_checkpoint']['sha256'] == data['detector_sha256'], 'detector mismatch')
    require(data['dev_frames'] == {s: train[s]['frames'] for s in dev}, 'dev frame list')
    require(sorted(inv['calibration']) == sorted(train)[::8], 'full calibration membership')
    require(inv['calibration'] == {s:[train[s]['frames']-127,train[s]['frames']] for s in inv['calibration']},
            'bad tail endpoints')
    require({s:b for s,b in inv['calibration'].items() if s in fit} == data['dev_training_tails']
            and len(data['dev_training_tails']) == 4, 'four tails')
    require(sum(train[s]['frames'] for s in fit)-512 == 33719 and
            sum(x['frames'] for x in train.values())-640 == 41156, 'training coverage')
    grid = spec['calibration']['grid']
    trials = {(w,h,l) for w,h,l in product(grid['appearance'],grid['high'],grid['low']) if l<=h}
    require(len(trials) == 27, 'bad grid')
    counts = {}
    for stage in ('dev8', 'bridge', 'confirm'):
        keys = list(rules.matrix(stage))
        require(len(keys) == len(set(keys)), 'duplicate key')
        seq = data['dev_frames'] if stage == 'dev8' else {s:v['frames'] for s,v in val.items()}
        auto = sum(k[3] == 'AUTO' for k in keys)
        fits = len({k[:2] for k in keys})
        counts[stage] = dict(fits=fits, auto=auto, fixed=len(keys)-auto, trials=auto*len(trials),
                             videos=len(keys)*len(seq), frames=len(keys)*sum(seq.values()))
        stage_spec = spec['matrix'][stage]
        require(counts[stage] == stage_spec['counts'], stage + ' coverage')
        require(sorted({k[0] for k in keys}) == stage_spec['seeds'] and
                set(stage_spec['arms']) == {k[1] for k in keys} and
                set(stage_spec['fixed_arms']) == {k[1] for k in keys if k[3]=='FIXED'}, stage + ' keys')
        q = stage_spec['queries']
        require(stage_spec['steps'] == 6*((q+2)//3) and stage_spec['exposure'] == 6*q, 'training steps')
    safety = spec['safety']
    gpus = yaml.safe_load((ROOT / safety['uuid_source']).read_text())['gpu_safety']['six_gpu_uuids']
    require(safety['allowed'] == sorted(gpus) == [1,2,3,4,6,7] and len(set(gpus.values())) == 6
            and safety['forbidden'] == [0,5], 'physical allowlist mismatch')
    require(spec['budget']['wall_minutes'] == 720 and spec['budget']['GPUh'] == 54, 'wrong overnight cap')
    return dict(status='PASS_REPO_ONLY', protocol_sha256=sha256(raw).hexdigest(),
                files=len(spec['locks']), counts=counts)


if __name__ == '__main__':
    print(json.dumps(check(),sort_keys=True))
