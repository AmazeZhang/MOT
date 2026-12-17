"""CPU-only S49 frozen-source, dependency, reference and input validation."""
from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys
import time

import yaml

from s47r_common import DANCE_TRAIN_ROOT, METRICS_9, S26_DET_CKPT, S26_DET_TRAIN, S36_CACHE_TRAIN, S40_MIX_FIT, SCORE_PY, TRACKEVAL_ROOT, now, read_json, seq_info, sha256_file, write_json
from s47r_stage_a0 import _check_blob_or_lf_lock,_env_package_versions
from s48_stage_a import check_gpu_inputs,verify_old_sources
from s49_engine_hooks import execution_sources
from s49_runtime import OLD, OLD_REPORT, ROOT, config, rehash
from s49_vector import fixtures


def main(folder):
    start=time.monotonic()
    assert __debug__
    spec=config()
    parent_path=ROOT/spec['paths']['parent']
    parent=yaml.safe_load(parent_path.read_bytes())
    parent_locks={k:_check_blob_or_lf_lock(k,v) for k,v in parent['locks'].items()}
    locks={k:_check_blob_or_lf_lock(k,v) for k,v in spec['locks'].items()}
    assert rehash(OLD_REPORT,{f['path']:f for f in read_json(OLD_REPORT/'artifacts.json')['files']})==99
    old=verify_old_sources()
    assert spec['data']['frame_counts']==parent['data']['frame_counts']
    assert parent['factorial']['S4']==[1,1,0]
    assert sha256_file(S26_DET_CKPT)==parent['data']['detector_sha256']
    assert sha256_file(S40_MIX_FIT)==parent['data']['mix_fit_sha256']
    assert float(read_json(S40_MIX_FIT)['analytic']['MIX']['clamped_alpha'])==0.9076528040395438
    for seq,count in spec['data']['frame_counts'].items():
        row=old['per_seq_locks_8'][seq]
        assert seq_info(seq)[2]==row['seq_len']==count
        assert sha256_file(DANCE_TRAIN_ROOT/seq/'seqinfo.ini')==row['seqinfo_sha256']
        assert read_json(S26_DET_TRAIN/seq/'summary.json')['gt_read'] is False
        for name,key in [('summary.json','s26_summary_sha256'),('index.npz','s26_index_sha256'),('boxes.bin','s26_boxes_sha256')]:
            assert sha256_file(S26_DET_TRAIN/seq/name)==row[key],(seq,name)
        assert sha256_file(S36_CACHE_TRAIN/f'{seq}.npz')==row['s36_cache_sha256']
    gpu_inputs=check_gpu_inputs(old,parent)
    assert gpu_inputs['eligible']
    score_env=_env_package_versions(SCORE_PY)
    evaluator=subprocess.check_output(['git','rev-parse','HEAD'],cwd=TRACKEVAL_ROOT.parent,text=True).strip()
    assert score_env==old['env_versions']['score_env'] and evaluator==parent['data']['trackeval_parent']
    assert not subprocess.check_output(['git','diff','HEAD','--','TrackEval'],cwd=TRACKEVAL_ROOT.parent,text=True).strip()
    all_old=read_json(OLD_REPORT/'evidence/scores_all_34_compact.json')
    assert all_old==read_json(OLD/'stage_c/scores_all_34.json')
    ref_names=spec['decision']['historical_each']
    prediction_lock=read_json(OLD_REPORT/'evidence/prediction_lock.json')['prediction_sha256']
    hashes={}
    refs={}
    s4_inputs={}
    p_lock=read_json(OLD_REPORT/'evidence/prediction_lock.json')
    for seq in spec['data']['frame_counts']:
        c=f'S4/{seq}.npz'; l=f'S4/{seq}_ledger.json.gz'
        assert sha256_file(OLD/'stage_b/caches'/c)==p_lock['cache_sha256'][c]
        assert sha256_file(OLD/'stage_b/ledgers'/l)==p_lock['ledger_sha256'][l]
        s4_inputs[seq]={'cache_sha256':p_lock['cache_sha256'][c],'ledger_sha256':p_lock['ledger_sha256'][l]}
    parameters=[k for k in METRICS_9]
    for name in ref_names:
        refs[name]=all_old['scores'][name]
        for seq in spec['data']['frame_counts']:
            file=f'{name}/{seq}.txt'
            assert sha256_file(OLD/'stage_b/predictions'/file)==prediction_lock[file]
            hashes[file]=prediction_lock[file]
        assert set(refs[name]['per_sequence'])==set(spec['data']['frame_counts'])
    counts=[0,0]
    for idx,filename in enumerate(('aggregate_metrics.csv','per_sequence_metrics.csv')):
        with (OLD_REPORT/filename).open(newline='') as h:
            for row in csv.DictReader(h):
                name=row['condition']
                if name not in refs: continue
                assert row['status']=='COMPLETED'
                wanted=refs[name]['COMBINED_SEQ'] if idx==0 else refs[name]['per_sequence'][row['sequence']]
                assert all(float(row[k])==wanted[k] for k in parameters)
                counts[idx]+=1
    assert counts==[4,32] and len(hashes)==32
    write_json(folder/'input_lock.json',{'protocol_locks':locks,'parent_protocol_locks':parent_locks,
       'S4_history_by_sequence':s4_inputs,'reference_prediction_hashes':hashes,'reference_scores':refs,
       'images':gpu_inputs,'score_env':score_env,'trackeval':evaluator,'gt_read':False})
    one,two=execution_sources()
    for filename,text in [('instrumented_propagation.py',one),('instrumented_rollout.py',two)]:
        compile(text,filename,'exec'); (folder/filename).write_text(text)
    out=subprocess.check_output(['python3','-B','-m','unittest','discover','-s','tests','-p','test_s49_ownership.py','-q'],cwd=ROOT,stderr=subprocess.STDOUT,text=True)
    write_json(folder/'fixtures.json',{'reference_tests':out,'vector':fixtures()})
    write_json(folder/'summary.json',{'status':'PASS','gt_read':False,'at':now(),'seconds':time.monotonic()-start,
       'reference_metric_rows':sum(counts),'reference_hashes':len(hashes),'locks':len(locks),'parent_locks':len(parent_locks)})
    print(read_json(folder/'summary.json'),flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]))
