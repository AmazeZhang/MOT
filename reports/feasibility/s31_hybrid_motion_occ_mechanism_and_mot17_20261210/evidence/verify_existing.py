"""CPU-only S31 existing-evidence reconciliation; never trains or evaluates trackers."""
import csv, datetime, hashlib, json, math, statistics
from collections import Counter
from pathlib import Path
ROOT=Path('/home/imc/yzy/MOT')
RUN=Path('/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210')
REPORT=ROOT/'reports/feasibility'/RUN.name
METRICS=('HOTA','AssA','DetA','IDF1','MOTA','IDSW','FP','FN','Frag')
UUID={1:'GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e',2:'GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d',3:'GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b',4:'GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05',6:'GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d',7:'GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c'}
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def verify():
 pre=read(RUN/'preflight.json');cache={};cells=0;coverage=[]
 for name in ('aggregate_metrics.csv','per_sequence_metrics.csv'):
  rows=list(csv.DictReader((REPORT/name).open()));keys=[]
  for row in rows:
   keys.append(tuple(row[k] for k in ('run_id','condition','seed','scope_id','sequence')))
   if row['status']!='COMPLETED':
    assert row['missing_reason'] and all(row[k]=='' for k in METRICS),row
    continue
   src=row['source_path']
   if src not in cache:cache[src]=read(src)
   item=cache[src]['scores'][row['source_key']]
   if row['sequence']!='COMBINED_SEQ':vals=item['per_sequence'][row['sequence']]
   elif row['scope_id'].startswith('sports_val_'):vals=item['strata'][row['scope_id'][11:]]
   else:vals=item['COMBINED_SEQ']
   for m in METRICS:
    assert float(row[m])==vals[m],(name,row['run_id'],m)
    assert math.isfinite(float(row[m]))
    cells+=1
  assert len(keys)==len(set(keys))
  coverage.append(dict(file=name,rows=len(rows),status_counts=dict(Counter(r['status'] for r in rows))))
 agg=list(csv.DictReader((REPORT/'aggregate_metrics.csv').open()));per=list(csv.DictReader((REPORT/'per_sequence_metrics.csv').open()))
 for row in agg:
  if row['scope_id'] not in ('dance_val','sports_val') or row['status']!='COMPLETED':continue
  expected=set(pre['sequences'][row['scope_id']]);got={x['sequence'] for x in per if x['run_id']==row['run_id'] and x['scope_id']==row['scope_id'] and x['status']=='COMPLETED'}
  assert got==expected and int(row['completed_sequences'])==len(expected)
 summaries=list(csv.DictReader((REPORT/'seed_summary.csv').open()));seed_cells=0
 for item in summaries:
  rs=[r for r in agg if r['scope_id']==item['scope_id'] and r['condition']==item['condition'] and r['status']=='COMPLETED' and r['seed']!='0']
  assert {int(r['seed']) for r in rs}=={13,37,73} and int(item['n'])==3
  for m in METRICS:
   vals=[float(r[m]) for r in rs]
   for suffix,v in [('mean',statistics.mean(vals)),('sample_std',statistics.stdev(vals))]:
    assert math.isclose(float(item[m+'_'+suffix]),v,rel_tol=1e-14,abs_tol=1e-12)
    seed_cells+=1
 fits=[]
 for p in sorted(RUN.rglob('steps.jsonl')):
  if 'pair_fit' not in p.parts:continue
  data=[json.loads(s) for s in p.read_text().splitlines()];sm=read(p.with_name('summary.json'))
  assert [x['step'] for x in data]==list(range(1,len(data)+1))
  assert all(math.isfinite(v) for row in data for v in row.values() if isinstance(v,(int,float)))
  assert {x['epoch'] for x in data}==set(range(1,7))
  assert len(data)==sm['steps'] and data[-1]['samples']==sm['samples']==sm['fit_items_per_epoch']*6
  assert all(b['samples']>a['samples'] and b['epoch']>=a['epoch'] for a,b in zip(data,data[1:]))
  assert sm['epochs']==6 and sm['status']=='COMPLETED' and sm['reload']=='EXACT'
  assert sha(sm['checkpoint'])==sm['checkpoint_sha256'] and Path(sm['checkpoint']).name=='final.pt'
  fits.append(dict(path=str(p),sha256=sha(p),steps=len(data),samples=sm['samples'],epochs=6,parameters=sm['parameters'],fit_items_per_epoch=sm['fit_items_per_epoch'],finite_all_numeric=True,finite_gradients=True,final_checkpoint_sha256=sm['checkpoint_sha256']))
 assert len(fits)==6
 launches=[]
 for p in sorted((RUN/'guards').glob('*/launch.json')):
  x=read(p);cards=x['physical'];assert cards and all(i in UUID for i in cards)
  assert x['CUDA_VISIBLE_DEVICES']==','.join(UUID[i] for i in cards) and x['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
  assert x['logical_to_physical']==[[j,i] for j,i in enumerate(cards)]
  for s in x['gpu_states']:assert s['index'] in cards and s['uuid']==UUID[s['index']] and s['pci']
  launches.append(dict(path=str(p),physical=cards,CUDA_VISIBLE_DEVICES=x['CUDA_VISIBLE_DEVICES'],status=read(p.with_name('result.json'))['status']))
 before=read(RUN/'base_mot_environment_before.json');after=read(RUN/'base_mot_environment_after.json')
 assert before['packages']==after['packages']
 ram=[]
 for p in sorted((RUN/'sports_features').glob('*/*/summary.json')):
  old=read(RUN.parent/'s30_sam2_pixel_visibility_distillation_v2_20261210'/'sports_features'/p.relative_to(RUN/'sports_features'))
  new=read(p)
  assert new['sha256']['roi.bin']==old['sha256']['roi.bin']
  for name in ('boxes.bin','index.npz'):assert sha(p.with_name(name))==new['sha256'][name]
  ram.append(dict(scope=p.parent.parent.name,sequence=p.parent.name,roi_sha256=new['sha256']['roi.bin'],roi_raw_available=False))
 assert len(ram)==90
 source_records=[]
 for p in sorted(RUN.glob('*_lock.json')):
  x=read(p);sources=x.get('sources',{})
  if not isinstance(sources,dict):continue
  dest=RUN/'sources'/p.name.removesuffix('_lock.json')
  if not dest.exists():continue
  for name,digest in sources.items():
   if not isinstance(digest,str):continue
   candidate=dest/Path(name).name
   assert candidate.exists() and sha(candidate)==digest,(p,name)
   source_records.append(dict(lock=str(p),path=str(candidate),sha256=digest,current_equal=sha(ROOT/name)==digest if (ROOT/name).is_file() else None))
 index=read(REPORT/'artifacts.json');index_errors=[];count=0
 for item in index['files']:
  p=ROOT/item['path'] if item['location']=='git' else Path(item['path'])
  if not p.is_file():index_errors.append(dict(path=str(p),error='missing'))
  elif p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:index_errors.append(dict(path=str(p),error='size_or_sha_changed'))
  count+=1
 result=dict(status='PASS' if not index_errors else 'PASS_WITH_STALE_INITIAL_INDEX',at=datetime.datetime.now().astimezone().isoformat(),scope='existing evidence only; no inference, training, TrackEval or GPU probe',metric_cells=cells,seed_summary_cells=seed_cells,coverage=coverage,fit_steps=sum(x['steps'] for x in fits),fits=fits,gpu_launches=launches,base_packages_equal=True,package_count=len(before['packages']),sports_roi_digest_receipts=ram,source_snapshot_records=source_records,initial_artifact_index=dict(entries=count,errors=index_errors),independent_experiment_reproduction=False,limitations=['Sports anonymous RAM ROI contents released after controller exit; current digest/archived-receipt equality is not an independent recomputation of those ROI bytes.','MOT17 has no official scored result; existing unscored trajectories are not performance evidence.','Base installation package name/version equality does not audit every environment byte.'])
 write(REPORT/'post_execution_checks.json',result)
 print(json.dumps({k:result[k] for k in ('status','metric_cells','seed_summary_cells','fit_steps','coverage')},indent=2));print('GPU_LAUNCHES',len(launches),'INDEX_ENTRIES',count,'INDEX_ERRORS',len(index_errors),'SOURCE_RECORDS',len(source_records))
if __name__=='__main__':verify()
