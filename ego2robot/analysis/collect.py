"""Export one numerical record, with trial-level data and the time spent at each stage."""
from headline import *
import shutil,hashlib,os,math,datetime
import numpy as np
R=RESULTS
RELEASE=Path(os.environ.get('STUDY_DEST',ROOT.parent))
TABLES=RELEASE/'paper/tables';DATA=RELEASE/'docs/data'
TABLES.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
def write(p,a):p.write_text(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def save(p,A):
 with p.open('w',newline='')as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in A for k in r)));w.writeheader()
  for r in A:w.writerow({k:json.dumps(x) if isinstance(x,(dict,list)) else x for k,x in r.items()})
def table(name):
 def typed(v):
  if not v:return None
  if v in ('True','False'):return v=='True'
  try:q=float(v)
  except ValueError:return v
  return (int(q)if q.is_integer() else q) if math.isfinite(q) else None
 return [{k:typed(v) for k,v in r.items()} for r in rows(R/(name+'.csv'))]
def evidence():
 out=rows(ROOT/'ledger/costs.csv')+rows(ROOT/'experiments/exp4_costs.csv')
 save(TABLES/'costs.csv',out)
 earlier=rows(ROOT/'inputs/earlier_calls.csv')
 fee=dict(usd=round(sum(float(c['estimated_usd'] or 0)for c in earlier),8),tokens=sum(int(c['total_tokens'] or 0)for c in earlier),calls=sum(bool(c['total_tokens'])for c in earlier),unmetered=sum(not c['total_tokens']for c in earlier))
 save(TABLES/'earlier_calls.csv',earlier)
 approved=manifest()
 for r in approved:
  if r['source_url'].startswith('file:'):r['source_url']=''
 if (ROOT/'corpus/manifest.csv').exists():
  approved=rows(ROOT/'corpus/manifest.csv')
 assert [r['sha256'] for r in approved]==[r['sha256']for r in manifest()]
 save(TABLES/'manifest.csv',approved)
 return fee
def transfer_and_cost():
 s=headline()
 s['revised_clips']=sum(any(t['accepted'] for t in read(f/'history.json')[1:]) for f in EPISODES.iterdir() if f.is_dir())
 targets={x['episode_id']:x['primary_embodiment']for x in manifest()}
 changed=[x for x in table('exp2_cross_embodiment')if targets[x['episode_id']]!=x['target_embodiment']]
 s.update(changed_n=len(changed),changed_pass=sum(d['task_success']for d in changed))
 s.update(exp2=read(R/'exp2_summary.json')['groups'],exp2_totals=read(R/'exp2_summary.json')['overall'],exp2_cap=read(R/'exp2_summary.json')['cap_diagnostic'],exp3=table('exp3_correction'),exp4=table('exp4_agent_ablation'),exp5_robustness=table('exp5_robustness'),native_sensitivity=read(R/'native_sensitivity_summary.json'))
 s['stress_passed']=sum(round(v['draws']*v['pass_rate_pct']/100)for v in s['exp5_robustness'])
 s['stress_total']=sum(v['draws']for v in s['exp5_robustness'])
 s['trace_samples']=len(rows(R/'exp3_traces.csv'));s['aux_trace_samples']=len(rows(R/'exp3_aux_traces.csv'))
 s['conversion_price_usd_per_million']=dict(uncached_input=8,cached_input=.4,generated=40)
 s['base_api_cost_method']='Deduplicated metered attempts for the Max candidate set. Medium and High are added only to the study total. Replaying all six strategies shares the same requests.'
 return s
def native(s):
 v=read(R/'native/verification.json');records=rows(R/'native/validation.csv')
 s.update(motion_n=v['episodes'],motion_frames=v['frames'],arm_samples=v['arm_samples'],motion_ik=sum(int(d['frames'])*float(d['ik_rate'])for d in records)/v['frames'],motion_pass=v['passed'],speed=v['max_linear_m_s'],angular=v['max_angular_rad_s'],joint=v['max_arm_joint_rad_s'],ik_mm=v['ik_error_mm'],radius_min=v['radius_min_m'],radius_max=v['radius_max_m'],min_z=v['z_min_m'])
 return v
def standard(s):
 s.update(exp5_policy=table('exp5_policy'))
 assert len(s['exp5_policy'])==20 and sum(a['rollouts'] for a in s['exp5_policy'])==3000
 rec=rows(R/'exp1_full_135.csv')
 assert len(rec)==s['n'] and sum(d['final_task_success']=='True'for d in rec)==s['strict_post']
 s['photo_percent']=float(np.mean([float(x['background_preservation_ratio'])for x in rec])*100)
 s['failure_modes']=dict(Counter(r['failure_mode'] for r in rec if r['failure_mode']))
 s['projected_frames']=sum(len(read(EPISODES/r['episode_id']/'plate_pixels.json')['observed']) for r in rec)
 s['motion_input']=read(R/'motion.json');assert s['motion_input']['matching']==135
 s['max_jitter']=max(float(x['jitter_px']) for x in rows(R/'motion.csv'))
 for folder,pattern,name,N in [('bc','*/test_*.json','policy_trials',3000),('stress','*.json','stress_trials',720)]:
  data=[]
  for p in sorted((R/'exp5_runs'/folder).glob(pattern)):
   for r in read(p):data.append(dict(episode_id=p.parent.name if folder=='bc' else p.stem,**r))
  assert len(data)==N
  save(TABLES/(name+'.csv'),data)
def stage_times(s,v):
 a=read(R/'exp1_timing.json')
 stages=[{'source_flow':s['motion_input']['wall_s'],'simulation':a['compile_s'],'all_frame_projection':a['projection_s'],'native_trajectory_sweep':s['native_scale']['wall_s'],'gallery_render':v['native_render_batch_union_s'],'gallery_readback':v['validation_runtime_s']},{'transfer':read(R/'exp2_runtime.json')['wall_s'],'native_transfer':read(R/'exp2_native_runtime.json')['wall_s']},{'mechanisms':read(R/'exp3_runtime.json')['wall_s']},{'strategies':read(R/'exp4_runtime.json')['total_wall_s']},{'robustness_and_policy':read(R/'exp5_runtime.json')['wall_s'],'registration_sensitivity':s['native_sensitivity']['timings']['wall_s']}]
 for i,r in enumerate(stages,1):s['t'+str(i)]=sum(r.values())
 s['stage_times_s']=stages
 s['accounting']='Wall seconds added within each experiment. Jobs overlapped. The elapsed window counts overlapping jobs once. Numerical QA and publication are separate.'
 s['stage_sum_s']=sum(sum(r.values())for r in stages)
 s['independent_training_check_s']=read(R/'exp5_numerical_checks.json')['wall_s']
 # Wall window covers execution of the five numbered experiments only.
 start=datetime.datetime.fromisoformat(read(R/'exp5_runtime.json')['start_utc']).timestamp()
 end=max((R/x).stat().st_mtime for x in ('exp5_runtime.json','motion.json','exp1_timing.json','native/verification.json'))
 s['elapsed_s']=end-start
 for k,x in [('start_utc',start),('end_utc',end)]:s[k]=datetime.datetime.fromtimestamp(x,datetime.timezone.utc).isoformat()
def distribute(s):
 write(TABLES/'study.json',s)
 for p in R.glob('*.csv'):
  if p.stem.startswith(('exp','legacy','paired','motion','native_')):shutil.copy2(p,TABLES/p.name)
 for name in ('mask_audit','exp1_summary','exp2_summary','exp3_summary','exp4_summary','exp24_validation','exp2_native_summary','native_scale','native_sensitivity_summary','exp5_numerical_checks','motion','legacy_controls','legacy_mobile','legacy_transfer'):
  p=R/(name+'.json')
  if p.exists():shutil.copy2(p,TABLES/p.name)
 for name in ('validation.csv','verification.json','reproducibility.json','dual_checks.json','tool_contacts.json','tray_contacts.json','object_diagnostics.json','object_index.json'):
  shutil.copy2(R/'native'/name,TABLES/name)
 save(TABLES/'times.csv',[dict(experiment=i,component=k,wall_s=v,extra_api_tokens=0,extra_api_usd=0) for i,d in enumerate(s['stage_times_s'],1)for k,v in d.items()]+[dict(experiment='supplement',component=k,wall_s=s['legacy'][k]['wall_s'],extra_api_tokens=0,extra_api_usd=0)for k in ['mobile','transfer','controls']])
 for p in TABLES.iterdir():
  if p.is_file() and p.suffix in ['.csv','.json'] and p.name!='exp3_aux_traces.csv':shutil.copy2(p,DATA/p.name)
if __name__=='__main__':
 s=transfer_and_cost();v=native(s);standard(s);stage_times(s,v)
 leg={k:read(R/('legacy_'+k+'.json')) for k in ['mobile','controls','transfer']};leg['usage']=evidence()
 s['legacy']=leg
 s['legacy_stage_s']=sum(leg[k]['wall_s'] for k in ['mobile','controls','transfer'])
 distribute(s)
 print(s['elapsed_s'],s['photo_percent'],s['stage_sum_s'])
