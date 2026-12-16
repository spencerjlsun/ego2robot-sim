"""Verify lineage from raw video through model calls, robot programs and video streams."""
import os,time,sys,hashlib,json,csv
from collections import defaultdict,Counter
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from agent.astra_client import dump,rebuild_ledger_csv,digest,MODEL
R=ROOT/'results'
def read(p):return json.loads(p.read_text())
def filehash(p):return digest(p.read_bytes())
def csvout(name,rows):
 with (R/(name+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wall(k):return read(R/(k+'.json'))['wall_s']
def utc(t):return datetime.fromtimestamp(float(t),timezone.utc).isoformat()
def epoch(t):return datetime.fromisoformat(t).timestamp()
def stats(calls):
 def count(k):return sum(c[k] or 0 for c in calls)
 u,c,o=count('uncached_input_tokens'),count('cached_input_tokens'),count('output_tokens')
 assert u+c+o==count('total_tokens')
 assert abs(count('est_cost_usd')-(8*u+.4*c+40*o)/1e6)<1e-6
 return dict(attempts=len(calls),metered=sum(v['total_tokens']is not None for v in calls),success=sum(bool(v['parsed'])for v in calls),usd=round(count('est_cost_usd'),8),tokens=u+c+o,cached=c,uncached=u,generated=o,api_s=round(count('elapsed_s'),4),span_s=max(epoch(v['end'])for v in calls)-min(epoch(v['start'])for v in calls))
def audit():
 calls=rebuild_ledger_csv()
 assert all(x['end'] for x in calls)
 by=defaultdict(list)
 for c in calls:
  if c['parsed']:
   assert c['response_model']==MODEL and c['response_effort']==c['requested_effort'] and c['http_status']==200 and c['total_tokens']>0
  by[c['episode_id'],c['stage'],c['requested_effort']].append(c)
  assert c['model']==MODEL
 manifest=list(csv.DictReader((ROOT/'corpus/manifest.csv').open()));assert len(manifest)==135
 paired=read(ROOT/'inputs/matched.json')['exp4']
 assert len(by)==len(manifest)*2+2*len(paired)
 chain=[];allids=set();controls=set();worlds=set()
 for r in manifest:
  k=r['episode_id'];root=R/'inference';a=read(root/'max'/(k+'.json'));b=read(root/'review'/(k+'.json'))
  v=R/'native/episodes'/k;sim=R/'exp1_episodes'/k;frames=ROOT/'inputs/frames'/k
  spec=read(sim/'SelectiveWorldSpec.json');result=read(sim/'result.json')
  m=read(v/'task_analysis.json');g=read(v/'scene_plan.json')
  assert a['call_ids']==result['call_ids'],k
  assert a['observation']==spec['observation'] and a['signature']==b['main_signature']==m['inference_signature']==spec['signature']==g['source_signature']==result['signature']
  assert r['sha256']==filehash(ROOT/'corpus'/r['local_path'])==a['source_sha256']==result['source_sha256']==m['sha256']
  assert filehash(frames/'contact.jpg')==a['image_sha256']
  assert [filehash(frames/n)for n in ['ref.jpg','held.jpg']]==b['image_sha256']
  assert g['review_ids']==b['call_ids'] and m['source_interval']==[0,int(r['frames'])-1]
  ids={};group=[]
  for stage,effort in [('registration','max'),('review','max')]+([('matched','high'),('matched','medium')] if k in paired else []):
   run=by[k,stage,effort];z=read(root/('review'if stage=='review' else effort)/(k+'.json'))
   assert not set(z['call_ids'])&allids
   if stage!='review':
    prompt=(ROOT/'agent/system_prompt.txt').read_text()
    assert z['signature']==digest((prompt+json.dumps(z['request'],sort_keys=True)+z['image_sha256']+effort).encode()),k
   else:
    assert len(set(z['request']['test_frames']))==6 and set(z['request']['test_frames']).isdisjoint(a['request']['frame_indices'])
   assert any(x['parsed']and x['call_id']==z['call_ids'][-1] for x in run)
   allids.update(z['call_ids']);ids[stage if stage!='matched'else effort]=z['call_ids'][-1]
   if stage!='matched':group+=run
  line=dict(episode_id=k,source_sha256=r['sha256'],registration_call=ids['registration'],review_call=ids['review'],medium_call=ids.get('medium',''),high_call=ids.get('high',''),first_frame=0,last_frame=m['source_frames']-1,**stats(group))
  for name,p in [('observation',root/'max'/(k+'.json')),('review',root/'review'/(k+'.json')),('world',sim/'world_spec.json'),('commands',sim/'commands.json'),('trace',sim/'trace.npz'),('plan',v/'scene_plan.json'),('joints',v/'replay.npz'),('eef',v/'eef_trajectory.json'),('object',v/'objects.npz'),('human',v/'human.mp4'),('robot',v/'robot_reconstructed.mp4'),('wide',v/'wide.mp4'),('comparison',v/'comparison_orig_vs_robot.mp4')]:
   line[name+'_sha256']=filehash(p)
  for f in (sim/'trace.npz', v/'replay.npz', v/'objects.npz'):
   with np.load(f,allow_pickle=False)as file:
    for name,x in file.items():
     if x.dtype.kind=='f' and not np.isfinite(x).all():raise ArithmeticError((f.name,k,name))
  controls.add(line['commands_sha256']);worlds.add(line['world_sha256']);chain.append(line)
 assert len({q['plan_sha256']for q in chain})==len({q['joints_sha256']for q in chain})==135
 winners={row[k] for row in chain for k in ('registration_call','review_call','medium_call','high_call')if row[k]}
 assert len(winners)==330
 csvout('selection',[dict(call_id=c['call_id'],episode_id=c['episode_id'],stage=c['stage'],effort=c['requested_effort'],selected=c['call_id']in winners,parsed=c['parsed'],usd=c['est_cost_usd'],tokens=c['total_tokens'],reason=('accepted'if c['call_id']in winners else c['error_type']or'overlap'))for c in calls])
 csvout('lineage',chain)
 info=dict(primary_episodes=len(chain),distinct_scene_plans=len(set(q['plan_sha256']for q in chain)),distinct_native_q=len(set(q['joints_sha256']for q in chain)),distinct_dynamics_commands=len(controls),distinct_dynamics_worlds=len(worlds),referenced_attempts=len(allids),other_attempts=[x['call_id']for x in calls if x['call_id']not in allids])
 dump(R/'lineage_summary.json',info)
 groups={'registration':[c for c in calls if c['stage']=='registration'],'review':[c for c in calls if c['stage']=='review'],'medium':[c for c in calls if c['requested_effort']=='medium'],'high':[c for c in calls if c['requested_effort']=='high']}
 summary={k:dict(stats(v),selected=sum(c['call_id']in winners for c in v))for k,v in groups.items()}
 main=stats(groups['registration']+groups['review']);total=stats(calls)
 csvout('usage_by_stage',[dict(stage=k,**e)for k,e in summary.items()])
 counts=dict(**main,**{'total_'+k:v for k,v in total.items()},review_usd=summary['review']['usd'],review_tokens=summary['review']['tokens'],review_calls=summary['review']['attempts'],extra_usd=round(total['usd']-main['usd'],9),extra_tokens=total['tokens']-main['tokens'],stage_costs=summary,model=MODEL,effort='max',conversion_price_usd_per_million=dict(input=8,cached=.4,output=40))
 return counts
def timing(a):
 motion=read(R/'motion.json');first=motion['start']
 nv=read(R/'native/verification.json');t4=read(R/'exp4_runtime.json')
 native_end=max(v['start_unix']+v['wall_s'] for v in [read(p)for p in (R/'native').glob('run_*.json')])
 durations=dict(t1=native_end-first,t2=wall('exp2_runtime')+wall('exp2_native_runtime'),t3=wall('exp3_runtime'),t4=t4.get('total_wall_s',t4['wall_s']),t5=wall('exp5_runtime'))
 finished=max(p.stat().st_mtime for p in [R/'native/verification.json',R/'exp2_native_summary.json',R/'exp2_summary.json',R/'exp3_summary.json',R/'exp4_agent_ablation.csv',R/'exp5_policy.csv',R/'exp5_robustness.csv',R/'native_sensitivity_all_summary.json',R/'native/tool_contacts_summary.json',R/'holdout.json'])
 stages=[dict(experiment=k,wall_s=v) for k,v in durations.items()]
 for k in ['legacy_controls','legacy_mobile','legacy_transfer']:stages.append(dict(experiment=k,wall_s=wall(k)))
 stages.extend([dict(experiment='flow',wall_s=motion['wall_s']),dict(experiment='render_active_union',wall_s=nv['native_render_batch_union_s'])])
 csvout('times',stages)
 # Extra earlier runs overlap other jobs. They are part of actual elapsed time.
 reruns={key:read(ROOT/'logs'/src)['wall_s']for key,src in [('station_alignment_check','exp2_first/exp2_runtime.json'),('native_input_version_check','exp2_native_first/timing.json')]if (ROOT/'logs'/src).exists()}
 a.update(other_transfer_runs_s=reruns,**durations,stage_sum_s=sum(durations.values()),start_utc=utc(first),end_utc=utc(finished),elapsed_s=finished-first,stage_times_s={r['experiment']:r['wall_s']for r in stages},timing_scope='Experiment 1 spans source decoding through the last encoded episode, including concurrent API work. 2 sums both transfer blocks. 3 to 5 measure local evaluation. Elapsed is the interval through verification. Stage intervals overlap.')
 dump(R/'accounting.json',a)
if __name__=='__main__':
 summary=audit()
 if '--audit-only'not in sys.argv:timing(summary)
 print(json.dumps(summary,indent=2))
