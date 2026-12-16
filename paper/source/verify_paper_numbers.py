"""Read-only study audit from exported observations. No simulator or network needed."""
from pathlib import Path
import csv, json, hashlib, math, runpy, tempfile, shutil,statistics
from collections import Counter
P=Path(__file__).resolve().parent
T=P.parent/'tables'
def read(name):return json.loads((T/(name+'.json')).read_text())
def rows(name,n=None):
 with (T/(name+'.csv')).open()as f:raw=list(csv.DictReader(f))
 if n is not None:assert len(raw)==n,(name,len(raw),n)
 return raw
def close(a,b):
 assert math.isclose(float(a),float(b),rel_tol=1e-7,abs_tol=1.e-8),(a,b)
def flag(v):return str(v).lower()in ('true','1','1.0')
def total(r,k):return sum(float(x[k] or 0)for x in r)
def count(r,k):return sum(flag(x[k]) for x in r)
def audit():
 s=read('study')
 cohort=rows('manifest',135)
 assert len({x['episode_id']for x in cohort})==135
 assert all(not x['source_url'].startswith(('file:', '/')) for x in cohort)
 pa=rows('paired',135);main=rows('exp1_full_135',135)
 assert [x['episode_id']for x in main]==[x['episode_id'] for x in pa]==[x['episode_id']for x in cohort]
 for endpoint in ('strict','physics'):
  for when in ('pre','post'):
   k=endpoint+'_'+when
   assert s[k]==count(pa,k)
  assert all(int(d[endpoint+'_pre'])<=int(d[endpoint+'_post'])for d in pa)
 assert s['strict_post']==count(main,'final_task_success')
 assert s['strict_pre']==count(main,'initial_task_success')
 close(100*total(main,'background_preservation_ratio')/len(main),s['photo_percent'])
 assert count(rows('motion',135),'match')==135
 for i in ('frames','ik_ok','passed','initial_pass','speed_ok','before_speed_ok'):
  fresh=rows('native_scale',135)
  assert s['native_scale'][i]==(total(fresh,i) if i in ('frames','ik_ok') else count(fresh,i))
 g=rows('validation',32)
 assert total(g,'frames')==s['motion_frames'] and sum(int(x['frames'])*int(x['arms'])for x in g)==s['arm_samples']
 assert count(g,'motion_check')==s['motion_pass']
 assert all(x['match']for x in read('reproducibility')) and len(read('reproducibility'))==32
 for key,k in [('speed','max_linear_m_s'),('angular','max_angular_rad_s'),('joint','max_arm_joint_rad_s'),('ik_mm','ik_error_mm')]:close(max(float(x[k])for x in g),s[key])
 cross=rows('exp2_cross_embodiment',88);cap=rows('exp2_cap_supplement',4)
 assert count(cross,'task_success')==s['exp2_totals']['passed']
 assert count(cap,'task_success')==s['exp2_cap']['passed']
 source={r['episode_id']:r['primary_embodiment']for r in cohort}
 changed=[x for x in cross if x['target_embodiment']!=source[x['episode_id']]]
 assert len(changed)==s['changed_n'] and count(changed,'task_success')==s['changed_pass']
 pairs=rows('exp2_native_transfer',80)
 for ref,k in [(True,'references'),(False,'transfers')]:
  subset=[x for x in pairs if flag(x['reference'])==ref]
  t=s['exp2_native'][k]
  assert len(subset)==t['n']and count(subset,'motion_check')==t['passed']
  assert total(subset,'ik_ok')==t['ik_ok'] and total(subset,'frames')==t['frames']
 mechs=rows('exp3_correction',21)
 assert len({x['mechanism'] for x in mechs})==7
 assert len(rows('exp3_traces'))==s['trace_samples']
 assert len(rows('exp3_aux_traces'))==s['aux_trace_samples']
 for a,b in zip(mechs,s['exp3']):
  assert a['variant']==b['variant'] and flag(a['task_success'])==b['task_success']
  for k,v in b.items():
   if type(v) in (float,int):close(a[k],v)
 cfg=rows('exp4_agent_ablation',6);ep=rows('exp4_per_episode',180)
 for a,b in zip(cfg,s['exp4']):
  r=[x for x in ep if x['variant']==a['variant']]
  assert len({x['episode_id']for x in r})==len(r)==30
  for k,j in [('physics_success','physics_success_rate'),('strict_pass','strict_pass_rate'),('usd','mean_usd_per_episode'),('total_tokens','mean_total_tokens')]:
   close(total(r,k)/30,b[j]);close(a[j],b[j])
 ledger=rows('costs',408);assert len(set(d['call_id']for d in ledger))==len(ledger)
 for prefix,z in [('',[x for x in ledger if x['requested_effort']=='max']),('total_',ledger)]:
  tok=total(z,'total_tokens');usd=total(z,'est_cost_usd')
  close(tok,s[prefix+'tokens']);close(usd,s[prefix+'usd'])
  close((total(z,'uncached_input_tokens')*8+total(z,'cached_input_tokens')*.4+total(z,'output_tokens')*40)/1e6,usd)
  assert sum(bool(c['total_tokens'])for c in z)==s[prefix+'metered']
 close(total(main,'est_cost_usd'),s['usd'])
 stress=rows('stress_trials',720);assert count(stress,'task_success')==s['stress_passed']
 for r in s['exp5_robustness']:
  z=[x for x in stress if source[x['episode_id']]==r['embodiment']]
  assert len(z)==90;close(count(z,'task_success')/len(z)*100,r['pass_rate_pct'])
 trials=rows('policy_trials',3000)
 assert len({(x['episode_id'],x['regime'],x['seed'],x['test_seed'])for x in trials})==3000
 for j,x in enumerate(s['exp5_policy']):
  group=[a for a in trials if a['episode_id']==x['episode_id']and int(a['regime'])==j%4]
  assert len(group)==x['rollouts']==150
  per=[count([v for v in group if v['seed']==key],'task_success')/50 for key in sorted({v['seed']for v in group})]
  assert len(per)==3
  close(statistics.mean(per),x['mean_success_rate']);close(statistics.pstdev(per),x['std_across_seeds'])
 shifts=rows('native_sensitivity_runs',1920)
 for key,kind in zip(dict.fromkeys(a['method']for a in shifts),['fixed_q','retarget_ik']):
  z=[x for x in shifts if x['method']==key]
  assert len(z)==960 and count(z,'motion_pass')==s['native_sensitivity'][kind]['motion_pass']
 calls=rows('earlier_calls')
 close(total(calls,'estimated_usd'),s['legacy']['usage']['usd'])
 assert total(calls,'total_tokens')==s['legacy']['usage']['tokens']
 assert count(rows('legacy_transfer',2),'simulation_passed')==s['legacy']['transfer']['passed']
 assert len(rows('legacy_mobile_views'))==s['legacy']['mobile']['views']
 timing=rows('times')
 for i in range(1,6):close(total([x for x in timing if x['experiment']==str(i)],'wall_s'),s['t'+str(i)])
 close(total([x for x in timing if x['experiment']=='supplement'],'wall_s'),s['legacy_stage_s'])
 assert not total(timing,'extra_api_tokens') and not total(timing,'extra_api_usd')
 with tempfile.TemporaryDirectory()as td:
  d=Path(td);(d/'tables').symlink_to(T,target_is_directory=True);(d/'source').mkdir()
  path=d/'source/facts.py';shutil.copy(P/'facts.py',path);runpy.run_path(str(path))
  assert (path.with_suffix('.tex')).read_bytes()==(P/'facts.tex').read_bytes()
 docs=T.parents[1]/'docs'
 if docs.is_dir():
  body=(docs/'study-data.js').read_text().strip()
  assert json.loads(body.splitlines()[0].removeprefix('window.STUDY=').rstrip(';'))==s
  for p in T.iterdir():
   q=docs/'data'/p.name
   if q.is_file():assert q.read_bytes()==p.read_bytes(),p.name
  assert (docs/'Ego2Robot_Paper.pdf').read_bytes()==(P/'Ego2Robot_Paper.pdf').read_bytes()
 print('PASS   135 paired episodes, 32 native sequences, 88+4 dynamics and 80 native pairs, 21 mechanism trials, 180 matched strategy evaluations, 720 perturbations, 3000 closed-loop tests, 960 registration pairs, ledgers, paper and site.')
if __name__=='__main__':audit()
