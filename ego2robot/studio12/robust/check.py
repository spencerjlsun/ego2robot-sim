"""Check paired reset schedules, every score, frozen weights and all input hashes."""
from stress import *
import itertools,collections
def records(file):
 return list(csv.DictReader((OUT/file).open()))
def timing():
 logs=[read(p)for key in ('stress_runtime_*.json','policy_runtime_*.json')for p in sorted(OUT.glob(key))]
 assert all('end'in r for r in logs)
 start=min(v['start']for v in logs);end=max(v['end']for v in logs)
 duration=(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()
 write(OUT/'runtime.json',dict(start=start,end=end,wall_s=duration,jobs=logs,scope='Start of the first retest through the last simulation. Subtasks overlap.'))
def stress_checks():
 fixed={};shifted={};ids=choose()
 a=records('exp5_stress_trials.csv');assert len(a)==840
 for row in a:
  k=row['id'];i=int(row['draw']);seed=int(row['seed']);name=row['mode']
  assert k in ids and seed==5000+ids.index(k)
  assert row['family']==k.split('_')[1].split('-')[0]
  z=fixed if name=='fixed'else shifted
  assert name in ['fixed','shifted']and(k,i)not in z
  assert int(row['strict'])==int(row['failure']=='')
  if int(row['strict']):assert float(row['min_pad_N'])>.01 and float(row['peak_overlap_mm'])<=3 and int(row['task'])==1 and int(row['unexpected_robot_contacts'])==0
  z[k,i]=row
 assert set(fixed)==set(itertools.product(ids,range(30)))
 assert set(shifted)==set(itertools.product(ids,range(5)))
 for k,u in shifted.items():
  for key in ['dx_mm','dy_mm','second_dx_mm','second_dy_mm','mass_scale','friction_scale']:assert u[key]==fixed[k][key]
 r=read(OUT/'stress_summary.json')
 nominal=r['parity'];assert len(nominal)==24 and all(q['nominal_strict']for q in nominal)
 totals=[]
 for block in nominal:
  k=block['id'];p=D/k
  assert block['sha256']==hashlib.sha256((p/'scene.xml').read_bytes()+(p/'motion.npz').read_bytes()).hexdigest()
  for cond,n,rows in [('fixed',30,fixed),('fixed_paired',5,fixed),('shifted',5,shifted)]:
   trial=[rows[k,i]for i in range(n)]
   totals.append(dict(id=k,mode=cond,n=n,task=sum(int(x['task'])for x in trial),strict=sum(int(x['strict'])for x in trial),continuous=sum(int(x['continuous'])for x in trial),physics_steps=block['steps']*n,mean_contact_fraction=np.mean([float(x['loaded_contact_fraction']) for x in trial])))
 for t in r['groups']:
  aa=[x for x in a if x['mode']==t['mode'] and (t['family']=='all'or x['family']==t['family'])]
  assert len(aa)==t['trials']
  for name in ['task','strict','continuous']:assert sum(int(row[name])for row in aa)==t[name]
 for t in r['comparison']:
  assert t['draws']==120 and t['shifted']-t['fixed']==t['gains']-t['losses']
 table(OUT/'stress_by_clip.csv',totals)
 return dict(nominal_pass=len(nominal),max_qpos_difference=max(q['qpos_max_delta']for q in nominal),fixed_trials=len(fixed),fixed_steps=sum(q['steps']*30 for q in nominal),shifted_trials=len(shifted),shifted_steps=sum(q['steps']*5 for q in nominal),max_shifted_ik_position_residual_mm=max(float(v['max_fk_error_mm'])for v in shifted.values()),max_shifted_ik_angle_residual_rad=max(float(v['max_fk_error_rad'])for v in shifted.values()))
def policy_checks():
 rows=records('policy_trials.csv');assert len(rows)==3000
 reg=[0,1,2,3];seeds=[19,43,97];resets=list(range(50000,50050))
 labels=set(x['episode_id']for x in rows);assert len(labels)==5
 keys={(t['episode_id'],int(t['regime']),int(t['seed']),int(t['test_seed']))for t in rows}
 assert keys==set(itertools.product(labels,reg,seeds,resets))
 assert all(np.isfinite(float(t['final_error_m']))and 0<=float(t['ik_success_rate'])<=1 and (t['motion_valid_success']=='False'or t['task_success']=='True') for t in rows)
 summary=read(OUT/'policy_summary.json')
 for i,t in enumerate(summary['by_regime']):
  assert t['rollouts']==750
  assert t['task_success']==sum(r['task_success']=='True' and int(r['regime'])==i for r in rows)
  assert t['motion_valid']==sum(r['motion_valid_success']=='True' and int(r['regime'])==i for r in rows)
 assert all(x['metric_parity']and x['max_qpos_delta']<1e-10 for x in summary['parity'].values())
 hashes=read(OUT/'frozen_hashes.json');assert len(hashes)==70
 for name,digest in hashes.items():assert hashlib.sha256((Path(__file__).parent/'frozen'/name).read_bytes()).hexdigest()==digest
 return dict(fixture_count=len(labels),frozen_models=60,paired_rollouts=len(rows),relative_reset_indices=[0,49])
if __name__=='__main__':
 totals=dict(**stress_checks(),**policy_checks(),mujoco_version=mj.__version__,numpy_version=np.__version__);timing();write(OUT/'verification.json',totals);print(totals)
