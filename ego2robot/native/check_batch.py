"""Decode all four streams once per render. Recompute FK and robot constraints from disk."""
from validate import *
from scale import audit
from object_tracks import objects
import hashlib,sys,traceback
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def finalize(records,scaled):
 results=[records[k]['validation']for k in CASES]
 # Include rejected and retried calls even when they ran on a prior worker.
 calls=list(csv.DictReader((ROOT/'ledger/costs.csv').open()))
 for row in results:
  fees=[c for c in calls if c['episode_id']==row['episode'] and c['stage']in ('registration','review')]
  row.update(api_tokens=sum(int(x['total_tokens'] or 0)for x in fees),api_usd=round(sum(float(x['est_cost_usd'] or 0)for x in fees),9))
 csvdump(OUT/'validation.csv',results)
 files=[OUT/('run_'+k+'.json')for k in CASES];logs=[read(f)for f in files]
 starts=[a['start_unix']for a in logs];ends=[a['start_unix']+a['wall_s']for a in logs]
 intervals=sorted(zip(starts,ends));active=0;last=-np.inf
 for a,b in intervals:active+=max(0,b-max(last,a));last=max(last,b)
 summary=dict(protocol='Forward kinematics from recorded joint states. Native geometry, world and base velocities, 1 mm table and self-penetration threshold. Scripted object trajectories.',episodes=len(results),passed=sum(int(r['motion_check'])for r in results),frames=sum(r['frames']for r in results),arm_samples=sum(r['frames']*r['arms']for r in results),decoded_frames=sum(r['decoded_frames']for r in results),decoded_videos=len(results)*4,fps=20,ik_rate_min=min(r['ik_rate']for r in results),native_first_to_last_render_s=max(ends)-min(starts),native_render_batch_union_s=active,episode_worker_s=sum(r['wall_s']for r in results),validation_worker_s=sum(v['elapsed']for v in records.values()))
 for key in ['max_linear_m_s','max_angular_rad_s','max_arm_joint_rad_s','radius_max_m','ik_error_mm','ik_error_rad','max_native_overlap_mm']:summary[key]=float(max(r[key] for r in results))
 for key in ['z_min_m','radius_min_m']:summary[key]=float(min(r[key]for r in results))
 write(OUT/'verification.json',summary)
 write(OUT/'object_index.json',dict(layout='Frame-major. Body 0 is the primary, later bodies in the order in scene_plan.json. Contact flags record commanded closure.',cases=[records[k]['bodies']for k in CASES]))
 rows=[scaled[k]['row']for k in CASES]
 csvdump(ROOT/'results/native_scale.csv',rows)
 write(ROOT/'results/native_scale.json',dict(worker_s=sum(x['elapsed']for x in scaled.values()),n=len(rows),**{k:int(sum(x[k]for x in rows)) for k in ['initial_frames','frames','ik_ok','before_speed_ok','speed_ok','initial_pass','passed']}))
 print(summary)
def one(k):
 t=time.time();path=OUT/'episodes'/k;res=validate(k);bodies=objects(k)
 calls=read(ROOT/'results/exp1_episodes'/k/'result.json')['call_ids']+read(ROOT/'results/inference/review'/(k+'.json'))['call_ids']
 ledger=[read(ROOT/'ledger/raw_calls'/(x+'.json'))for x in calls]
 res.update(api_tokens=sum(x['total_tokens'] or 0 for x in ledger),api_usd=sum(x['est_cost_usd']or 0 for x in ledger))
 return dict(validation=res,bodies=bodies,version=sha(path/'validation.json'),elapsed=time.time()-t)
def main():
 (OUT/'scale').mkdir(parents=True,exist_ok=True)
 manifest={r['episode_id']:r for r in csv.DictReader(open(ROOT/'corpus/manifest.csv'))}
 fail=set()
 while True:
  verified={};scaled={};progress=0
  for k in CASES:
   for kind,source,target in [('motion',OUT/'episodes'/k/'validation.json',OUT/'validation_records'/(k+'.json')),('scale',ROOT/'results/exp1_episodes'/k/'result.json',OUT/'scale_records'/(k+'.json'))]:
    if not source.exists() or (k,kind)in fail:continue
    try:
     version=sha(source)
     if target.exists() and read(target)['version']==version:state=read(target)
     else:
      t=time.time()
      if kind=='motion':state=one(k)
      else:state=dict(row=audit(manifest[k]),version=version,elapsed=time.time()-t)
      write(target,state);progress+=1
     (verified if kind=='motion'else scaled)[k]=state
    except Exception:fail.add((k,kind));print('ERROR',k,kind,flush=True);traceback.print_exc()
  if progress:print('verified',len(verified),len(scaled),flush=True)
  if len(verified)==len(scaled)==len(CASES):finalize(verified,scaled);break
  if '--watch'not in sys.argv or len(verified)+len(scaled)+len(fail)==2*len(CASES):break
  time.sleep(12)
if __name__=='__main__':main()
