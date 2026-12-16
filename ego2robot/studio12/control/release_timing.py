"""Compare shared and separate jaw release timing on the 18 new dual-arm packing trials.

Keep the same two prescribed 7-axis joint paths, scene, force-limited jaw law,
closing phases, release pulse shapes, open widths and simulated duration.
Only translate the opening pulses in time, starting both at the first planned
onset, their midpoint or the second planned onset. Matched timing preserves
each hand's own onset. The object-state test is independent of release order.
"""
from pathlib import Path
import sys,os,argparse,time,json,hashlib
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor
from functools import partial
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'robust'))
import stress
from pre_spline import recover
import numpy as np
from scipy.spatial.transform import Rotation
MODES=['shared_first','shared_midpoint','shared_last','independent']
def evaluate(s,q,v,force,stats,supp):
 m=s.m;finish=slice(-12,None)
 extents=np.array([m.geom('bin_'+x+'1').pos[i]-m.geom('bin_'+x+'1').size[i] for i,x in enumerate('xy')])
 center=m.body('obj_bin').pos[:2];height=m.geom('bin_x0').pos[2]+m.geom('bin_x0').size[2]
 assert 0.04<height<.09 and (extents>.04).all()
 outputs={}
 for i,obj in enumerate(s.names):
  assert obj in ('obj_sponge','obj_tube')
  kind=obj[4:];off=18+7*i;rate=18+6*i;pos=q[finish,off:off+3]
  R=Rotation.from_quat(np.roll(q[finish,off+3:off+7],-1,axis=-1)).as_matrix()
  if kind=='sponge':footprint=np.abs(R)@m.geom('yellow_foam').size
  else:
   radius,half=m.geom('tube_barrel').size[:2]
   footprint=half*np.abs(R[:,:,0])+radius*np.sqrt(np.maximum(0,1-R[:,:,0]**2))
  margin=np.min(extents-np.abs(pos[:,:2]-center)-footprint[:,:2])
  mask=supp[finish,i];supported=np.all(mask&1)
  contained=margin>=-.001 and (pos[:,2]-footprint[:,2]).max()<height and supported
  vel=np.linalg.norm(v[finish,rate:rate+3],axis=-1).max()
  omega=np.linalg.norm(v[finish,rate+3:rate+6],axis=-1).max()
  stable=vel<.01 and omega<.1
  outputs.update({kind+'_inside':bool(contained),kind+'_settled':bool(stable),kind+'_min_margin_mm':float(1000*margin),
       kind+'_peak_end_speed_m_s':float(vel),kind+'_peak_end_omega_rad_s':float(omega),kind+'_supported':bool(supported)})
 free=force[-12*32:].max()<.01
 task=bool(free and all(outputs[k+'_inside'] and outputs[k+'_settled']for k in ('tube','sponge')))
 return dict(task_pass=task,contact_pass=bool(task and stats[1]==0 and stats[0]<=.003),released=bool(free),
  inside_count=sum(outputs[k+'_inside'] for k in ('tube','sponge')),peak_overlap_mm=float(1000*stats[0]),unexpected_contacts=int(stats[1]),**outputs)
def run(k,root,save_dir):
 stress.D=root
 s=stress.Scene(k);recover(s,root/k);w=s.w.copy();lift=np.flatnonzero(s.ph=='lift')[0]
 ix=[np.flatnonzero(s.ph==name[4:]+'_release')for name in s.targets]
 onset=np.array([v[0]for v in ix]);early,late=sorted(map(int,onset))
 assert late>early>lift
 for h,idc in enumerate(ix):
  assert np.ptp(w[lift:idc[0],h])<1e-10 and np.ptp(w[idc[-1]:,h])<1e-10
  assert (np.diff(w[lift:,h])>=-1e-10).all()
 rows=[]
 for mode in MODES:
  t=time.perf_counter();s.w[:]=w
  if mode!='independent':
   first=dict(shared_first=early,shared_midpoint=round((early+late)/2),shared_last=late)[mode]
   times=np.full(2,first)
   for h in (0,1):
    source=np.clip(np.arange(lift,s.n)+onset[h]-first,lift,s.n-1)
    s.w[lift:,h]=w[source,h]
    assert np.array_equal(s.w[first:first+len(ix[h]),h],w[ix[h],h])
  else:times=onset
  cmd=s.paths(s.q)
  assert all(np.array_equal(c[:,:14],orig[:,:14])for c,orig in zip(cmd,s.cmd))
  q,v,f,stats,supp=s.roll(np.zeros((2,2)),1.,1.,cmd)
  assert np.max(abs(q[:,s.joints]-s.z['joints_rad']))<1.e-8
  delta=abs(q-s.z['qpos']).max() if mode=='independent'else None
  # The arm splines share identical coefficients across treatments. Free payloads
  # can diverge slightly during impact when sampled joints are re-interpolated.
  parity={}
  if mode=='independent':
   def compare_payload(index):
    offsets=slice(index,index+3);orient=slice(index+3,index+7)
    error=1000*np.linalg.norm(q[:,offsets]-s.z['qpos'][:,offsets],axis=1)
    rot=lambda x:Rotation.from_quat(np.roll(x[:,orient],-1,axis=1))
    angles=np.rad2deg((rot(q).inv()*rot(s.z['qpos'])).magnitude())
    return [error.max(),error[-1],angles.max(),angles[-1]]
   gaps=np.max([compare_payload(offset) for offset in [18,25]],axis=0)
   parity=dict(zip(['payload_max_mm','payload_final_mm','payload_max_deg','payload_final_deg'],gaps))
  else:parity={field:None for field in ['payload_max_mm','payload_final_mm','payload_max_deg','payload_final_deg']}
  metrics=evaluate(s,q,v,f,stats,supp)
  row=dict(episode=k,release=mode,steps=s.steps,frames=s.n,left_object=s.targets[0],right_object=s.targets[1],
           left_release=int(times[0]),right_release=int(times[1]),onset_separation_s=float(abs(times[0]-times[1])/30),
           **metrics,**parity,arm_max_rad=float(np.max(abs(q[:,s.joints]-s.z['joints_rad']))),nominal_qpos_max_residual=delta,paired_scene_motion_sha256=s.digest,
           robot_joints_sha256=hashlib.sha256(cmd[0][:,:14].tobytes()).hexdigest(),seconds=time.perf_counter()-t)
  rows.append(row)
  print(k,mode,metrics['inside_count'],metrics['task_pass'],round(row['seconds'],3),flush=True)
 stress.write(save_dir/(k+'.json'),rows)
 return rows
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--motion',type=Path,default=stress.D);p.add_argument('--workers',type=int,default=1)
 p.add_argument('--destination',type=Path,default=stress.ROOT/'results/study12/control')
 p.add_argument('--ids',nargs='+',default=None)
 args=p.parse_args();root=args.motion.resolve();dest=args.destination.resolve()
 trials=sorted(t['id']for t in stress.read(root/'manifest.json')['tasks']if t['family']=='Two objects'and t['mode']=='New')
 assert len(trials)==18
 if args.ids:trials=args.ids
 tmp=dest/'release_trials';tmp.mkdir(exist_ok=True,parents=True)
 tic=time.perf_counter();start=stress.now()
 action=partial(run,root=root,save_dir=tmp)
 if args.workers>1:
  with ProcessPoolExecutor(args.workers)as pool:runs=list(pool.map(action,trials))
 else:runs=[action(k)for k in trials]
 rows=sum(runs,[])
 assert all(len(r)==4 and len(set(x['robot_joints_sha256']for x in r))==1 for r in runs)
 readings=[r[-1]for r in runs]
 timing=dict(start_utc=start,end_utc=stress.now(),workers=args.workers,wall_s=time.perf_counter()-tic)
 outcomes={}
 for m in MODES:
  subset=[x for x in rows if x['release']==m]
  outcomes[m]={k:sum(y[k]for y in subset)for k in ['task_pass','contact_pass','inside_count','sponge_inside','tube_inside','released']}
  outcomes[m]['single_object_only']=sum(y['inside_count']==1 for y in subset)
 result=dict(episodes=len(trials),simulations=len(rows),solver_steps=sum(r['steps']for r in rows),simulation_hz=960,
   cohort='All newly reconstructed sponge and tube windows, excluding the older reference.',
   timing=timing,task='Both objects sit stably in the bin after release for the final 12 samples (30 Hz). Scores require support, footprint margin >= -1 mm, each bottom below rim, speeds below 0.01 m/s and 0.1 rad/s, plus both jaws unloaded during the last 384 physics steps.',
   contact='Also requires no unintended hand or arm contact and less than 3 mm contact overlap.',
   control='Each opening ramp starts on the earlier, rounded mean or later of the two hand-specific onsets. The independent condition preserves both original opening onsets. All 14 arm positions, grab phases, ramp shapes, final widths and force limits remain fixed.',
   paired_nominal_max_qpos_error=max(x['nominal_qpos_max_residual']for x in readings),
   arm_max_rad=max(x['arm_max_rad']for x in rows),
   payload_readback_maxima={field:max(x[field]for x in readings)for field in ['payload_max_mm','payload_final_mm','payload_max_deg','payload_final_deg']},
   readback='Compare sampled joint commands in all four variants and free-body poses in independent replays with the stored states. The prescribed joints are reconstructed from their pre-spline IK knots. Small numerical differences can amplify after sponge impact and settling.', 
   median_independent_onset_separation_s=float(np.median([x['onset_separation_s']for x in readings])),
   episodes_pass_any_shared=sum(any(v['task_pass']for v in r[:3])for r in runs),by_variant=outcomes)
 stress.table(dest/'release_timing.csv',rows);stress.write(dest/'release_summary.json',result);print(result,flush=True)
if __name__=='__main__':main()
