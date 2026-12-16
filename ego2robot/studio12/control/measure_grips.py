"""Independent contact and object-frame audit using the 59 reconstructed motion files.

For each consecutive object-specific pad-load interval, lock the first
TCP in object coordinates. Score only subsequent frames. Express the same
object-space anchor at the current pose, one frame earlier, or its initial
pose to isolate the effect of temporal registration. No pose fitting.
"""
from pathlib import Path
import argparse,csv,json,hashlib,time,os
from datetime import datetime,timezone
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from scipy.spatial.transform import Rotation
def table(path,data):
 with path.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def read(p):return json.loads(p.read_text())
def grouped(rows,field='family'):
 for k in sorted({r[field]for r in rows}):
  yield k,[r for r in rows if r[field]==k]
def stats(rows):
 def vector(k):return np.array([r[k] for r in rows])
 summary={'episodes':len({r['episode']for r in rows}),'intervals':len({r['grip']for r in rows}),'samples':len(rows)}
 for k in ['drift_mm','lag1_mm','world_fixed_mm','rot_deg','lesser_pad_force_N']:
  x=vector(k)
  for label,qt in [('median',.5),('p95',.95),('max',1)]:summary[label+'_'+k]=float(np.quantile(x,qt))
 summary['fraction_under_2mm']=float((vector('drift_mm')<2.).mean())
 summary['fraction_under_5mm']=float((vector('drift_mm')<5.).mean())
 return summary
def measure(root,dest):
 t=time.perf_counter();start=datetime.now(timezone.utc).isoformat()
 dest.mkdir(parents=True,exist_ok=True)
 tasks=read(root/'manifest.json')['tasks']
 grips=[];samples=[];audit=[];exclusions=[]
 for k in tasks:
  file=root/k['id']/'motion.npz'
  z=dict(np.load(file,allow_pickle=False));n=len(z['qpos']);a=len(k['arms'])
  flags=z['bilateral_contact']
  if not flags.any():
   assert k['id']in ['eggs','batter_in','batter_out','polish']
   exclusions.append(k['id']);continue
  N=z['pad_normals_N'];assert N.shape==(n,a,2)
  both=(N>.01).all(-1)
  assert np.isfinite(N).all()and (N>=0).all()
  obj=z['contact_object'];assert np.all(obj[both]!='')
  assert both.sum()<=flags.sum() and np.all(flags[both]) and np.all(z['contact_flag'][both])
  identity=dict(episode=k['id'],family=k['family'],recording=k['sources'][0].split('-')[0])
  counts=dict(arm_samples=n*a,flagged=int(flags.sum()),both_loaded=int(both.sum()),excluded_zero_or_low_load=int((flags&~both).sum()))
  mismatches=[f"{i}/{k['arms'][h]}"for i,h in np.argwhere(flags&~both)]
  digest=hashlib.sha256(file.read_bytes()).hexdigest()
  audit.append(dict(**identity,**counts,excluded_frame_arm=' '.join(mismatches),motion_sha256=digest))
  for h,arm in enumerate(k['arms']):
   I=np.where(both[:,h])[0];assert len(I)>0
   breaks=np.flatnonzero((np.diff(I)!=1)|(obj[I[1:],h]!=obj[I[:-1],h]))+1
   for seg,ix in enumerate(np.split(I,breaks)):
    start_frame=int(ix[0]);end_frame=int(ix[-1])
    name=str(obj[start_frame,h]);body=k['objects'].index(name)
    assert len(ix)>1 and all(obj[ix,h]==name)
    pos=z['objects_xyz_world_m'][ix,body];rot=Rotation.from_quat(z['objects_quat_xyzw_world'][ix,body])
    tcp=z['eef_xyz_world_m'][ix,h];tcp_rot=Rotation.from_quat(z['eef_quat_xyzw_world'][ix,h])
    anchor=rot[0].inv().apply(tcp[0]-pos[0])
    reference=pos+rot.apply(anchor)
    delta_q=rot.inv()*tcp_rot
    angle=np.degrees((delta_q[0].inv()*delta_q).magnitude())
    def distance(x,y):return np.linalg.norm(x-y,axis=-1)*1000
    err=distance(tcp,reference)
    lag=distance(tcp[1:],reference[:-1]);fixed=distance(tcp[1:],tcp[0])
    assert err[0]<1e-8 and angle[0]<1e-8
    pad=N[ix,h].min(axis=-1)
    key=dict(**identity,grip=f"{k['id']}/{arm}/{seg}",arm=arm,body=name)
    grips.append(dict(**key,first=start_frame,last=end_frame,samples=len(ix)-1,hz=k['hz'],
      lesser_pad_min_N=float(pad.min()),drift_mm_median=float(np.median(err[1:])),drift_mm_p95=float(np.quantile(err[1:],.95)),
      drift_mm_max=float(err.max()),lag1_mm_median=float(np.median(lag)),world_fixed_mm_median=float(np.median(fixed)),ang_deg_max=float(angle.max())))
    for j,i in enumerate(ix[1:]):
     samples.append(dict(**key,frame=int(i),drift_mm=float(err[j+1]),lag1_mm=float(lag[j]),world_fixed_mm=float(fixed[j]),
           rot_deg=float(angle[j+1]),lesser_pad_force_N=float(pad[j+1])))
 coverage={k:sum(r[k] for r in audit)for k in counts}
 assert coverage['both_loaded']==len(samples)+len(grips)
 assert len(tasks)==len(exclusions)+len(audit)
 table(dest/'grip_readback.csv',audit);table(dest/'grip_intervals.csv',grips);table(dest/'grip_samples.csv',samples)
 stats_all=stats(samples)
 groups=[dict(family=k,**stats(rows))for k,rows in grouped(samples)]
 table(dest/'grip_family.csv',groups)
 records=[dict(recording=k,**stats(rows))for k,rows in grouped(samples,'recording')]
 table(dest/'grip_recordings.csv',records)
 # Resample recordings, giving each original session equal weight.
 differences=np.array([r['median_lag1_mm']-r['median_drift_mm'] for r in records])
 rng=np.random.default_rng(1203)
 draws=rng.choice(differences,(20000,len(records)),replace=True).mean(axis=1)
 paired=dict(statistic='Unweighted mean of recording medians, lagged minus synchronized (mm)',
             recordings=len(records),positive=int((differences>0).sum()),mean_gap_mm=float(differences.mean()),
             seed=1203,bootstrap_draws=len(draws),percentile_95_mm=np.quantile(draws,[.025,.975]).tolist())
 timing={'start_utc':start,'end_utc':datetime.now(timezone.utc).isoformat(),'wall_s':time.perf_counter()-t}
 summary=dict(protocol='Object-relative TCP stability under measured bilateral contact',scope='New 59 trajectories, excluding fixed-tool episodes',sampling='Per arm at saved robot timestamps, both pad normal forces > 0.01 N. First frame of each continuous grasp anchors a point in object coordinates. Later frames score TCP-to-anchor Euclidean distance.',negative_controls='lag1 uses the object pose from the previous sample. world_fixed holds the anchor at its initial world position.',units='millimetres, degrees, newtons',excluded_fixed_tools=exclusions,coverage=coverage,recordings=len(records),overall=stats_all,recording_contrast=paired,by_family=groups,timing=timing)
 (dest/'grip_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
 print(coverage,len(records),stats_all,flush=True)
if __name__=='__main__':
 here=Path(__file__).resolve().parents[2]
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--motion',type=Path,default=Path(os.getenv('E2R_EXPANDED',here/'motion')))
 p.add_argument('--destination',type=Path,default=here/'results/study12/control')
 args=p.parse_args()
 measure(args.motion,args.destination)
