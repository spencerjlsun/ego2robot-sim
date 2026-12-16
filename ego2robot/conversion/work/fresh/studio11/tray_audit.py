"""Read-only cross-episode checks on committed tray episodes.

Run from work/fresh with ../sim/bin/python studio11/tray_audit.py .
The --partial flag is useful while other workers are still encoding.

Rebuild order on a clean output tree: tray_scan.py, tray_model.py,
tray_align.py, tray_render.py, tray_verify.py, inspect decoded.jpg for every
episode, then tray_verify.py --ready ID ... only for accepted episodes.
Earlier reference 02520 stays separate.
"""
from tray_scan import *
import argparse, hashlib, csv
def shapecheck(x):
 if not x:raise ValueError("inconsistent decoded frame or archive")
def desk_checks(P, idx):
 crops=[]
 def measure(name):
  v=cv.VideoCapture(str(P/(name+'.mp4')),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
  v.set(1,idx)
  ok,img=v.read()
  shapecheck(ok and img.shape[:2]==(540,960))
  v.release()
  crops.append(cv.resize(img[190:508,256:728],(232,156)))
  mask=cv.inRange(cv.cvtColor(img[226:491,310:680],cv.COLOR_BGR2HSV),(17,90,57),(40,255,255))
  mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((5,5),np.uint8))
  n,_,stats,cent=cv.connectedComponentsWithStats(mask)
  if n==1:return np.zeros(2),0
  j=np.argmax(stats[1:,4])+1
  return cent[j]+[310.,226.],int(stats[j,4])
 a,na=measure('human');b,nb=measure('robot_reconstructed')
 pair=np.hstack(crops)
 cv.putText(pair,P.name[-5:],(6,15),cv.FONT_HERSHEY_SIMPLEX,.42,(0,135,255),1,16)
 cv.imwrite(str(DST/P.name[-5:]/'desk.png'),pair)
 return dict(source_u_px=a[0],source_v_px=a[1],source_yellow_pixels=na,
             replay_u_px=b[0],replay_v_px=b[1],replay_yellow_pixels=nb,
             sponge_center_error_px=float(np.linalg.norm(a-b))if min(na,nb)>=2200 else None)
def inspect(k):
 name='hoyer_tray-'+k;P=ROOT/'results/expanded/episodes'/name
 get=lambda n:json.loads((P/(n+'.json')).read_text())
 gate=get('gate'); summary=get('summary'); camera=get('camera'); video=get('frame_metrics'); kin=get('kinematics')
 obs=get('observation'); plan=get('plan'); a,b,c=CASES[k]
 metrics=gate['metrics']
 shapecheck(gate['passed'] and all(gate['checks'].values()) and summary['source_start']==a and summary['source_end']==c and camera['reference']==b)
 frames=[int(f['source_frame'])for f in video]
 shapecheck(np.array_equal(np.unique(frames),np.arange(a,c+1))and np.all(np.diff(frames)>=0))
 idx=frames.index(b)
 with np.load(P/'state.npz')as state:
  q=state['qpos']
  shapecheck(np.isfinite(q).all() and len(q)==len(video)==metrics['frames'])
  shapecheck(len(state['contact_N'])==metrics['substeps']==(len(q)-1)*32+1)
  code=hashlib.sha256(np.asarray(q[:,:18],'<f8').tobytes()).hexdigest()
 shapecheck(hashlib.sha256((P/'robot_reconstructed.mp4').read_bytes()).hexdigest()==obs['robot_sha256'])
 return dict(id=name,start=a,desk_source=b,desk_replay=idx,end=c,round_trip=plan['trip'],
             sponge=obs['sponge_side'],yaw_factor=plan['settings'][0],
             desk_source_yaw_deg=metrics['source_tray_yaw_deg'],desk_command_yaw_deg=metrics['planned_tray_yaw_deg'],
             **desk_checks(P,idx),seconds=summary['elapsed_s'],frames=len(video),
             substeps=metrics['substeps'],overlap_mm=metrics['max_substep_overlap_m']*1e3,
             min_pad_N=metrics['min_airborne_pad_force_N'],desk_xy_error_mm=metrics['desk_xy_m']*1e3,
             desk_yaw_error_deg=metrics['desk_angle_deg'],landmark_rms_px=metrics['corner_rms_px'],
             source_readback_mae=metrics['max_240px_source_mae'],unchanged_source_fraction=camera['mean_source_fraction'],
             photo_fraction=camera['photo_fraction'],smallest_tray_px=metrics['min_visible_tray_px'],
             min_ik_success=min(e['ik_success_rate']for e in kin.values()),
             **{s:max(e[s]for e in kin.values())for s in ('max_linear_m_s','max_angular_rad_s','max_joint_rad_s')},
             arm_qpos_hash=code)
def audit(partial):
 data=[]
 for k in CASES:
  if partial and not (ROOT/'results/expanded/episodes'/('hoyer_tray-'+k)/'summary.json').exists():continue
  data.append(inspect(k))
 shapecheck(len({r['arm_qpos_hash']for r in data})==len(data))
 if not partial:
  d=json.loads((DST/'decisions.json').read_text())
  shapecheck(len(d)==15 and all('under review' not in v for v in d.values()))
 prefix='partial' if partial else 'audit'
 pairs=[cv.imread(str(DST/x['id'][-5:]/'desk.png')) for x in data]
 if len(pairs)%2:pairs.append(np.zeros_like(pairs[0]))
 cv.imwrite(str(DST/(prefix+'_desk.jpg')),np.vstack([np.hstack(pairs[i:i+2])for i in range(0,len(pairs),2)]),[1,94])
 errors=[x['sponge_center_error_px']for x in data if x['sponge_center_error_px']is not None]
 report=dict(new_episodes=len(data),reference_excluded='hoyer_tray-02520',desk_matches=len(errors),
  desk_sponge_median_px=float(np.median(errors)) if errors else None,desk_sponge_max_px=max(errors,default=None),
  desk_measurement='One shared desk frame per take. Yellow connected-component centroid on each decoded MP4 at 960x540. Measurements require at least 2200 detected pixels in each frame. The desk frame is also used for calibration of the basket and tray pose. This is not a held-out estimate of tracking error in motion.',
  sums={s:sum(r[s]for r in data)for s in ['seconds','frames','substeps','round_trip']},
  minima={s:min(r[s]for r in data)for s in ['smallest_tray_px','min_ik_success','min_pad_N']},
  maxima={s:max(r[s]for r in data)for s in ['desk_xy_error_mm','desk_yaw_error_deg','source_readback_mae','landmark_rms_px','max_linear_m_s','max_angular_rad_s','max_joint_rad_s','overlap_mm']},
  frame_weighted_means={s:np.average([d[s]for d in data],weights=[d['frames']for d in data])for s in ['photo_fraction','unchanged_source_fraction']})
 (DST/(prefix+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
 with (DST/(prefix+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
 print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true')
 audit(p.parse_args().partial)
