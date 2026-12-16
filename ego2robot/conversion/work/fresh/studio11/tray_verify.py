"""Decode both video streams and validate the selected episode against its archive."""
from tray_align import *
import argparse,hashlib
def video(path):
 return cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()
def inspect(k):
 start=time.perf_counter();P=folder(k)
 name='hoyer_tray-'+k
 m=load(P/'frame_metrics.json');rows=load(P/'eef_trajectory.json')
 gate=load(P/'gate.json');g=gate['checks'];facts=gate['metrics']
 table=load(P/'camera.json');cfg=load(P/'plan.json')
 h=video(P/'human.mp4');r=video(P/'robot_reconstructed.mp4');s=video(INPUT/(name+'.mp4'))
 size=len(rows)
 assert len(m)==size
 g['video_clocks_match']=all(cap.get(7)==size and cap.get(5)==30 and cap.get(3)==960 and cap.get(4)==540 for cap in (r,h))
 refs=[row['source_frame_idx']for row in rows];segments=[z['phase']for z in rows]
 a,b,c=CASES[k]
 g['source_interval']=bool(np.array_equal(np.unique(refs),np.arange(a,c+1))and np.all(np.diff(refs)>=0))
 marks=[0]+[i for i,n,j,v in load(P/'waypoints.json')if n in ['grasp','lift','transfer','separate','regrasp','return','release_again']]+[size-1]
 j=-1;errors=[];motion=[];preview=[];reference=None;max_diff=[]
 prev=None
 for i,num in enumerate(refs):
  ok,o=h.read();assert ok
  ok,bgr=r.read();assert ok
  if i==0 or num!=j:
   while j<num:
    ok,reference=s.read();assert ok;j+=1
   reference=cv.resize(reference,(240,135))
  origin=cv.resize(o,(240,135))
  sim=cv.resize(bgr,(240,135))
  errors.append(cv.absdiff(origin,reference).mean())
  if i in marks:
   preview.append(np.hstack([origin,sim]))
  if prev is not None:motion.append(cv.absdiff(prev,sim).mean())
  prev=sim
  assert sim.std()>9
  for side in B.SIDES:
   v=rows[i][side]
   if v['opposing_contact']:v['gripper_cmd']='hold'
   p=apply(table,np.asarray(v['pos_xyz_world']))
   max_diff.append(np.linalg.norm(p-v['pixel_uv']))
 g['decoded_frames']=not h.grab()and not r.grab()
 h.release();r.release();s.release()
 g['source_readback']=bool(max(errors)<6)
 g['camera_projection']=bool(max(max_diff)<.001)
 g['temporal_continuity']=bool(max(motion)<23 and max(motion)>.5)
 facts.update(max_240px_source_mae=max(errors),max_240px_adjacent_mae=max(motion),max_tcp_reprojection_error_px=max(max_diff),
  photo_fraction=table['photo_fraction'],corner_rms_px=table['corner_rms_px'],min_visible_tray_px=min(x['visible_tray_px']for x in m))
 g['tray_visible']=bool(facts['min_visible_tray_px']>80)
 with np.load(P/'state.npz')as z:
  qs=z['qpos'];forces=z['contact_N']
  airborne=qs[:,20]>.015
  all_grips=np.all(forces>.01,axis=(1,2))
  occupied=np.repeat(airborne,32)[:len(all_grips)]
  chunks=np.flatnonzero(np.diff(np.r_[0,airborne,0])).reshape(-1,2)
  facts['airborne_intervals_frames']=chunks
  facts['min_airborne_pad_force_N']=forces[occupied].min()
  g['all_four_pad_forces_while_elevated']=bool(np.all(all_grips[occupied]))
  g['observed_lifts']=len(chunks)==(2 if cfg['trip'] else 1)
  g['load_order']=bool(np.all(sgn(k)*(qs[:,26]-qs[:,33])>.023))
  g['no_inter_arm_error']=bool(all(row[side]['gripper_cmd']=='hold' for row in rows for side in B.SIDES if row[side]['opposing_contact']))
 facts['source_tray_yaw_deg']=table['desk_fit_xy_yaw'][2]
 facts['planned_tray_yaw_deg']=cfg['poses'][1][2]
 gate['passed']=all(g.values())
 cv.imwrite(str(DST/k/'decoded.jpg'),np.vstack(preview),[1,94])
 gate['readback_seconds']=time.perf_counter()-start
 B.write(P/'gate.json',gate)
 B.write(P/'eef_trajectory.json',rows)
 print('review',k,gate['passed'],[key for key,value in g.items()if not value],
       round(facts['max_240px_source_mae'],2),round(facts['max_240px_adjacent_mae'],2),facts['min_visible_tray_px'],flush=True)
 return gate['passed']
def ready(k):
 P=folder(k);gate=load(P/'gate.json')
 if not gate.get('passed') or 'readback_seconds' not in gate:raise ValueError('Missing validated readback '+k)
 camera=load(P/'camera.json');plan=load(P/'plan.json');wp=load(P/'waypoints.json')
 a,b,c=CASES[k];trip=plan['trip'];yaw=plan['poses'][1][2]
 side='left' if sgn(k)==1 else 'right'
 angle='angled' if abs(yaw)>7. else 'level'
 body='tube' if side=='right' else 'sponge'
 goal='Lift the loaded tray out of the blue basket and set it on the white panel'
 goal+=', then return it to the basket with both items aboard.' if trip else ' with both items aboard.'
 notes=f'The sponge is on the {side}. The camera is fixed to frame {b}. The wrists partly hide the tray during transport. '
 notes+=('The selected interval ends after the first set-down.' if not trip else 'The basket rim hides the lower part of the tray when seated.')
 if k=='04080':notes+=' The tube settles closer to the sponge axis than the diagonal tube in the original.'
 if plan['settings'][0]<1:notes+=' The pickup yaw was reduced to clear the basket.'
 episode='hoyer_tray-'+k
 proposal=ROOT/'results/expanded/proposals'/(episode+'.json')
 program=load(proposal)if proposal.is_file()else None
 audit=dict(clip_sha256=sha(INPUT/(episode+'.mp4')),robot_sha256=sha(P/'robot_reconstructed.mp4'),
   mode='loaded_tray',reference=b,window=[a,c],sponge_side=side,
   api_goal=program['program']['goal']if program else None,
   automation='Measured rim corners set the camera. Two unsupported loads are simulated on the tray floor. A source interval is mapped to robot phases using measured vertical sponge progress.',
   scope='An outbound and a return movement are both visible.'if trip else 'An outbound movement is visible until set-down.')
 B.write(P/'observation.json',audit)
 poster=next(row[0]for row in wp if row[1]==('separate'if trip else 'retreat'))
 elapsed=plan['solve_s']+camera['render_seconds']+gate['readback_seconds']
 title=('Loaded tray round trip'if trip else 'Basket to worktop')+' • '+k
 summary=dict(title=title,goal=goal,notes=notes,source_start=a,source_end=c,
  arms=['left','right'],objects=['obj_tray','obj_sponge','obj_tube'],poster=poster,elapsed_s=elapsed,
  elapsed_scope='Selected 960 Hz simulation, dual video render and encoded readback')
 B.write(P/'summary.json',summary)
 print('ready',k,elapsed,flush=True)
def decisions():
 out={'hoyer_tray-02520':'Retain the previously verified basket-to-desk round trip over local frames 40–187.'}
 for k,(a,b,c) in CASES.items():
  P=folder(k);key='hoyer_tray-'+k
  if (P/'summary.json').is_file():
   x=load(P/'summary.json')
   out[key]=f'Frames {a}–{c}. '+x['goal']+' '+x['notes']
  else:out[key]='The source contains a transfer. The trajectory and encoded readback are under review.'
 B.write(DST/'decisions.json',dict(sorted(out.items())))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--watch',action='store_true')
 p.add_argument('--ready',action='store_true')
 p.add_argument('ids',nargs='*')
 args=p.parse_args()
 for k in args.ids or CASES:
  if args.ready:ready(k);continue
  while not (folder(k)/'frame_metrics.json').exists():
   if not args.watch:raise RuntimeError(k+' render not complete')
   time.sleep(3.)
  if args.watch:time.sleep(1.)
  try:inspect(k)
  except Exception:
   import traceback;traceback.print_exc()
 decisions()
