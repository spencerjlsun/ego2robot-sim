"""Run from work/fresh with ../sim/bin/python studio11/bottle_run.py [0..15]
Use --audit to inspect existing data without rebuilding either trajectories or videos.
"""
from bottle_photo import *
import bottle_scan
def read(p):return json.loads(p.read_text())
def verify(i):
 p=target(i);gate=read(p/'gate.json');camera=read(p/'camera.json');rows=read(p/'eef_trajectory.json')
 states=read(p/'object_states.json');view=read(p/'frame_metrics.json')
 n=len(rows);assert len(states)==len(view)==n
 q=np.load(p/'state.npz');m=mj.MjModel.from_xml_path(str(p/'scene.xml'));d=mj.MjData(m)
 K,M,t=[np.array(camera[k])for k in ('K','R','t')]
 assert np.isclose(m.opt.timestep*960,1)
 assert m.nq==16 and m.nv==15 and m.body('obj_bottle').jntnum[0]==1
 assert np.allclose(m.site('tcp').pos,[0,0,.1029])
 assert np.allclose(m.body('left_finger').pos,[0,0,.0584])
 assert np.allclose(m.body('right_finger').pos,[0,0,.0584])
 def project(pt):
  a=K@(M@pt+t);return a[:2]/a[2]
 pads=[m.geom(a+'_pad').id for a in ('left','right')]
 results=np.zeros((n,5));contact=np.zeros((n,2),bool);seated=np.zeros(n,bool);stable=np.zeros(n)
 uploads=[cv.VideoCapture(str(src)) for src in [files[i],p/'human.mp4',p/'robot_reconstructed.mp4']]
 raw,human,video=uploads
 for cap in uploads:
  assert cap.get(3)==960 and cap.get(4)==540 and cap.get(5)==30
 assert human.get(7)==video.get(7)==n
 prev=-1;last=np.zeros((96,160,3),np.uint8)
 for k,(r,s,v) in enumerate(zip(rows,states,view)):
  a=r['arm'];o=s['objects']['obj_bottle']
  assert k==r['frame_idx']==s['frame_idx']==v['frame'] and r['timestamp_s']==s['timestamp_s']==k/30
  assert r['source_frame_idx']==v['source_frame'] and abs(r['source_time_s']*30-v['source_frame'])<=.50001
  assert k==0 or v['source_frame'] in (prev,prev+1)
  while prev<v['source_frame']:
   ok,im=raw.read();assert ok
   ref=cv.resize(im,(160,96),interpolation=cv.INTER_AREA)
   prev+=1
  ok,human_im=human.read();assert ok
  ok,robot_im=video.read();assert ok
  small=cv.resize(robot_im,(160,96),interpolation=cv.INTER_AREA)
  results[k,0]=cv.absdiff(ref,cv.resize(human_im,(160,96),interpolation=cv.INTER_AREA)).mean()
  results[k,1]=cv.absdiff(last,small).mean();last=small
  d.qpos[:]=s['qpos'];mj.mj_fwdPosition(m,d)
  assert np.array_equal(s['qpos'],q['qpos'][k])
  site=d.site('tcp');obj=d.body('obj_bottle');U=obj.xmat.reshape(3,3)
  results[k,2]=np.linalg.norm(project(site.xpos)-v['tcp_uv'])
  results[k,3]=np.linalg.norm(project(obj.xpos)-v['base_uv'])
  results[k,4]=np.linalg.norm(project(obj.xpos+U[:,2]*L)-v['cap_uv'])
  assert np.allclose(a['pos_xyz_world'],site.xpos,atol=1e-7) and np.allclose(o['pos_xyz_world'],obj.xpos,atol=1e-7)
  stable[k]=U[2,2]
  for c in d.contact:
   x,y=c.geom
   if m.geom_bodyid[y]!=m.body('obj_bottle').id:x,y=y,x
   if m.geom_bodyid[y]!=m.body('obj_bottle').id:continue
   if x in pads:contact[k,pads.index(x)]=True
   if m.geom(x).name=='floor':seated[k]=True
 for cap in uploads[1:]:assert not cap.read()[0]
 for cap in uploads:cap.release()
 phases=np.array([r['phase'] for r in rows]);held=np.isin(phases,['lift','carry','turn','lower'])
 evident=np.array([v['visible_bottle_px'] for v in view])
 src=[r['source_frame_idx']for r in rows]
 added=dict(videos=bool(results[:,0].max()<4 and results[1:,1].max()<20),
   clock=start[i]==src[0] and end[i]==src[-1] and sorted(set(src))==list(range(start[i],end[i]+1)),
   reprojection=bool(results[:,2:].max()<.01),opposing_contacts=bool(contact[held].all()),
   endpoint=bool(not contact[-12:].any() and seated[-12:].all() and stable[-12:].min()>.999),
   visible=bool((evident>=200).mean()>.65 and evident[-1]>450))
 gate['checks'].update(added)
 gate['metrics'].update(max_source_frame_mae=results[:,0].max(),max_frame_delta=results[1:,1].max(),
  max_camera_error_px=results[:,2:].max(),bottle_visible_fraction=(evident>=200).mean(),
  bottle_last_frame_px=evident[-1],source_distinct_frames=len(set(src)))
 gate['passed']=all(gate['checks'].values());write(p/'gate.json',gate)
 print(i,files[i].stem,n,'ok',gate['passed'],'visible',round((evident>=200).mean(),3),'final px',evident[-1],'source mae',round(results[:,0].max(),2),flush=True)
 if not gate['passed']:print(added,flush=True);return False
 side='right' if i in (0,1,2,3,8,9,10,11)else 'left'
 direction=('White cap' if i<8 else 'Green seal')
 title=f'{direction} · {side} approach'
 goal='Move the standing bottle from the tabletop into the basket and release it upright.' if i<8 else 'Turn the horizontal bottle upright and set it inside the basket.'
 notes=('A cap grasp preserves the vertical axis during the transfer.' if i<8 else 'The wrist turns above the rim. The forearm briefly occludes the bottle during the turn.')+' The basket and work surface are photographed. Bottle shape and camera are estimated.'
 poster=int(max(np.flatnonzero(held),key=lambda k:evident[k]-7*abs(k-(80 if i<8 else 110))))
 seconds=read(p/'waypoints.json')['elapsed_s']+camera['render_seconds']
 write(p/'summary.json',dict(title=title,goal=goal,notes=notes,source_start=start[i],source_end=end[i],arms=['arm'],objects=['obj_bottle'],poster=poster,elapsed_s=seconds))
 return True
def decisions():
 choices={}
 for i,clip in enumerate(files):
  side='right'if i in (0,1,2,3,8,9,10,11) else 'left'
  reason='vertical bottle carried from the '+side+' side by its cap' if i<8 else 'side-lying bottle rotated from observed cap direction to vertical'
  chosen=(target(i)/'summary.json').exists()
  choices[clip.stem]=('Included'if chosen else 'Under review')+f', local frames {start[i]}–{end[i]}. '+reason.capitalize()+'. The source ends with the bottle upright in the basket and both hands clear.'
 write(P/'decisions.json',choices)
def run():
 ids=[int(k)for k in sys.argv[1:] if k.isnumeric()] or list(range(16))
 P.mkdir(parents=True,exist_ok=True)
 if '--audit' not in sys.argv and not (P/'15_280.jpg').exists():bottle_scan.scan()
 for i in ids:
  p=target(i)
  if '--audit' in sys.argv:
   if (p/'camera.json').exists():verify(i)
  else:
   args=dict(flip=int(i in [1,2])) if i<8 else dict(da=75 if i<12 else 55)
   gate=simulate(i,**args)
   if gate['passed']:paint(i);verify(i)
 decisions()
if __name__=='__main__':run()
