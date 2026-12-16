"""Build a portable collection from independent source intervals and deterministic replays."""
from proposals import *
from scipy.spatial.transform import Rotation as Rot
from baseline import write
import shutil,xml.etree.ElementTree as xml,mujoco as mj,subprocess,imageio_ffmpeg
P=R.parents[1]/'outputs';A=P/'Ego2Robot_Reference';S=P/'Ego2Robot_Expanded';S.mkdir(exist_ok=True)
old={r['id']:r for r in read(A/'manifest.json')['tasks']}
extra=dict(erase='v6_erase_board',redcap='smartdeer_02-00000',tallcap='smartdeer_03-00000',polish='galafinger_00-00000')
archive=list(old)+list(extra)
kitchen=['batter_in','batter_out','eggs']
def copy(p,to):
 if not to.exists() or p.stat().st_mtime_ns!=to.stat().st_mtime_ns or p.stat().st_size!=to.stat().st_size:shutil.copy2(p,to)
def setup():
 if not (S/'model').exists():shutil.copytree(A/'model',S/'model')
 copy(A/'LICENSE-2.0.txt',S/'LICENSE-2.0.txt')
def srcs(k):
 if k=='polish':return sorted(x for x in meta if x.startswith('galafinger_00-'))
 if k in old:return [old[k]['source']]
 if k in extra:return [extra[k]]
 if k in kitchen:return [read(E/'episodes'/k/'summary.json')['source_id']]
 return [k]
def family(k):
 if k in kitchen:return 'Whisking'
 if k in ('redcap','tallcap'):return 'Cap removal'
 if k=='pack'or k.startswith('hoyer_pick'):return 'Two objects'
 if k=='return'or k.startswith('hoyer_tray'):return 'Loaded tray'
 if k.startswith('hoyer_reorient'):return 'Bottle'
 return dict(erase='Surface contact',polish='Surface contact',fruit='Fruit',drawer='Drawer')[k]
def camera(c):
 return dict(K=c['K'],R_world_to_camera=c.get('R',c.get('R_world_to_camera')),t_world_to_camera_m=c.get('t',c.get('t_world_to_camera_m')),convention='OpenCV, right/down/forward. p_camera = R_world_to_camera @ p_world + t_world_to_camera_m. All lengths in metres.')
def xmlscene(src,out,cam,k):
 root=xml.parse(src/'scene.xml');root.find('compiler').set('meshdir','../model/assets')
 for t in root.iter('texture'):
  name=t.get('file')
  if name:copy(src/name,out/Path(name).name);t.set('file',Path(name).name)
 if k=='erase':
  b=root.find('.//body[@name="link0"]');r=cam['arm_mounts']['arm']
  b.set('pos',' '.join(map(str,r['t_world_from_base_m'])));b.set('quat',' '.join(map(str,np.roll(Rot.from_matrix(r['R_world_from_base']).as_quat(),1))))
 root.write(out/'scene.xml')
def get(k,out):
 p=E/'episodes'/k
 summary={}
 mode='New'
 if k in archive:
  mode='Reference replay' if k in old else 'Archive replay'
  p=A/k if k in old else R/'lab10/monday/data'/k
  if k=='tallcap':p=P/'research/14_transfer/first_pass/ep0003'
  if k=='polish':p=P/'expansion/08_long'
  if k in ('tallcap','polish'):
   cam=read(R.parent/f'v6/workcells/{k}-ego.json')
   assert __import__('hashlib').sha256((P/f'english/site/{k}-ego.mp4').read_bytes()).hexdigest()==cam['mp4_sha256']
   arms,objs=(['arm'],['flex'])if k=='polish'else (['left','right'],['obj_bottle','obj_cap'])
  else:
   info=read(p/'validation.json');arms,objs=info['arms'],info['object_names'];cam=read(p/'camera.json')
   assert info['passed'];copy(p/'validation.json',out/'reference_validation.json')
  title,goal,note={
   'erase':('A single loaded stroke','Sweep the felt across the marked board under normal load.','The measurement is the loaded path on the board.'),
   'polish':('Two passes inside a bore','Trace two loaded arcs against the inner wall with a compliant tool.','One continuous recording spans six adjacent clips and 22 additional source frames. The measured outcome is tool contact.'),
   'redcap':('Open the red cap','Brace the bottle, turn the cap, regrasp and remove it.','The bottle is stabilized during the turn. Packaging geometry is approximate.'),
   'tallcap':('Open the tall bottle','Brace the bottle and lift the released cap clear.','The second hand covers part of the cap during the turn.'),
   'drawer':('Open the drawer','Slide the drawer open and place the block inside.','The drawer travels along one fitted rail.'),
   'fruit':('Sort the green fruit','Set the green fruit into the bowl.','One transfer is shown.'),
   'pack':('Pack the sponge and tube','Place the two objects in the bin and release them separately.','The sponge is a rigid approximation.'),
   'return':('Return the loaded tray','Move the loaded tray to the tabletop and back.','Both items are free to move on the tray.')}[k]
  summary=dict(title=title,goal=goal,notes=note,arms=arms,objects=objs)
  if k in ('pack','return'):
   info=read(p/'substeps.json');gate=read(p/'gate.json')
   assert info['passed']and gate['passed'];overlap=info['max_overlap_mm']
   copy(p/'substeps.json',out/'substeps.json')
  else:
   rep=E/'replay'/k;info=read(rep/'trace.json');assert info['passed'];overlap=info['max_overlap_m']*1000
   copy(rep/'trace.json',out/'substeps.json');copy(rep/'dynamic.json',out/'dynamics.json')
   gate=dict(passed=info['passed'],checks=dict(replay=info['passed']),metrics=info)
  for name,suffix in [('human','human'),('robot_reconstructed','ego')]:
   copy(p/(name+'.mp4') if k in old else P/f'english/site/{k}-{suffix}.mp4',out/(name+'.mp4'))
 else:
  summary=read(p/'summary.json');cam=read(p/'camera.json')
  gate=read(p/'gate.json');assert gate['passed']and all(gate['checks'].values())
  overlap=gate['metrics']['max_substep_overlap_m']*1000
  for name in ['human.mp4','robot_reconstructed.mp4','plate.png','donor_mask.png','observation.json','alignment.json','physics.json','plan.json','kinematics.json','contacts.npz','waypoints.json','summary.json']:
   if (p/name).exists():copy(p/name,out/name)
 for x in srcs(k):
  prop=E/'proposals'/(x+'.json')
  if prop.exists():copy(prop,out/('proposal_'+x+'.json'))
 write(out/'gate.json',gate);write(out/'view_fit.json',cam)
 scene=P/'suite/panda/03_erase_board' if k=='erase' else P/'research/10_bimanual' if k in ('redcap','tallcap') else p
 xmlscene(scene,out,cam,k)
 return p,summary,camera(cam),mode,overlap
def states(k,p,arms):
 if k in old or k in ('redcap','erase'):
  with np.load(p/'motion.npz') as z: return {x:z[x] for x in z.files}
 if k in kitchen:
  z=np.load(p/'training.npz');n=len(z['qpos'])
  data={key:z[key]for key in ['qpos','qvel','phase','source_frame_idx','tip_xyz_base','tool_load_N','grain_xy_m']}
  data.update(contact_flag=z['contact_flag'][:,None],contact_object=np.where(z['contact_flag'][:,None],'particles',''),bilateral_contact=np.zeros((n,1),bool),gripper_cmd=np.full((n,1),'hold'),gripper_setpoint_m=z['jaw_m'].reshape(-1,1),eef_xyz_base_m=z['pos_xyz_base'][:,None],eef_quat_xyzw_base=z['quat_xyzw_base'][:,None])
  return data
 rows=read(p/('motion.json' if k=='polish'else 'eef_trajectory.json'));obj=read(p/'object_states.json')
 z={key:np.array([r[key]for r in obj],float)for key in ['qpos','qvel']}
 z.update({key:np.array([r[key]for r in rows])for key in ('phase','source_frame_idx')})
 if k=='tallcap':
  clocks=read(R.parent/'showcase/tallcap/notes.json')
  assert np.array_equal(z['source_frame_idx'],clocks['training_source_frame_idx'])
  z['source_frame_idx']=np.asarray(clocks['display_source_frame_idx'],int)
  write(S/k/'clock.json',dict(reason="One clock for all files. The white cap clears the neck near source frames 450–455.",knots=clocks['display_knots_robot_to_source']))
 for key,name,default in [('contact_flag','contact_flag',False),('opposing_contact','bilateral_contact',False),('contact_object','contact_object',''),('gripper_cmd','gripper_cmd',''),('gripper_setpoint_m','gripper_setpoint_m',0.),('pos_xyz_base','eef_xyz_base_m',[]),('quat_xyzw_base','eef_quat_xyzw_base',[]),('pad_normals_N','pad_normals_N',[0.,0.])]:
  x=[[r.get(a,r).get(key,default)for a in arms]for r in rows]
  if key=='contact_object':x=[[v or '' for v in l]for l in x]
  z[name]=np.asarray(x)
 if k=='polish':z['normal_force_N']=np.asarray([r['normal_force_N']for r in rows])
 return z
def process(k):
 out=S/k;out.mkdir(exist_ok=True)
 p,s,cam,mode,overlap=get(k,out);arms=s['arms'];objs=s['objects'];a=len(arms)
 z=states(k,p,arms);q=z['qpos'];n=len(q);hz=15 if k=='polish' else 30;src=z['source_frame_idx'];t=np.arange(n)/hz
 m=mj.MjModel.from_xml_path(str(out/'scene.xml'));d=mj.MjData(m)
 pre=[''if x=='arm'else x+'_'for x in arms];ii=np.array([[m.joint(x+'joint'+str(i)).id for i in range(1,8)]for x in pre])
 ji=m.jnt_qposadr[ii];fi=np.array([[m.joint(x+'finger_joint'+str(i)).qposadr[0]for i in (1,2)] for x in pre])
 j=q[:,ji];f=q[:,fi];width=f.sum(2);lo,hi=np.moveaxis(m.jnt_range[ii],2,0)
 sites=[m.site(x+'tcp').id for x in pre];oids=[m.body(x).id for x in objs]
 world=np.zeros((n,a,3));ori=np.zeros((n,a,3,3));ox=np.zeros((n,len(objs),3));oq=np.zeros((n,len(objs),4))
 for i,x in enumerate(q):
  d.qpos[:]=x;d.qvel[:]=z['qvel'][i];
  mj.mj_fwdPosition(m,d)
  world[i]=d.site_xpos[sites];ori[i]=d.site_xmat[sites].reshape(a,3,3);ox[i]=d.xpos[oids];oq[i]=np.roll(d.xquat[oids],-1,axis=1)
 base=[d.body(x+'link0') for x in pre];r=np.array([b.xmat.reshape(3,3)for b in base]);b=np.array([b.xpos for b in base])
 cam['arm_mounts']={x:dict(R_world_from_base=r[i],t_world_from_base_m=b[i])for i,x in enumerate(arms)}
 xyz=np.einsum('nai,aij->naj',world-b,r);local=r.transpose(0,2,1)@ori
 def quat(X):
  y=Rot.from_matrix(X.reshape(-1,3,3)).as_quat().reshape(n,a,4)
  y[1:]*=np.cumprod(np.where((y[1:]*y[:-1]).sum(-1,keepdims=True)<0,-1,1),axis=0)
  return y
 u=quat(local);w=quat(ori);cp=world@np.array(cam['R_world_to_camera']).T+np.array(cam['t_world_to_camera_m']).reshape(3);uv=cp@np.array(cam['K']).T;uv=uv[:,:,:2]/uv[:,:,2:]
 err=np.linalg.norm(xyz-z['eef_xyz_base_m'],axis=-1).max()
 dq=(Rot.from_quat(u.reshape(-1,4)).inv()*Rot.from_quat(z['eef_quat_xyzw_base'].reshape(-1,4))).magnitude().max()
 speed=hz*np.linalg.norm(np.diff(xyz,axis=0),axis=-1).max()
 omega=hz*2*np.arccos(np.clip(abs((u[1:]*u[:-1]).sum(2)),0,1)).max()
 rad=np.linalg.norm(xyz,axis=2);jv=np.abs(np.diff(j,axis=0))*hz
 v=dict(id=k,frames=n,hz=hz,arms=arms,objects=objs,max_input_fk_m=err,max_input_fk_rad=dq,max_speed_m_s=speed,max_angular_rad_s=omega,max_joint_rad_s=max(jv.max(),abs(z['qvel'][:,m.jnt_dofadr[ii]]).max()),min_z_m=xyz[:,:,2].min(),min_radius_m=rad.min(),max_radius_m=rad.max(),max_width_m=width.max(),max_overlap_mm=overlap)
 checks=dict(fk=err<1e-5 and dq<1e-4,workspace=rad.min()>=.25 and rad.max()<=.8 and xyz[:,:,2].min()>=.01,continuous=speed<=.6 and omega<=1.5,position=np.all(j>=lo)&np.all(j<=hi),joint_velocity=(jv<=[2.175]*4+[2.61]*3).all(),gripper=width.max()<=.08001 and width.min()>=-.00001,overlap=overlap<=3,clock=np.all(np.diff(src)>=0) and src.min()>=0 and src.max()<(1972 if k=='polish' else int(meta[srcs(k)[0]]['frames'])),contacts=z['contact_flag'].any())
 v.update(checks=checks,passed=all(checks.values()))
 write(out/'validation.json',v)
 if not v['passed']:raise ValueError((k,v))
 z.update(frame_idx=np.arange(n),timestamp_s=t,joints_rad=j,joint_velocity_rad_s=z['qvel'][:,m.jnt_dofadr[ii]],finger_qpos_m=f,gripper_width_m=width,eef_xyz_world_m=world,eef_quat_xyzw_world=w,eef_xyz_base_m=xyz,eef_quat_xyzw_base=u,eef_xyz_cam_m=cp,eef_uv_px=uv,objects_xyz_world_m=ox,objects_quat_xyzw_world=oq)
 assert all(v.dtype.kind!='O'for v in z.values())
 np.savez_compressed(out/'motion.npz',**z)
 write(out/'camera.json',cam)
 tag={'Loaded tray':'support_both_rims','Whisking':'continuous_in_bowl_path','Cap removal':'brace_and_turn','Bottle':'clear_rim_then_seat','Two objects':'independent_grasps','Drawer':'rail_constrained','Fruit':'top_grasp_and_release','Surface contact':'maintain_surface_load'}[family(k)]
 rows=[];flat=[]
 for i in range(n):
  y=dict(frame_idx=i,timestamp_s=round(t[i],8),source_frame_idx=int(src[i]),phase=str(z['phase'][i]),is_corrected_from_human=True,correction_tag=tag)
  main=dict(y)
  for h,name in enumerate(arms):
   arm={label:z[key][i,h].tolist()for label,key in [('pos_xyz_base','eef_xyz_base_m'),('quat_xyzw_base','eef_quat_xyzw_base'),('pos_xyz_world','eef_xyz_world_m'),('quat_xyzw_world','eef_quat_xyzw_world'),('pos_xyz_cam','eef_xyz_cam_m'),('joint_positions_rad','joints_rad'),('gripper_width_m','gripper_width_m'),('gripper_cmd','gripper_cmd'),('gripper_setpoint_m','gripper_setpoint_m'),('contact_flag','contact_flag'),('opposing_contact','bilateral_contact'),('contact_object','contact_object')]}
   if a==1:main.update(arm)
   else:main[name]=arm
   flat.append(dict(y,arm=name,**{l:json.dumps(val,separators=(',',':')) if type(val)==list else val for l,val in arm.items()}))
  if a==2:main['contact_flag']=bool(z['contact_flag'][i].any())
  rows.append(main)
 (out/'eef_trajectory.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':')))
 with (out/'eef_trajectory.csv').open('w') as file:
  wd=csv.DictWriter(file,fieldnames=list(flat[0]));wd.writeheader();wd.writerows(flat)
 hit=np.where(z['contact_flag'].any(axis=1))[0]
 desc=dict(id=k,family=family(k),mode=mode,sources=srcs(k),first=int(src[0]),last=int(src[-1]),frames=n,hz=hz,poster=int(s.get('poster',hit[len(hit)//2])),arms=arms,objects=objs,title=s['title'],goal=s['goal'],notes=s['notes'],contact_frames=int(len(hit)),correction=tag)
 phases=[];i=0
 while i<n:
  h=i+1
  while h<n and z['phase'][h]==z['phase'][i] and np.array_equal(z['contact_flag'][h],z['contact_flag'][i]):h+=1
  phases.append([i,h-1,str(z['phase'][i]),z['contact_flag'][i].tolist(),int(src[i]),int(src[h-1])]);i=h
 write(out/'task_analysis.json',dict(**desc,segments=phases,segment_fields=['first','last','phase','arm_contact_flags','source_first','source_last']))
 print('ok',k,n,round(speed,3),round(omega,3),flush=True)
def run():
 setup()
 for k in (sys.argv[1:] or archive+sorted(f.parent.name for f in (E/'episodes').glob('*/summary.json'))):
  if len(sys.argv)==1 and (S/k/'task_analysis.json').exists():continue
  try:process(k)
  except Exception as e:
   import traceback;traceback.print_exc()
if __name__=='__main__':run()
