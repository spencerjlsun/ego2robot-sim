"""Single diagnostic, from hoyer_pick-03060. Independent free bodies; no attachment forces."""
from observations import A,E,R,Path,sys,json,time,np
D=A/'expansion/09_dual'
sys.path.insert(0,str(D))
import tasks as T, dual as B
O=R/'lab10/pack'
O.mkdir(exist_ok=True)
SX,SY,SZ=.051,.036,.019
TX,TR=.048,.013
CX=.505
HX,HY,HZ=.078,.106,.065
X,Y=.302,.092
TX0,TY0=.312,-.123
def model():
 mounts=T.mounts(.32,.55)
 r=B.two_arms(mounts)
 r.find('compiler').set('meshdir',str((D.parent/'panda/model/assets').resolve()))
 w=r.find('worldbody')
 T.tray_objects(w,[.3,0,0])
 for name in ['obj_tray','obj_basket']:w.remove(w.find("body[@name='%s']"%name))
 for name,p,angle in [('sponge',[X,Y,SZ],-52),('tube',[TX0,TY0,TR],34)]:
  w.find("body[@name='obj_%s']"%name).attrib.update(pos=B.fmt(p),quat=B.fmt(B.quat(angle)))
 bin=B.new_object(w,'bin',(CX,0,0),free=False)
 def panel(tag,pos,size):
  g=B.geometry(bin,'bin_'+tag,pos,size,(209,229,229),solref=(.004,1));g.set('rgba','0.82 0.90 0.90 0.28')
 panel('bottom',(0,0,.002),(HX+.003,HY+.003,.002))
 for j,a in enumerate((-1,1)):
  panel('x'+str(j),(a*(HX+.0015),0,HZ/2),(.0015,HY+.003,HZ/2))
  panel('y'+str(j),(0,a*(HY+.0015),HZ/2),(HX,.0015,HZ/2))
 B.ET.indent(r);B.ET.ElementTree(r).write(O/'scene.xml',encoding='unicode')
 return B.mj.MjModel.from_xml_path(str(O/'scene.xml')),mounts

def plan(tilt=59,dx=.002,dy=.033,h=.151):
 data=json.loads((E/'instructions/pack.json').read_text())
 keys=[data['frame_indices'][g['cell']] for g in data['command']['events']]
 assert keys==[112,126,132,161,178,191]
 # Fourth component encodes a synchronized roll in the left wrist only. The robot and jaw meshes are unmodified.
 def rot(yaw):
  yaw=np.asarray(yaw);roll=np.sign(tilt)*np.maximum(0,-yaw-52)
  return (B.Rot.from_euler('z',np.maximum(yaw,-52),degrees=True)*B.Rot.from_euler('x',180+roll,degrees=True)).as_quat()
 B.goal_quat=rot
 L=lambda z=.020,g=.08,x=X,y=Y,roll=0:[x,y,z,-52-abs(roll),g]
 U=lambda z=.0193,g=.048,x=TX0,y=TY0,angle=34:[x,y,z,angle,g]
 s=.0698;t=.0237
 tline=B.Timeline(L(.143,y=.185),U(.14,y=-.183),start=keys[0])
 go=tline.go
 go('approach',22,120,L(.129),U(.108))
 go('right_descend',21,124,L(.047),U())
 go('right_grasp',14,keys[1],L(),U(g=t))
 go('left_grasp',13,keys[2],L(g=s),U(.048,t))
 go('lift',26,141,L(.15,s),U(.145,t))
 go('tube_transfer',32,150,L(.154,s,x=.397,y=.109),U(.145,t,CX,-.037,60))
 go('tube_lower',19,156,r=U(.038,t,CX,-.037,60))
 go('tube_release',12,keys[3],r=U(.038,.05,CX,-.037,60))
 go('right_clear',25,164,r=U(.161,.05,CX,-.037,60))
 go('sponge_transfer',47,170,L(.153,s,CX+dx,dy,tilt),U(.158,.05,.375,-.197,60))
 go('sponge_lower',18,175,L(h,s,CX+dx,dy,tilt))
 go('sponge_release',8,keys[4],L(h,.08,CX+dx,dy,tilt))
 go('left_clear',17,183,L(.194,.08,CX+dx,dy,tilt))
 go('retreat',47,keys[5],L(.169,.08,.368,.183))
 return tline
def run(tilt=59,dx=.002,dy=.033,h=.151):
 start=time.perf_counter();m,mounts=model();t=plan(tilt,dx,dy,h);phase,src,poses=t.samples()
 q=[];meta={}
 for j,side in enumerate(B.SIDES):
  qi,stats=B.solve(m,side,poses[:,j]);q.append(qi)
  meta[side]=B.kinematics(m,side,poses[:,j],qi,stats,mounts[side]);print(side,meta[side]['checks'],meta[side]['max_joint_rad_s'],flush=True)
 # Observe every physics substep without changing the integrator, state or contact solver.
 mj=B.mj;peak={};names=[m.geom(i).name for i in range(m.ngeom)]
 class Capture:
  step=0
  def __getattr__(self,k):return getattr(mj,k)
  def mj_step(self,m,d):
   mj.mj_step(m,d)
   for ct in d.contact:
    if ct.dist<0:
     tag=' | '.join(names[i]for i in ct.geom)
     if tag not in peak or peak[tag]['depth_m']<-ct.dist:
      peak[tag]=dict(depth_m=-ct.dist,substep=self.step)
   self.step+=1
 try:
  B.mj=Capture()
  rows,f,p,hist=B.simulate(m,phase,src,poses,q,mounts,{'left':['obj_sponge'],'right':['obj_tube']},30)
 finally:B.mj=mj
 p['all_contact_peaks']=peak
 p['all_contact_peak_m']=max(x['depth_m']for x in peak.values())
 print('dense',p['all_contact_peak_m'],max(peak,key=lambda k:peak[k]['depth_m']))
 # A wide sponge can be firmly held above the stock helper's 65 mm heuristic.
 # The commanded derivative denotes closing/opening and a stationary target
 # with opposing pad forces denotes holding independent of the absolute width.
 for i,row in enumerate(rows):
  for j,side in enumerate(B.SIDES):
   hand=row[side]
   delta=poses[i,j,4]-poses[max(i-1,0),j,4]
   hand['gripper_cmd']='open' if delta>1e-7 else 'close' if delta<-1e-7 else 'hold' if hand['opposing_contact'] else 'open'
 for i,name,anchor,u in t.key:
  print(i,name,anchor,*(o['pos_xyz_world'].round(4)for o in f[i]['objects'].values()),f[i]['object_contacts'],hist[i*32].min(1).round(2))
 print('physics',p['unexpected_pairs'],p['max_pad_penetration_m'],p['minimum_sampled_pad_clearance_m'],p['both_arms_simultaneously_gripping_s'])
 print('final rot',*(B.Rot.from_quat(o['quat_xyzw_world']).as_euler('zyx',degrees=True).round(2)for o in f[-1]['objects'].values()))
 B.write(O/'eef_trajectory.json',rows); B.write(O/'object_states.json',f);B.to_csv(O,rows)
 B.write(O/'waypoints.json',t.key);B.write(O/'mount.json',mounts)
 B.write(O/'physics.json',p);B.write(O/'kinematics.json',meta)
 np.savez_compressed(O/'state.npz',qpos=np.array([x['qpos']for x in f]),qvel=np.array([x['qvel']for x in f]),contact_N=hist,source_frame=src,phase=phase)
 (O/'trial.npz').write_bytes((O/'state.npz').read_bytes())
 print('time',time.perf_counter()-start)
 return m,t,rows,f,p,hist,meta
def soft_finger_margin(m,frames,side,name,first,last):
 """Sampled two-pad soft-finger wrench hull. Forces include independent torsional rays."""
 from scipy.spatial import ConvexHull
 ids={m.geom(side+'_'+finger+'_pad').id for finger in B.SIDES}
 obj=m.body(name).id
 d=B.mj.MjData(m);out=[]
 for f in frames[first:last+1]:
  d.qpos[:]=f['qpos'];d.qvel[:]=f['qvel'];B.mj.mj_forward(m,d)
  center=d.body(obj).xpos
  patches={g:[] for g in ids}
  for ct in d.contact:
   a,b=ct.geom
   if a in ids and m.geom_bodyid[b]==obj:g=a;sign=1
   elif b in ids and m.geom_bodyid[a]==obj:g=b;sign=-1
   else:continue
   patches[g].append((ct.pos.copy(),sign*ct.frame[:3].copy()))
  if any(not x for x in patches.values()):return -1.
  rays=[]
  for g in sorted(patches):
   pt,n=np.mean(patches[g],axis=0);n/=np.linalg.norm(n)
   v=np.cross(n,np.eye(3)[np.argmin(abs(n))]);v/=np.linalg.norm(v)
   u=np.cross(n,v)
   mu,tau=m.geom_friction[g,:2]
   for sign in [-1.,1.]:
    for offset,spin in [(mu*v,0),(mu*u,0),(np.zeros(3),tau)]:
     force=n+sign*offset
     torque=np.cross(pt-center,force)+sign*spin*n
     rays.append(np.r_[force,torque/.05])
  out.append(-ConvexHull(rays).equations[:,-1].max())
 return float(min(out))

def verify():
 """Check the saved run. Contact timing and body poses come only from the actual simulation."""
 load=lambda n:json.loads((O/(n+'.json')).read_text())
 f=load('object_states');p=load('physics');meta=load('kinematics');rows=load('eef_trajectory')
 m=B.mj.MjModel.from_xml_path(str(O/'scene.xml'))
 with np.load(O/'state.npz') as a:
  hist=a['contact_N'];phase=a['phase'].tolist()
  consistent=all(np.array_equal(a[arr],np.stack([r[arr]for r in f])) for arr in ('qpos','qvel'))
 checks={'saved_state_matches_frames':consistent,'both_arms':all(x['passed']for x in meta.values()),
  'collision_free':p['unexpected_robot_contact_count']==p['arm_arm_contacts']==0,
  'pad_overlap':p['max_pad_penetration_m']<.001,
  'all_substep_overlap':p['all_contact_peak_m']<.003,
  'command_consistency':all(rows[i]['left']['gripper_cmd']=='hold' for i in range(71,250)),
  'above_table':p['minimum_sampled_pad_clearance_m']>.01}
 windows=[p['grips'][s]['opposing_contact_intervals_s'] for s in B.SIDES]
 checks['continuous_bilateral_grips']=all(len(x)==1 for x in windows)
 (la,lb),(ra,rb)=[x[0]for x in windows]
 checks['right_first_and_release_first']=ra<la<rb<lb and p['both_arms_simultaneously_gripping_s']>1
 checks['released']=hist[-B.SS*12:].max()<.01
 metrics={'grip_intervals_s':{k:w for k,w in zip(B.SIDES,windows)},
  'overlapping_grasp_s':p['both_arms_simultaneously_gripping_s'],'final_rest_frames':12}
 for j,(name,start,finish) in enumerate([('obj_sponge','lift','sponge_release'),('obj_tube','left_grasp','tube_release')]):
  side=B.SIDES[j]
  lo,hi=[phase.index(k)-1 for k in [start,finish]]
  force=hist[lo*B.SS:hi*B.SS+1,j,:].min()
  body=[x['objects'][name]for x in f]
  xyz=np.array([x['pos_xyz_world']for x in body])
  rot=B.Rot.from_quat([x['quat_xyzw_world']for x in body]).as_matrix()
  ext=np.abs(rot)@np.array([SX,SY,SZ]) if j==0 else TX*np.abs(rot[:,:,0])+TR*np.sqrt(np.maximum(0,1-rot[:,:,0]**2))
  crossing=(np.abs(xyz[:,0]-(CX-HX))<=ext[:,0]+.003)&(np.arange(len(f))>=lo)&(np.arange(len(f))<=hi)
  rim_clearance=(xyz[crossing,2]-ext[crossing,2]-HZ).min() if crossing.any() else -1
  velocity=max(np.linalg.norm(r['linear_velocity_world_m_s']) for r in body[-12:])
  omega=max(np.linalg.norm(r['angular_velocity_body_rad_s']) for r in body[-12:])
  bin_contact=all(['obj_bin',name] in x['object_contacts']for x in f[-12:])
  inner=np.min(np.array([HX,HY])-np.abs(xyz[-12:,:2]-np.array([CX,0])),axis=0)
  tilt=np.rad2deg(np.arccos(np.clip(rot[-1,2,2],-1.,1.)))
  margin=soft_finger_margin(m,f,side,name,lo,hi)
  checks[side+'_loaded']=force>1 and margin>0
  checks[side+'_rim_crossing']=rim_clearance>.01
  checks[side+'_supported_inside']=min(inner)>0 and max(xyz[-12:,2])<HZ and bin_contact
  checks[side+'_settled']=velocity<.01 and omega<.1
  if j==0:checks['sponge_rolled']=tilt>90
  metrics[name]=dict(loaded_frames_inclusive=[lo,hi],minimum_pad_N=force,sampled_wrench_margin=margin,
   entry_rim_clearance_m=rim_clearance,final_xyz_world=xyz[-1],center_clearance_xy_m=inner,
   peak_rest_linear_speed_m_s=velocity,peak_rest_angular_speed_rad_s=omega,top_normal_tilt_deg=tilt,
   projected_long_axis_yaw_deg=np.rad2deg(np.arctan2(rot[-1,1,0],rot[-1,0,0])),
   final_upper_extent_m=xyz[-1,2]+ext[-1,2])
 out=dict(passed=all(checks.values()),checks=checks,metrics=metrics,arms=meta,
  scope='Source 112–191. Two free bodies, prescribed joint targets and force-limited parallel grippers. The sponge is a rigid proxy. Its settled top projects above the bin rim. A supported center inside the rim and tilt beyond 90 degrees test the observed subgoal. The monocular source does not supply absolute roll or contact forces.')
 B.write(O/'gate.json',out)
 print('validation',out['passed'],checks)
 return out
if __name__=='__main__':
 if sys.argv[1:]!=['--verify']:run(*map(float,sys.argv[1:]))
 verify()
