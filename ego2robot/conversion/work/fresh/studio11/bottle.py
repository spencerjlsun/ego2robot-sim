"""Grounded single-Panda transfers in the Hoyer bottle sequences."""
from bottle_scan import *
import json,sys,time
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
D=R.parents[1]/'outputs/expansion/09_dual'
sys.path.insert(0,str(D))
import dual as B
from dual import mj,ET,geometry,write
cv.setNumThreads(1)
# Rim clockwise from back left, two front feet, bottle bottom and cap centre.
# Points selected independently on the unobstructed local frame of each clip.
observations=[
[329,121,565,118,592,226,318,233,349,285,559,278,578,368,610,291],
[296,80,548,74,578,187,290,202,324,256,547,244,508,386,531,313],
[231,65,490,46,529,161,229,194,275,247,499,218,505,349,530,284],
[308,78,560,76,591,189,302,202,334,254,558,244,522,329,539,255],
[360,104,603,96,630,206,352,218,381,271,599,259,408,395,380,332],
[337,148,564,128,594,227,332,253,367,303,570,280,383,419,351,358],
[354,100,601,96,631,208,345,218,377,270,599,261,422,378,390,314],
[335,67,582,64,609,175,325,183,358,238,575,226,453,371,434,305],
[282,45,545,36,579,155,275,174,316,231,545,215,604,341,448,339],
[315,52,567,54,595,169,307,172,342,225,553,221,577,284,461,371],
[294,68,544,59,576,173,286,189,323,245,549,228,568,380,512,256],
[259,36,522,29,554,147,252,163,293,222,520,206,573,295,479,404],
[370,56,632,54,660,174,360,180,389,235,617,230,357,301,454,420],
[359,75,611,69,640,183,348,192,380,248,602,238,364,355,516,327],
[347,89,596,92,625,209,334,210,366,265,590,263,357,416,501,349],
[382,72,637,76,663,192,366,193,400,250,618,249,396,378,519,287]]
CX=.521; HX=.101; HY=.151; H=.095
L=.156;neck=.113;rad=.027;floor=.004
def target(i):return R/'results/expanded/episodes'/files[i].stem
def fit(i):
 obs=np.reshape(observations[i],(-1,2))
 world=np.array([[CX+HX,HY,H],[CX+HX,-HY,H],[CX-HX,-HY,H],[CX-HX,HY,H],[CX-HX+.009,HY-.02,0],[CX-HX+.009,-HY+.02,0]])
 def cal(x):
  ax,pitch,roll,f,depth,u,v=x
  s,c=np.sin(ax),np.cos(ax)
  mat=Rot.from_euler('z',roll).as_matrix()@np.array([[s,-c,0],[-c*np.sin(pitch),-s*np.sin(pitch),-np.cos(pitch)],[c*np.cos(pitch),s*np.cos(pitch),-np.sin(pitch)]])
  K=np.array([[f,0,479.5],[0,f,269.5],[0,0,1.]])
  t=np.linalg.solve(K,[u,v,1])*depth-mat@[CX,0,H]
  def uv(x):
   pix=(np.array(x)@mat.T+t)@K.T
   return pix[...,:2]/pix[...,2:]
  def xy(pt,h):
   ray=mat.T@np.linalg.solve(K,[*pt,1]);origin=-mat.T@t
   return (origin+ray*((h-origin[2])/ray[2]))[:2]
  return K,mat,t,uv,xy
 init=np.array([0,.858,0,640,.71,*obs[:4].mean(0)])
 def residual(x):
  uv=cal(x)[3]
  return np.r_[((uv(world)-obs[:6])*np.array([1,1,1,1,.72,.72])[:,None]).ravel(),(x-init)/[.08,.056,.053,66,.09,10,10]]
 x=least_squares(residual,init).x
 K,mat,t,uv,xy=cal(x);low=i>=8
 if low:
  bot,top=[xy(pt,rad)for pt in obs[-2:]]
  direction=(top-bot)/np.linalg.norm(top-bot)
  point=(bot+top)/2;angle=np.arctan2(direction[1],direction[0]);base=np.r_[point-direction*(L-.009)/2,rad]
 else:
  base=np.r_[(xy(obs[-2],0)+xy(obs[-1],L-.001))*.5,0]
  angle=np.deg2rad([-21,-12,-19,-10,21,29,23,17][i])
 return K,mat,t,uv,base,angle
def build(i,at,orientation,mount):
 root=ET.parse(B.ARM_XML).getroot()
 root.find('compiler').set('meshdir',str((D.parent/'panda/model/assets').resolve()))
 for e in list(root.find('asset')):
  if e.get('name') in ('surface','peel') or (e.tag=='texture' and e.get('type')=='skybox'):root.find('asset').remove(e)
 w=root.find('worldbody')
 for c in list(w):
  if c.get('name')=='link0':
   c.attrib.update(pos=B.fmt(mount['translation_xyz']),quat=B.fmt(B.quat(mount['yaw_deg'])))
  elif c.tag!='light' and c.get('name')!='overview':w.remove(c)
 geometry(w,'table',(.38,0,-.022),(.64,.86,.022),(167,188,192),solref=(.003,1))
 bin=B.new_object(w,'basket',(CX,0,0),free=False)
 def panel(k,p,s):geometry(bin,k,p,s,(84,141,156),solref=(.004,1))
 panel('floor',[0,0,floor/2],[HX,HY,floor/2])
 for j,a in enumerate((-1,1)):
  panel('wall_x'+str(j),[a*(HX-.003),0,H/2],[.003,HY,H/2])
  panel('wall_y'+str(j),[0,a*(HY-.003),H/2],[HX,.003,H/2])
 body=B.new_object(w,'bottle',at);body.set('quat',B.fmt(np.roll(orientation.as_quat(),1)))
 # Physical bottle base and rounded neck. Dimensions match visible body and cap.
 glass=(165,196,199)
 geometry(body,'body',[0,0,neck/2],[rad,rad,neck/2],glass,mass=.024,solref=(.004,1),friction=(.9,.003,.0001))
 geometry(body,'neck',[0,0,.125],[.019,.012],glass,kind='cylinder',mass=.003,solref=(.004,1))
 geometry(body,'lid',[0,0,.1465],[.0205,.0095],(214,230,230),kind='cylinder',mass=.005,solref=(.004,1))
 ET.indent(root)
 xml=ET.tostring(root,encoding='unicode')
 return mj.MjModel.from_xml_string(xml),xml
def rz(a):return Rot.from_euler('z',a)
def ry(a):return Rot.from_euler('y',a)
down=Rot.from_euler('x',np.pi)
def solve(m,xyz,rot,seed=None):
 d=mj.MjData(m);hand=m.body('hand').id;J=np.zeros((6,m.nv))
 lo,hi=m.jnt_range[:7].T
 q=np.array([0,-.35,0,-2.2,0,1.8,.78] if seed is None else seed,float);qs=[]
 for i,(p,U)in enumerate(zip(xyz,rot.as_matrix())):
  for k in range(65):
   d.qpos[:7]=q;mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
   b=d.body(hand);A=b.xmat.reshape(3,3);tcp=b.xpos+.1029*A[:,2]
   err=np.r_[p-tcp,Rot.from_matrix(U@A.T).as_rotvec()]
   if np.linalg.norm(err)<1.e-9:break
   mj.mj_jac(m,d,J[:3],J[3:],tcp,hand);j=J[:,:7]
   step=j.T@np.linalg.solve(j@j.T+1.e-7*np.eye(6),err)
   q=np.clip(q+step/max(1.,np.abs(step).max()/.19),lo+.012,hi-.012)
  if np.linalg.norm(err)>1.e-6:raise ValueError(('ik',i,p.round(3),q.round(2)))
  qs.append(q.copy())
 return np.array(qs)
def plan(i,side=None,tilt=23,flip=0,dx=0,da=0,grip=.098,top=.146,touch=.0030):
 K,M,t,uv,at,az=fit(i);low=i>=8
 if side is None:side=-1 if i in [0,1,2,3,8,9,10,11]else 1
 mount=dict(translation_xyz=[.360+dx,side*.498,0],yaw_deg=-90*side)
 U=rz(az)*ry(np.pi/2 if low else 0)
 # Align the opening perpendicular to the observed cap direction.
 alpha=np.deg2rad(tilt) if low else 0
 beta=np.deg2rad(-side*90+da) if low else az
 delta=(beta-az+np.pi)%(2*np.pi)-np.pi
 h=grip if low else top
 tcp0=at+U.apply([0,0,h])
 aperture=2*(rad if low else .0205)
 goal=np.array([CX+[.012,.014,.001,-.012,.016,.002,.018,-.005,.010,.016,.008,.014,.013,.007,.012,.020][i],
   [-.019,.009,-.013,-.016,.002,.009,-.011,.007,-.008,.011,.003,-.014,.007,-.009,.008,.009][i],h+floor+touch])
 o=aperture+.018;closed=aperture-.0021
 initial=rz(az)*ry(alpha)*down*rz(flip*np.pi)
 final=rz(az+delta)*ry(alpha-np.pi/2 if low else 0)*down*rz(flip*np.pi)
 height=h+.121+abs(tcp0[1])*.035
 src=start[i];last=end[i];span=last-src
 pre=tcp0+np.array([0,0,.113] if low else [-.010,side*.038,.113])
 path=[];steps=[]
 def go(name,n,f,pt,G=initial,ap=o):
  prev=len(path);frm=round(src+span*f)
  if not prev:path.append((name,src,pt,G,ap));return
  _,s0,p0,R0,g0=path[-1]
  change=(G*R0.inv()).as_rotvec()
  for j in range(1,n+1):
   u=j/n;s=u**3*(10-15*u+6*u*u)
   path.append((name,s0+u*(frm-s0),p0+s*(pt-p0),Rot.from_rotvec(change*s)*R0,g0+s*(ap-g0)))
  steps.append([len(path)-1,name,frm])
 go('approach',0,0,pre)
 go('approach',26,.22,tcp0)
 go('grasp',13,.33,tcp0,initial,closed)
 high=np.r_[tcp0[:2],height]
 go('lift',40 if low else 33,.44,high,initial,closed)
 go('turn' if low else 'carry',max(100,int(np.linalg.norm((final*initial.inv()).as_rotvec())*60)+4) if low else 47,.65,np.r_[goal[:2],height],final,closed)
 go('lower',36,.72,goal,final,closed)
 go('release',13,.78,goal,final,o)
 # Keep the horizontal fingers apart until completely above the cap.
 go('withdraw',32,.9,goal+[0,0,.082],final,o)
 go('retreat',30,1,goal+[-.070,side*.126,.095],final,o)
 phase,source,xyz,rot,width=map(list,zip(*path));T=Rot.concatenate(rot)
 return mount,at,U,np.array(xyz),T,np.array(width),phase,np.array(source),steps
def prepare(i,**options):
 mount,at,U,xyz,T,w,phase,src,steps=plan(i,**options)
 m,xml=build(i,at,U,mount);q=solve(m,xyz,T)
 return mount,m,xml,xyz,T,w,phase,src,steps,q
if __name__=='__main__':
 for i in range(16):
  k,M,t,uv,at,a=fit(i);print(i,at.round(3),round(np.rad2deg(a)),k[0,0].round(0),flush=True)

def simulate(i,save=True,debug=False,**options):
 tick=time.perf_counter()
 mount,m,xml,xyz,T,w,phase,src,steps,q=prepare(i,**options)
 n=len(q);d=mj.MjData(m);ss=32
 ts=np.arange((n-1)*ss+1)/960;curve=CubicSpline(np.arange(n)/30,np.column_stack([q,w]),bc_type='clamped')
 path=curve(ts);rate=curve(ts,1)
 acc=curve(ts,2);ref=np.zeros(m.nv);effort=np.zeros(m.nv)
 d.qpos[:7]=q[0];d.qpos[7:9]=w[0]/2;mj.mj_forward(m,d)
 baserot=rz(np.deg2rad(-mount['yaw_deg']));base=baserot.apply(xyz-mount['translation_xyz']);bq=(baserot*T).as_quat()
 names=[m.geom(j).name or m.body(m.geom_bodyid[j]).name for j in range(m.ngeom)]
 bot=m.body('obj_bottle').id;basket=m.body('obj_basket').id
 pads={m.geom(a+'_pad').id:j for j,a in enumerate(('left','right'))}
 frames=[];states=[];ill={};peak={};forces=np.zeros((len(path),2));contact=np.zeros(len(path),bool)
 ft=np.zeros(6);err=np.zeros((n,2));J=np.zeros((6,m.nv));speeds=np.zeros((len(path),2))
 for step,(pos,vel)in enumerate(zip(path,rate)):
  d.qpos[:7]=pos[:7];d.qvel[:7]=vel[:7];d.qfrc_applied[:7]=d.qfrc_bias[:7]
  ref[:7]=acc[step,:7];mj.mj_mulM(m,d,effort,ref)
  d.qfrc_applied[:7]+=effort[:7]-d.qfrc_passive[:7]-d.qfrc_constraint[:7]
  u=8500*(pos[7]/2-d.qpos[7:9])+34*(vel[7]/2-d.qvel[7:9]);d.qfrc_applied[7:9]=np.clip(u,-14,14)
  sample=step%ss==0
  if sample:val=d.qpos.copy();spd=d.qvel.copy()
  mj.mj_step(m,d)
  pairs=set()
  for j,c in enumerate(d.contact):
   a,b=c.geom
   if m.geom_bodyid[a]==bot:a,b=b,a
   pair=names[a]+' | '+names[b]
   if -c.dist>peak.get(pair,{}).get('depth_m',0):peak[pair]=dict(depth_m=-float(c.dist),substep=step)
   if m.geom_bodyid[b]==bot and a in pads:
    mj.mj_contactForce(m,d,j,ft);forces[step,pads[a]]+=max(0,ft[0])
   elif m.geom_bodyid[b]==bot and (m.geom_bodyid[a]in(0,basket)):
    which='table' if m.geom_bodyid[a]==0 else 'obj_basket'
    pairs.add(('obj_bottle',which))
    if names[a]=='floor':contact[step]=True
   else:ill[pair]=ill.get(pair,0)+1
  mj.mj_jacSite(m,d,J[:3],J[3:],m.site('tcp').id)
  speeds[step]=np.linalg.norm((J[:,:7]@vel[:7]).reshape(2,3),axis=1)
  if not sample:continue
  j=step//ss;f=forces[step];body=d.body(bot);tcp=d.site('tcp')
  err[j]=[np.linalg.norm(tcp.xpos-xyz[j]),(Rot.from_matrix(tcp.xmat.reshape(3,3))*T[j].inv()).magnitude()]
  obs=dict(pos_xyz_world=body.xpos.copy(),quat_xyzw_world=np.roll(body.xquat,-1),linear_velocity_world_m_s=spd[9:12],angular_velocity_body_rad_s=spd[12:15])
  states.append(dict(frame_idx=j,timestamp_s=j/30,qpos=val,qvel=spd,objects={'obj_bottle':obs},object_contacts=sorted(pairs)))
  delta=w[j]-w[max(j-1,0)]
  row=dict(pos_xyz_world=xyz[j],quat_xyzw_world=T[j].as_quat(),pos_xyz_base=base[j],quat_xyzw_base=bq[j],joint_positions_rad=val[:7],joint_velocities_rad_s=spd[:7],
   finger_qpos_m=val[7:9],gripper_width_m=val[7:9].sum(),gripper_setpoint_m=w[j],gripper_cmd='close'if delta<-1.e-7 else 'open'if delta>1.e-7 or f.min()<.01 else 'hold',
   contact_flag=f.max()>.01,opposing_contact=f.min()>.01,contact_object='obj_bottle' if f.max()>.01 else None,pad_normals_N=f)
  frames.append(dict(frame_idx=j,timestamp_s=j/30,phase=phase[j],source_time_s=src[j]/30,source_frame_idx=round(src[j]),is_corrected_from_human=True,correction_tag='upright_basket_transfer' if i<8 else 'turn_above_rim',arm=row))
 vals=np.array([r['qpos']for r in states]);origin=vals[:,9:12];att=Rot.from_quat(np.roll(vals[:,12:16],-1,axis=1))
 axis=att.apply([0,0,1]);local=T.inv().apply(origin-xyz);active=forces.min(1)>.01
 carry=(np.array(phase)=='lift')|np.isin(phase,('turn','lower','carry'))
 steady=np.flatnonzero(carry)
 relative=local[steady]-local[steady[0]]
 drift=np.linalg.norm(relative,axis=1).max()
 maxpenetration=max([entry['depth_m']for entry in peak.values()]+[0])
 grasp=np.flatnonzero(active[::32]);stable=np.linalg.norm(origin[-12:]-origin[-1],axis=1).max()
 kin=dict(fk=err.max()<1.e-6,joints=((path[:,:7]>m.jnt_range[:7,0])&(path[:,:7]<m.jnt_range[:7,1])).all(),
   workspace=np.linalg.norm(base,axis=1).min()>=.25 and np.linalg.norm(base,axis=1).max()<=.8 and base[:,2].min()>=.01,
   speed=speeds[:,0].max()<=.6 and speeds[:,1].max()<=1.5 and abs(rate[:,:7]).max()<=2.175,
   accel=np.all(abs(curve(ts,2)[:,:7]).max(0)<B.ACC))
 ok=dict(**kin,opposed=active[steady[0]*ss:steady[-1]*ss+1].all(),relative=drift<.003,free_release=not active[-ss*12:].any(),
  clear=not ill,overlap=maxpenetration<=.003,final_upright=axis[-12:,2].min()>.999,inside=abs(origin[-1,0]-CX)<HX-.048 and abs(origin[-1,1])<HY-.048,
  seated=contact[-ss*12:].all() and stable<.0005 and abs(origin[-1,2]-floor)<.001,
  lifted=origin[:,2].max()>H+.018,initial_rest=abs(origin[0,2]-(0 if i<8 else rad))<.001 and abs(axis[0,2]-(1 if i<8 else 0))<.001)
 metrics=dict(max_substep_overlap_m=maxpenetration,max_joint_rad_s=abs(rate[:,:7]).max(),max_linear_m_s=speeds[:,0].max(),max_angular_rad_s=speeds[:,1].max(),max_fk_error_m=err[:,0].max(),
   peak_acc_rad_s2=abs(curve(ts,2)[:,:7]).max(0),max_grasp_drift_m=drift,final_pose=origin[-1],initial_axis=axis[0],final_axis=axis[-1],final_displacement_m=stable,
   bilateral_frames=[int(grasp[0]),int(grasp[-1])] if len(grasp)else [],max_pad_normal_N=forces.max(),substeps=len(ts),physics_hz=960)
 gate=dict(passed=all(ok.values()),checks=ok,metrics=metrics)
 print(i,options,'failed',[k for k,v in ok.items()if not v],ill,'peak',round(maxpenetration*1000,3),'drift',round(drift*1000,3),'final',origin[-1].round(4),'joint',round(metrics['max_joint_rad_s'],2),'acc',np.round(metrics['peak_acc_rad_s2'],2),flush=True)
 if save and gate['passed']:
  out=target(i);out.mkdir(parents=True,exist_ok=True)
  (out/'scene.xml').write_text(xml);write(out/'mount.json',{'arm':mount});write(out/'gate.json',gate)
  write(out/'physics.json',dict(substeps=len(ts),physics_hz=960,unexpected_robot_contact_count=sum(ill.values()),unexpected_pairs=ill,all_contact_peaks=peak,all_contact_peak_m=maxpenetration))
  write(out/'eef_trajectory.json',frames);write(out/'object_states.json',states)
  write(out/'waypoints.json',dict(keys=steps,settings=options,elapsed_s=time.perf_counter()-tick))
  np.savez_compressed(out/'state.npz',qpos=vals,qvel=np.array([r['qvel']for r in states]),contact_N=forces,source_frame=src,phase=phase)
 if debug:
  idx=np.flatnonzero(np.diff(active.astype(int))); print("events",len(idx),(idx[:14]/32).round(2),(idx[-14:]/32).round(2),"peak",peak,flush=True)
  for jj in np.r_[steady[::14],steady[-1]]: print(jj,phase[jj],np.round((local[jj]-local[steady[0]])*1000,2),np.round(forces[jj*32],1),round(origin[jj,2],3),round(axis[jj,2],3))
 return gate
