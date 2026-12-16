"""Object-centric dual Panda retargeting. World X forward, Y left, Z up, table z=0."""
import csv,json,math,sys,time
from pathlib import Path
from collections import Counter
from copy import deepcopy
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import mujoco as mj

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'panda'
ARM_XML=BASE/'01_sort_fruit/scene.xml'
HZ,SS=30,32
DT=1/(HZ*SS)
TCP=.1029
SIDES=['left','right']
VEL=np.array([2.175]*4+[2.610]*3)
ACC=np.array([15.,7.5,10,12.5,15,20,20])
JERK=np.array([7500,3750,5000,6250,7500,10000,10000])
AIDX=np.r_[0:7,9:16]
FIDX=np.r_[7:9,16:18]
def write(path,content):
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(str(type(x)))
    path.write_text(json.dumps(content,default=conv,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
def fmt(x):
    if isinstance(x,str):return x
    if np.ndim(x)==0:return str(x)
    return ' '.join(f'{i:.12g}' for i in x)
def add(parent,tag,**kwargs):return ET.SubElement(parent,tag,{k:fmt(v) for k,v in kwargs.items()})
def quat(yaw):return np.roll(Rot.from_euler('z',yaw,degrees=True).as_quat(),1)
def camera(el,eye,target,fovy):
    z=np.subtract(eye,target);z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    el.attrib.update(pos=fmt(eye),xyaxes=fmt(np.r_[x,np.cross(z,x)]),fovy=fmt(fovy))
def rgb(x):return [c/255 for c in x]+[1.]
def geometry(body,name,pos,half,c,kind='box',cosmetic=False,**opts):
    if cosmetic:opts.update(contype=0,conaffinity=0,mass=0,group=2)
    return add(body,'geom',name=name,type=kind,size=half,pos=pos,rgba=rgb(c),**opts)
def new_object(w,name,at,yaw=0,free=True):
    body=add(w,'body',name='obj_'+name,pos=at,quat=quat(yaw))
    if free:add(body,'freejoint',name=name+'_free')
    return body

def two_arms(mounts):
    root=ET.parse(ARM_XML).getroot()
    root.set('model','dual_panda')
    root.find('compiler').set('meshdir','../../panda/model/assets')
    root.find('option').set('timestep',str(DT))
    assets=root.find('asset')
    for e in list(assets):
        if e.get('name') in ('surface','peel'):assets.remove(e)
    w=root.find('worldbody'); original=w.find("body[@name='link0']")
    for e in list(w):
        if e.tag!='light' and e.get('name')!='overview':w.remove(e)
    camera(w.find('camera'),[-1.52,-.35,1.27],[.35,0,.305],53.)
    # Duplicate the coupled finger tendons and self-collision exclusions.
    extras={n:list(root.find(n)) for n in ['tendon','equality','contact']}
    for tag in extras:root.find(tag).clear()
    def renamed(node,side):
        out=deepcopy(node)
        for e in out.iter():
            for attr in ('name','joint','joint1','joint2','body1','body2'):
                if e.get(attr):e.set(attr,side+'_'+e.get(attr))
        return out
    for side in SIDES:
        body=renamed(original,side)
        body.attrib.update(pos=fmt(mounts[side]['translation_xyz']),quat=fmt(quat(mounts[side]['yaw_deg'])))
        w.append(body)
        for tag,items in extras.items():
            for item in items:root.find(tag).append(renamed(item,side))
    geometry(w,'table',(.36,0,-.023),(.6,.82,.023),(157,144,120),solref=(.003,1))
    return root

def build(path,mounts,objects):
    root=two_arms(mounts)
    objects(root.find('worldbody'))
    ET.indent(root)
    ET.ElementTree(root).write(path/'scene.xml',encoding='unicode')
    write(path/'mount.json',mounts)
    model=mj.MjModel.from_xml_path(str(path/'scene.xml'))
    assert [model.joint(i).name for i in [0,7,9,16]]==['left_joint1','left_finger_joint1','right_joint1','right_finger_joint1']
    return model

class Timeline:
    """One 30 Hz clock shared by both hands. A pose is x,y,z,yaw_deg,jaw_setpoint_m."""
    def __init__(self,l,r,start=0):
        self.key=[(0,'ready',start,np.array([l,r],float))]
    def go(self,name,n,source_frame,l=None,r=None):
        i,_,src,old=self.key[-1]
        assert source_frame>=src and n>=1
        self.key.append((i+n,name,source_frame,np.array([old[0] if l is None else l,old[1] if r is None else r],float)))
    def samples(self):
        phase=[];src=[];pose=[]
        for (a,_,t0,prev),(b,name,t1,nxt) in zip(self.key,self.key[1:]):
            for j in range(a+(a>0),b+1):
                u=(j-a)/(b-a)
                phase.append(name);src.append(t0+u*(t1-t0))
                pose.append(prev+(nxt-prev)*u**3*(10-15*u+6*u*u))
        return phase,np.asarray(src),np.asarray(pose)
def goal_quat(yaw):
    return (Rot.from_euler('z',yaw,degrees=True)*Rot.from_euler('x',np.pi)).as_quat()

def solve(m,side,poses,seed=None):
    """Damped least squares with continuation and independent world-frame FK errors."""
    d=mj.MjData(m)
    sid=m.site(side+'_tcp').id
    off=SIDES.index(side)*9
    hand=m.body(side+'_hand').id
    J=np.zeros((6,m.nv))
    lo,hi=m.jnt_range[off:off+7].T
    if seed is None:seed=[0,-.35,0,-2.2,0,1.8,.78]
    q=np.array(seed,float);qs=[];stats=[]
    for i,(pose,R) in enumerate(zip(poses,Rot.from_quat(goal_quat(poses[:,3])).as_matrix())):
        for j in range(140):
            d.qpos[off:off+7]=q
            mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            b=d.body(hand)
            orient=b.xmat.reshape(3,3)
            tcp=b.xpos+TCP*orient[:,2]
            err=np.r_[pose[:3]-tcp,Rot.from_matrix(R@orient.T).as_rotvec()]
            mj.mj_jac(m,d,J[:3],J[3:],tcp,hand)
            jac=J[:,off:off+7]
            if np.linalg.norm(err)<1.e-9:break
            step=jac.T@np.linalg.solve(jac@jac.T+1.e-7*np.eye(6),err)
            q=np.clip(q+step/max(1.,np.abs(step).max()/.18),lo+.012,hi-.012)
        if np.linalg.norm(err)>1.e-6:
            raise ValueError((side,i,pose,q,err))
        qs.append(q.copy())
        stats.append([np.linalg.norm(err[:3]),np.linalg.norm(err[3:]),np.linalg.svd(jac,compute_uv=False)[-1]])
    return np.array(qs),np.array(stats)

def kinematics(m,side,poses,q,stats,mount):
    n=len(poses);d=mj.MjData(m);j=np.zeros((6,m.nv))
    off=SIDES.index(side)*9;sl=slice(off,off+7)
    curve=CubicSpline(np.arange(n)/HZ,q,bc_type='clamped')
    tt=np.arange((n-1)*SS+1)*DT
    dense=curve(tt);dv=curve(tt,1)
    peak,acc,jerk=[np.abs(curve(tt,i)).max(0) for i in [1,2,3]]
    xyz=[];speed=[]
    lo,hi=m.jnt_range[sl].T
    margin=np.minimum(dense.min(0)-lo,hi-dense.max(0))
    bid=m.body(side+'_hand').id
    for a,b in zip(dense,dv):
        d.qpos[sl]=a
        mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
        h=d.body(bid)
        p=h.xpos+TCP*h.xmat.reshape(3,3)[:,2]
        mj.mj_jac(m,d,j[:3],j[3:],p,bid)
        xyz.append(p)
        speed.append(j[:,sl]@b)
    xyz=np.asarray(xyz)
    radii=np.linalg.norm(xyz-mount['translation_xyz'],axis=1)
    plane=np.linalg.norm((xyz-mount['translation_xyz'])[:,:2],axis=1)
    vel=np.linalg.norm(np.array(speed)[:,:3],axis=1).max()
    omega=np.linalg.norm(np.array(speed)[:,3:],axis=1).max()
    mask=stats[:,:2].max(1)<1.e-6
    checks=dict(ik=mask.all(),joint_limits=margin.min()>0,joint_velocity=np.all(peak<VEL),acceleration=np.all(acc<ACC),
      jerk=np.all(jerk<JERK),workspace=radii.min()>=.25 and radii.max()<=.80 and plane.min()>=.25 and plane.max()<=.80 and xyz[:,2].min()>=.01,
      continuous=vel<=.6 and omega<=1.5)
    return dict(passed=all(checks.values()),checks=checks,frames=n,ik_solved=mask.sum(),ik_success_rate=mask.mean(),
      max_fk_error_m=stats[:,0].max(),max_fk_error_rad=stats[:,1].max(),min_jacobian_singular_value=stats[:,2].min(),
      max_linear_m_s=vel,max_angular_rad_s=omega,max_joint_rad_s=peak.max(),peak_velocities_rad_s=peak,
      peak_accelerations_rad_s2=acc,peak_jerks_rad_s3=jerk,min_joint_margins_rad=margin,
      radius_min_max_m=[radii.min(),radii.max()],planar_min_max_m=[plane.min(),plane.max()],z_min_m=xyz[:,2].min())

def entities(m):
    return [m.body(i).name for i in range(m.nbody)
            if m.body(i).name.startswith('obj_') and m.body_jntnum[i]]
def simulate(m,phase,source,poses,q,mounts,targets,source_fps,verbose=False):
    """Split prescribed seven-axis servos, force-limited jaws and free rigid bodies.
    No motion or external force is prescribed for any task object.
    """
    d=mj.MjData(m)
    names=entities(m);n=len(phase)
    knots=np.arange(n)/HZ
    cmd=np.column_stack([q[0],q[1],poses[:,:,4]])
    dense=CubicSpline(knots,cmd,bc_type='clamped')
    tt=np.arange((n-1)*SS+1)*DT
    path=dense(tt);rates=dense(tt,1)
    d.qpos[AIDX]=path[0,:14]
    d.qpos[FIDX]=np.repeat(path[0,14:]/2,2)
    mj.mj_forward(m,d)
    world_rot=[Rot.from_euler('z',mounts[s]['yaw_deg'],degrees=True) for s in SIDES]
    base_xyz=[rot.inv().apply(poses[:,a,:3]-mounts[s]['translation_xyz']) for a,(s,rot) in enumerate(zip(SIDES,world_rot))]
    world_q=[goal_quat(poses[:,a,3]) for a in range(2)]
    base_q=[(world_rot[a].inv()*Rot.from_quat(world_q[a])).as_quat() for a in range(2)]
    cols=[m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    bodies=[m.body(i).name or 'world' for i in m.geom_bodyid]
    arm=[next((j for j,s in enumerate(SIDES) if b.startswith(s+'_')),-1) for b in bodies]
    pads={m.geom(f'{side}_{finger}_pad').id:(a,b) for a,side in enumerate(SIDES) for b,finger in enumerate(SIDES)}
    contact_forces=np.zeros((len(tt),2,2))
    illegal=Counter();hits=Counter();loadpairs=Counter();forces=np.zeros(6)
    arm_arm=0;maxpen=0.;frames=[];rows=[]
    minz=.8;err_pos=0.;err_ang=0.
    for step,(point,rate) in enumerate(zip(path,rates)):
        d.qpos[AIDX]=point[:14];d.qvel[AIDX]=rate[:14]
        d.qfrc_applied[AIDX]=d.qfrc_bias[AIDX]
        u=8500*(np.repeat(point[14:]*.5,2)-d.qpos[FIDX])+34*(np.repeat(rate[14:]*.5,2)-d.qvel[FIDX])
        d.qfrc_applied[FIDX]=np.clip(u,-14.,14.)
        sample=not step%SS
        if sample:
            pos=d.qpos.copy();vel=d.qvel.copy()
        mj.mj_step(m,d)
        touching=[set(),set()]
        pairs=set()
        for ix,ct in enumerate(d.contact):
            ga,gb=ct.geom
            if arm[gb]!=-1:ga,gb=gb,ga
            a,b=arm[ga],arm[gb]
            if a>=0:
                if b>=0 and a!=b:arm_arm+=1
                if ga in pads and bodies[gb] in targets[SIDES[a]]:
                    mj.mj_contactForce(m,d,ix,forces)
                    force=max(0.,forces[0])
                    contact_forces[step,a,pads[ga][1]]+=force
                    if force>.001:touching[a].add(bodies[gb])
                    hits[(cols[ga],cols[gb])]+=1
                    maxpen=max(maxpen,-ct.dist)
                else:
                    illegal[(cols[ga],cols[gb])]+=1
            else:
                pair=tuple(sorted([bodies[g] if bodies[g]!='world' else cols[g] for g in [ga,gb]]))
                pairs.add(pair)
        loadpairs.update(pairs)
        if not sample:continue
        i=step//SS
        obs={}
        for name in names:
            bb=d.body(name)
            child=m.body(name)
            start=m.jnt_dofadr[child.jntadr[0]]
            obs[name]=dict(pos_xyz_world=bb.xpos.copy(),quat_xyzw_world=np.roll(bb.xquat,-1),
               linear_velocity_world_m_s=vel[start:start+3],angular_velocity_body_rad_s=vel[start+3:start+6])
        frames.append(dict(frame_idx=i,timestamp_s=i/HZ,qpos=pos,qvel=vel,objects=obs,
                         object_contacts=sorted(pairs)))
        r=dict(frame_idx=i,timestamp_s=i/HZ,phase=phase[i],source_time_s=source[i]/source_fps,
               source_frame_idx=round(source[i]),is_corrected_from_human=True,correction_tag='synchronized_dual_panda')
        for a,side in enumerate(SIDES):
            tcp=d.site(side+'_tcp')
            err_pos=max(err_pos,np.linalg.norm(tcp.xpos-poses[i,a,:3]))
            err_ang=max(err_ang,(Rot.from_matrix(tcp.xmat.reshape(3,3))*Rot.from_quat(world_q[a][i]).inv()).magnitude())
            s=9*a;finger=pos[s+7:s+9];f=contact_forces[step,a].copy()
            move=poses[min(n-1,i+1),a,4]-poses[max(0,i-1),a,4]
            width=float(finger.sum())
            sub=dict(pos_xyz_world=poses[i,a,:3],quat_xyzw_world=world_q[a][i],pos_xyz_base=base_xyz[a][i],
                 quat_xyzw_base=base_q[a][i],joint_positions_rad=pos[s:s+7],joint_velocities_rad_s=vel[s:s+7],
                 finger_qpos_m=finger,gripper_width_m=width,gripper_setpoint_m=poses[i,a,4],
                 gripper_cmd='close' if move<-1e-7 else 'open' if move>1e-7 or width>.065 else 'hold',
                 contact_flag=f.max()>.01,opposing_contact=f.min()>.01,contact_object=sorted(touching[a])[0] if touching[a] and f.max()>.01 else None,
                 pad_normals_N=f)
            r[side]=sub
        for g in pads:
            x=d.geom(g)
            minz=min(minz,x.xpos[2]-abs(x.xmat.reshape(3,3)[2])@m.geom_size[g])
        rows.append(r)
        if verbose and i%10==0:print(i,phase[i],np.round(contact_forces[step].ravel(),2),[np.round(o['pos_xyz_world'],4).tolist() for o in obs.values()],sorted(pairs),flush=True)
    def counts(x):return {' | '.join(pair):int(c) for pair,c in x.items()}
    hist=contact_forces
    bilateral=np.min(hist,axis=2)>.01
    grips={}
    for idx,side in enumerate(SIDES):
        windows=np.flatnonzero(np.diff(np.r_[0,bilateral[:,idx],0])).reshape(-1,2)
        grips[side]=dict(opposing_contact_intervals_s=[[a*DT,b*DT] for a,b in windows],
                         peak_pad_normal_N=hist[:,idx,:].max(),bilateral_substeps=bilateral[:,idx].sum())
    report=dict(substeps=len(tt),physics_hz=HZ*SS,minimum_sampled_pad_clearance_m=minz,
          max_fk_position_error_m=err_pos,max_fk_rotation_error_rad=err_ang,max_pad_penetration_m=maxpen,
          unexpected_robot_contact_count=sum(illegal.values()),unexpected_pairs=counts(illegal),arm_arm_contacts=arm_arm,
          intended_pad_contacts=counts(hits),object_contact_substeps=counts(loadpairs),grips=grips,
          both_arms_simultaneously_gripping_s=np.all(bilateral,axis=1).sum()*DT)
    return rows,frames,report,hist

def to_csv(out,rows):
    def flat(row):
        result={}
        for key,val in row.items():
            if key not in SIDES:result[key]=val
            else:
                for key2,v in val.items():
                    name=key+'_'+key2
                    if np.ndim(v)==0:result[name]=v
                    else:
                        names=['x','y','z','w'] if key2.startswith(('pos_xyz','quat_xyzw')) else [str(i+1) for i in range(len(v))]
                        for a,b in zip(names,v):result[name+'_'+a]=b
        return result
    with (out/'eef_trajectory.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat(rows[0])))
        writer.writeheader()
        writer.writerows(flat(x) for x in rows)
