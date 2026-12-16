"""Bilateral twist-off from SmartDeer ep0002. IK, passive thread and contact replay."""
import sys, json, time, argparse, csv, hashlib, math
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
AUTHOR='Jianli Sun'
INSTITUTION='Institute of Automation, Chinese Academy of Science'
CREDIT=AUTHOR+' · '+INSTITUTION
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parents[1]/'expansion/09_dual'))
import dual as da
from dual import add, write, geometry as geom, HZ, SS, DT, SIDES
X=.395
MOUNTS={'left':dict(translation_xyz=[.30,.605,0.],yaw_deg=-90),
        'right':dict(translation_xyz=[.345,-.526,0.],yaw_deg=90)}
H=.205; PITCH=.006; SWEEP=112.; START=34.; SEPARATE=201.
LEFT=-999. # internal key for the single horizontal orientation
RLEFT=np.array([[0,1,0],[0,0,-1],[-1,0,0]],float)
ORIGINAL=da.goal_quat
def orientation(angle):
    a=np.asarray(angle)
    if np.all(a==LEFT):
        return np.tile(Rot.from_matrix(RLEFT).as_quat(),(len(a),1))
    return ORIGINAL(angle)
def scene():
    root=da.two_arms(MOUNTS)
    root.find('compiler').set('meshdir','../../expansion/panda/model/assets')
    world=root.find('worldbody')
    da.camera(world.find('camera'),[-1.52,-.22,1.10],[.395,0,.27],28.)
    add(root.find('asset'),'texture',type='skybox',builtin='gradient',rgb1=[.047,.095,.14],rgb2=[.21,.30,.38],width=512,height=512)
    world.find("geom[@name='table']").set('rgba','.32 .39 .46 1')
    root.insert(0,ET.Comment(' '+CREDIT+' '))
    b=da.new_object(world,'bottle',[X,0,.075])
    def cyl(g,n,z,r,h,rgb,mass=0.,**kw):
        return geom(g,n,[0,0,z],[r,h/2],rgb,'cylinder',cosmetic=not mass,mass=mass,**kw)
    cyl(b,'shell',0,.03,.15,[189,211,221],.205,friction=[.7,.004,.0001],solref=[.003,1])
    cyl(b,'neck',.097,.013,.044,[197,219,230],.018)
    cyl(b,'shoulder',.080,.025,.010,[190,213,222]);cyl(b,'shoulder2',.088,.019,.006,[193,215,224])
    cyl(b,'wrap',-.002,.03015,.075,[248,248,242])
    cyl(b,'scarlet',-.018,.03035,.035,[175,16,22])
    cyl(b,'neck_ring',.107,.016,.005,[178,27,30])
    cyl(b,'mouth',.1191,.010,.0003,[14,29,44])
    for j in [0,1,2,3]:
        cyl(b,'flute%d'%j,-.064+j*.005,.03035,.002,[166,194,210])
    for j in [0,1,2]:
        cyl(b,'groove%d'%j,.111+j*.003,.0145,.0012,[151,177,193])
    geom(b,'mark',[-.0302,-.001,.018],[.0004,.006,.006],[0,90,81],cosmetic=True,quat=[.92388,.38268,0,0])
    c=da.new_object(world,'cap',[X,0,H])
    cyl(c,'cap_shell',0,.017,.020,[197,18,21],.012)
    cyl(c,'cap_face',.0101,.0155,.0004,[224,32,33])
    for j in range(32):
        a=2*np.pi*j/32
        geom(c,'rib%d'%j,[.017*np.cos(a),.017*np.sin(a),0],[.00025,.00065,.0075],[222,38,30],'box',True,quat=da.quat(j*360/32))
    # A single visual index makes rotation legible. It changes neither mass nor contacts.
    geom(c,'turn_mark',[-.01735,0,0],[.0002,.0019,.008],[254,230,173],cosmetic=True)
    geom(c,'index',[-.0075,0,.0104],[.007,.0018,.00018],[254,230,173],cosmetic=True)
    ET.indent(root);ET.ElementTree(root).write(D/'scene.xml',encoding='unicode')
    write(D/'mount.json',MOUNTS)
    return mj.MjModel.from_xml_path(str(D/'scene.xml'))

def anchors():
    v=json.loads((D/'source/visual_extraction.json').read_text())
    phases=v['phases']
    assert v['cap_detached_observed'] and phases[5]['confidence']>.9
    f1,f2,free=[x['frame'] for x in v['landmarks'][1:]]
    # Keep the selected right-cap separation direction. Crucially, UV alone gives no metric displacement.
    u1,u2=[x['cap_center_uv'][0] for x in v['landmarks'][2:]]
    assert u2>u1
    return dict(start=phases[1]['start_frame'],stable=phases[1]['end_frame'],
                first=f1,last=f2,free=free,end=phases[5]['end_frame'])
def plan():
    ref=anchors()
    l=[X,0,.094,LEFT,.0575]
    p=lambda yaw,z,w,y=0:[X,y,H+z,yaw,w]
    a,b=START,START+SWEEP
    dh=PITCH*SWEEP/360
    tl=da.Timeline([X,.09,.106,LEFT,.079],p(a,.084,.053,-.071),ref['start'])
    tl.go('approach',21,30,[*l[:4],.079],p(a,.045,.052))
    tl.go('stabilize',14,ref['stable'],l,p(a,0,.052))
    tl.go('grasp',13,43,r=p(a,0,.0316))
    tl.go('turn_1',78,ref['first'],r=p(b,dh,.0316))
    tl.go('open',11,120,r=p(b,dh,.049))
    tl.go('reset',78,192,r=p(a,dh,.049))
    tl.go('regrasp',11,204,r=p(a,dh,.0316))
    tl.go('turn_2',78,ref['last'],r=p(b,dh*2,.0316))
    tl.go('lift',21,306,r=p(b,.060,.0316))
    tl.go('clear_right',30,ref['free'],r=p(b,.066,.0316,-.117))
    tl.go('hold',10,ref['end'])
    return tl
def solve(m,poses):
    q=[];stat=[]
    for i,s in enumerate(SIDES):
        out,stats=da.solve(m,s,poses[:,i],seed=([-1.2,1.2,.95,-2.6,2.5,1.7,-.4] if i==0 else None))
        q.append(out);stat.append(stats)
    return q,stat

class PassiveThread:
    """Compliant screw pair. No clock or commanded pose is used to free the cap."""
    def __init__(self,m):
        self.b,self.c=[m.body('obj_'+s).id for s in ('bottle','cap')]
        self.rest=0.;self.theta=0.;self.off=None;self.samples=[]
    def __call__(self,m,d):
        b,c=self.b,self.c
        R,U=d.xmat[b].reshape(3,3),d.xmat[c].reshape(3,3)
        M=R.T@U
        yaw=math.atan2(M[1,0],M[0,0])
        self.theta+=(yaw-self.theta+np.pi)%(2*np.pi)-np.pi
        distance=H-.075+PITCH*self.theta/(2*np.pi)
        dz=R[:,2]
        e=d.xpos[c]-d.xpos[b]-dz*distance
        if self.theta>=np.radians(SEPARATE) and self.off is None:self.off=float(d.time)
        d.xfrc_applied[[b,c]]=0.
        f=np.zeros(3)
        if self.off is None:
            wb,wc=R@d.qvel[21:24],U@d.qvel[27:30]
            omega=wc-wb
            w=omega@dz
            dv=d.qvel[24:27]-d.qvel[18:21]-np.cross(wb,dz*distance)-dz*(w*PITCH/(2*np.pi))
            f=-2100*e-6*dv
            self.rest=min(max(self.rest,self.theta-.02),self.theta+.02)
            torque=.18*np.cross(U[:,2],dz)-.00065*(omega-dz*w)-dz*(.001*w+.09*(self.theta-self.rest)+(f@dz)*PITCH/(2*np.pi))
            d.xfrc_applied[c,:3]=f
            d.xfrc_applied[c,3:]=torque
            d.xfrc_applied[b,:3]=-f
            d.xfrc_applied[b,3:]=-torque-np.cross(d.xipos[c]-d.xipos[b],f)
        self.samples.append([self.theta,self.off is None,np.linalg.norm(e),np.linalg.norm(f)])
def simulate(m,phase,src,poses,q):
    thread=PassiveThread(m)
    try:
        mj.set_mjcb_control(thread)
        rows,frames,report,hist=da.simulate(m,phase,src,poses,q,MOUNTS,dict(left=['obj_bottle'],right=['obj_cap']),30)
    finally:mj.set_mjcb_control(None)
    # mj_forward at t=0 precedes the first step
    trace=np.array(thread.samples[-len(hist):])
    assert len(trace)==len(hist)
    for r,t,obj in zip(rows,trace[::SS],frames):
        r.update(cap_relative_degrees=np.rad2deg(t[0]),thread_engaged=bool(t[1]))
        obj.update(thread_engaged=bool(t[1]),cap_relative_degrees=np.rad2deg(t[0]))
    report.update(detach_time_s=thread.off,peak_engaged_error_mm=trace[trace[:,1]>0,2].max()*1000,peak_passive_guide_force_N=trace[:,3].max())
    return rows,frames,report,hist

def samples(mode):
    """Sensitivity to clock/smoothing. Same task geometry in all modes."""
    tl=plan()
    if mode in ('constrained','without_release'):
        ph,src,p=tl.samples()
        if mode=='without_release':
            p[np.isin(ph,['open','reset','regrasp']),1,4]=.0316
        return ph,src,p
    ph=[];src=[];poses=[]
    for (i,_,a,p0),(j,label,b,p1) in zip(tl.key,tl.key[1:]):
        for frame in range(a+int(i!=0),b+1):
            ph.append(label);src.append(frame)
            poses.append(p0+(p1-p0)*((frame-a)/(b-a)))
    poses=np.asarray(poses)
    if mode=='smooth':
        poses=gaussian_filter1d(poses,3,axis=0,mode='reflect')
        poses[:,0,3]=LEFT
    return ph,np.asarray(src),poses

def check_success(state):
    # Object outcome at the end of the annotated subtask, plus grasp continuity.
    return bool(state['detached'] and state['relative_rotation_deg']>=SEPARATE
        and state['bottle_peak_translation_m']<=.004 and state['bottle_peak_tilt_deg']<=3
        and state['bottle_peak_yaw_deg']<=3 and state['final_right_offset_m']>.09
        and state['final_vertical_clearance_m']>.04 and state['right_holds_final']
        and state['left_holds_during_right_grasp'])
def metrics(rows,frames,report,hist):
    p=np.stack([f['qpos'] for f in frames])
    R=Rot.from_quat(np.roll(p[:,21:25],-1,axis=1)).as_matrix()
    bi=np.min(hist,axis=2)>.01
    both=np.all(bi,axis=1)
    starts=np.flatnonzero(np.diff(np.r_[0,both,0])>0)
    out=dict(detached=report['detach_time_s'] is not None,
         relative_rotation_deg=rows[-1]['cap_relative_degrees'],
         bottle_peak_translation_m=np.linalg.norm(p[:,18:21]-p[0,18:21],axis=1).max(),
         bottle_peak_tilt_deg=np.degrees(np.arccos(R[:,2,2].clip(-1,1))).max(),
         bottle_peak_yaw_deg=np.abs(np.degrees(np.arctan2(R[:,1,0],R[:,0,0]))).max(),
         final_right_offset_m=p[-1,19]-p[-1,26],
         final_vertical_clearance_m=p[-1,27]-.010-p[-1,20]-.119,
         right_holds_final=bi[-1,1],left_holds_during_right_grasp=bool(np.all(bi[bi[:,1],0])),
         raw_simultaneous_grip_intervals=len(starts))
    out['success']=check_success(out)
    return out

def run(m,mode):
    tic=time.perf_counter();ph,src,p=samples(mode)
    orig=da.goal_quat
    try:
        da.goal_quat=orientation
        q,stats=solve(m,p)
        kine={s:da.kinematics(m,s,p[:,i],q[i],stats[i],MOUNTS[s]) for i,s in enumerate(SIDES)}
        ik_elapsed=time.perf_counter()-tic
        rows,frames,sim,hist=simulate(m,ph,src,p,q)
    finally:da.goal_quat=orig
    outcome=metrics(rows,frames,sim,hist)
    ok=outcome['success'] and all(v['passed'] for v in kine.values()) and sim['unexpected_robot_contact_count']==0
    report=dict(author=AUTHOR,institution=INSTITUTION,mode=mode,passed=bool(ok),frames=len(rows),kinematics=kine,physics=sim,outcome=outcome,
       ik_check_seconds=ik_elapsed,wall_seconds=time.perf_counter()-tic,mujoco_version=mj.__version__)
    return rows,frames,report

def summary(report):
    kin=list(report['kinematics'].values());sim=report['physics'];out=report['outcome']
    failed=[s+'_'+k for s in SIDES for k,v in report['kinematics'][s]['checks'].items() if not v]
    if sim['unexpected_robot_contact_count']:failed.append('collision')
    if not out['success']:failed.append('object_outcome')
    return dict(mode=report['mode'],frames=report['frames'],passed=report['passed'],object_success=out['success'],
          max_linear_m_s=max(k['max_linear_m_s'] for k in kin),max_angular_rad_s=max(k['max_angular_rad_s'] for k in kin),
          peak_joint_rad_s=max(k['max_joint_rad_s'] for k in kin),peak_joint_accel_rad_s2=max(k['peak_accelerations_rad_s2'].max() for k in kin),
          min_IK_rate=min(k['ik_success_rate'] for k in kin),arm_contact_faults=sim['unexpected_robot_contact_count'],
          detachment_s=sim['detach_time_s'],final_angle_deg=out['relative_rotation_deg'],final_right_mm=out['final_right_offset_m']*1000,
          failure_modes='|'.join(failed),runtime_s=report['wall_seconds'])
def main():
    tic=time.perf_counter()
    m=scene();trials=[];full={}
    for mode in ('direct','smooth','without_release','constrained'):
        rows,frames,report=run(m,mode)
        trials.append(summary(report));full[mode]=report
        print(trials[-1],flush=True)
    assert report['passed']
    write(D/'validation_report.json',report)
    write(D/'ablation.json',full)
    with (D/'ablation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(trials[0]));w.writeheader();w.writerows(trials)
    np.save(D/'qpos.npy',np.stack([f['qpos'] for f in frames]))
    write(D/'object_states.json',frames)
    write(D/'eef_trajectory.json',rows);da.to_csv(D,rows)
    write(D/'dynamics_timing.json',dict(all_variants_including_io_s=time.perf_counter()-tic,main_run_s=report['wall_seconds']))
if __name__=='__main__':main()
