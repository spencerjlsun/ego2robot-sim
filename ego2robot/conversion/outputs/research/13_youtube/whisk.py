"""Jianli Sun · Institute of Automation, Chinese Academy of Science.
One frozen controller and granular surrogate for two different third-person source events.
No source image, audio or outside model is needed.
"""
from pathlib import Path
import numpy as np, mujoco as mj
import csv,json,time,math,hashlib,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from PIL import Image
from scipy.ndimage import gaussian_filter
ROOT=Path(__file__).resolve().parent
PANDA=ROOT.parent.parent/'expansion'/'panda'
HZ=30;SUB=20;DT=1/(HZ*SUB);TCP=.1029;LEN=.157
CENTER=np.array([.477,-.035]);INNER=.095
RADIUS=.0055;Z=.0306;FLOOR=.025
CREDIT=dict(author='Jianli Sun',affiliation='Institute of Automation, Chinese Academy of Science')
def read(f):return json.loads(Path(f).read_text())
def save(f,x):
    def serialize(a):
        if isinstance(a,np.ndarray):return a.tolist()
        if isinstance(a,np.generic):return a.item()
        raise TypeError(type(a))
    Path(f).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=serialize,allow_nan=False)+'\n')
def seq(a):return ' '.join('%.11g'%x for x in a)
def node(parent,tag,**kwargs):
    return ET.SubElement(parent,tag,{k:seq(v) if isinstance(v,(tuple,list,np.ndarray)) else str(v) for k,v in kwargs.items()})
def geom(parent,name,pos,size,rgba,shape='box',dec=False,**kw):
    if dec:kw.update(contype=0,conaffinity=0,mass=0,group=2)
    return node(parent,'geom',name=name,type=shape,pos=pos,size=size,rgba=rgba,**kw)
def camera(w,name,eye,look,fov):
    ray=np.subtract(look,eye);ray/=np.linalg.norm(ray);rt=np.cross(ray,[0,0,1]);rt/=np.linalg.norm(rt)
    node(w,'camera',name=name,pos=eye,xyaxes=np.r_[rt,np.cross(rt,ray)],fovy=fov)
def initial():
    pts=[]
    for j in range(-8,9):
        for i in range(-8,9):
            xy=np.array([i+.5*(j%2),.8660254*j])*.0124
            if .025<np.linalg.norm(xy)<.084:pts.append(xy+CENTER)
    return np.array(pts)
def texture(p):
    y,x=np.indices((1024,1024))
    rng=np.random.default_rng(3322)
    def noise(a,b):
        q=gaussian_filter(rng.normal(size=x.shape),(a,b),mode='wrap');return q/q.std()
    u=x+3*noise(65,25)+2*noise(28,45)
    h=1+.023*noise(60,3)+.018*noise(25,.9)+.008*noise(1,1)+.007*np.sin(u*1.4)+.014*np.sin(u*.33)
    im=np.uint8(np.clip(h[:,:,None]*np.array([206,164,114]),0,255))
    Image.fromarray(im).save(p)
def build(k):
    folder=ROOT/k
    tree=ET.parse(PANDA/'model/panda.xml');r=tree.getroot()
    for tag in ('actuator','keyframe'):r.remove(r.find(tag))
    r.find('compiler').set('meshdir','../../../expansion/panda/model/assets')
    r.find('option').attrib.update(timestep=str(DT),gravity='0 0 -9.81',integrator='implicitfast',iterations='36',tolerance='1e-9',solver='Newton',jacobian='sparse')
    vi=node(r,'visual');node(vi,'global',offwidth=1280,offheight=720)
    node(vi,'quality',shadowsize=2048,offsamples=4,numslices=64,numstacks=24)
    node(vi,'map',znear=.008,zfar=12,shadowscale=1.04)
    node(vi,'headlight',ambient=(.37,.39,.4),diffuse=(.25,.25,.25),specular=(.16,.16,.16))
    node(r,'statistic',center=(.4,-.03,.18),extent=1.31)
    assets=r.find('asset');w=r.find('worldbody')
    assets.find("material[@name='black']").set('rgba','.12 .16 .19 1')
    node(assets,'texture',type='2d',file='../oak.png',name='oak')
    node(assets,'material',name='top',texture='oak',specular=.08,shininess=.5,texrepeat=(5,5))
    node(assets,'material',name='steel',rgba=(.54,.62,.64,1),specular=.94,shininess=.68)
    node(w,'light',type='directional',pos=(.45,.55,1.7),dir=(-.23,-.38,-1),diffuse=(.54,.53,.48),specular=(.56,.54,.51),cutoff=61)
    node(w,'light',pos=(.73,-.8,1.),dir=(-.25,.6,-1),diffuse=(.20,.22,.25),specular=(.24,.26,.29),castshadow='false',cutoff=65)
    camera(w,'hero',(.815,-.562,.528) if k=='A' else (.520,-.454,.668),(.436,-.034,.110) if k=='A' else (.463,-.042,.099),32.)
    camera(w,'top',(.480,-.050,.850),(.477,-.035,.034),22.)
    node(w,'geom',name='counter',pos=(.48,0,-.031),size=(2.3,2.3,.031),type='box',material='top')
    x,y=CENTER
    slate=(.055,.217,.235,1) if k=='A' else (.09,.145,.231,1)
    pearl=(.94,.95,.9,1)
    # Ring and foot. Static parts are anchored. The bowl wall has a polygonal collision mesh.
    geom(w,'mat',(x,y,.004),(.141,.004),slate,'cylinder')
    geom(w,'mat_edge',(x,y,.008),(.135,.0004),(.69,.55,.32,1),'cylinder',True)
    geom(w,'mat_top',(x,y,.0085),(.133,.0005),slate,'cylinder',True)
    geom(w,'bowl_pedestal',(x,y,.012),(.083,.003),(.63,.73,.74,1),'cylinder')
    geom(w,'bowl_bottom',(x,y,.020),(.099,.005),(.78,.85,.82,1),'cylinder')
    for i in range(60):
        a=2*np.pi*i/60;t=np.array([np.cos(a),np.sin(a)])
        geom(w,'glass_%02d'%i,(*((INNER+.002)*t+CENTER),.049),(.002,.0052,.024),(.55,.78,.81,.295),
             euler=(0,0,a),condim=1,solref=(.004,1))
        for j,(rd,h,th) in enumerate([(.098,.073,.0018),(.098,.030,.0008)]):
            geom(w,f'ring_{j}_{i}',(*(rd*t+CENTER),h),(th,.0053,th),(.70,.86,.87,.83),dec=True,euler=(0,0,a))
    # Noninteractive worktop details.
    for j,(p,h) in enumerate([((.734,.245),.078),((.628,.285),.055)]):
        geom(w,'jar_base'+str(j),(*p,h/2),(.043,h/2),pearl,'cylinder',True)
        geom(w,'jar_lid'+str(j),(*p,h+.004),(.045,.004),(.46,.23,.113,1),'cylinder',True)
        geom(w,'jar_grip'+str(j),(*p,h+.013),(.010,.006),(.58,.35,.158,1),'cylinder',True)
    hand=w.find(".//body[@name='hand']")
    node(hand,'site',pos=(0,0,TCP),name='tcp',size=.001,rgba=(0,0,0,0))
    tool=node(hand,'body',name='adapter_whisk',pos=(0,0,TCP))
    node(tool,'inertial',pos=(0,0,.069),mass=.083,diaginertia=(.00023,.00023,.000048))
    geom(tool,'socket',(0,0,.007),(.012,.014,.022),slate,dec=True)
    geom(tool,'handle',(0,0,.054),(.012,.029),slate,'cylinder',True)
    for i,z in enumerate([.029,.075,.080]):
        node(tool,'geom',name=f'band{i}',type='cylinder',pos=(0,0,z),size=(.0128,.0014),contype=0,conaffinity=0,mass=0,material='steel')
    for i in range(8):
        a=np.pi*2*i/8;prev=np.array([0,0,.079])
        for j,b in enumerate(np.linspace(0,np.pi,10)[1:]):
            rd=.021*np.sin(b)**1.5
            point=np.array([rd*np.cos(a),rd*np.sin(a),.079+(.157-.079)*b/np.pi])
            node(tool,'geom',name=f'wire_{i}_{j}',type='capsule',size=.00115,fromto=np.r_[prev,point],
                 contype=0,conaffinity=0,mass=0,material='steel')
            prev=point
    # A four-lobe contact surrogate for the wire head. A small clear central zone admits the tool.
    for i in range(4):
        a=np.pi/2*i
        geom(tool,f'tine{i}',(.010*np.cos(a),.010*np.sin(a),.151),(.006,),(.6,.7,.75,1),'sphere',
            group=3,condim=1,solref=(.004,1),priority=2)
    node(tool,'site',pos=(0,0,LEN),name='tip',size=.001,rgba=(0,0,0,0))
    # Planar granular surrogate. No particle position is prescribed after initialization.
    pts=initial()
    for i,(xp,yp) in enumerate(pts):
        p=node(w,'body',name=f'p{i}',pos=(xp,yp,Z))
        for axis in ((1,0,0),(0,1,0)):node(p,'joint',type='slide',axis=axis,damping=.0042)
        if k=='A':color=(1,.87,.54,1) if xp<x else (.90,.38,.048,1)
        else:color=(.98,.66,.103,1) if xp<x else (.89,.265,.042,1)
        geom(p,f'grain{i}',(0,0,0),(RADIUS,),color,'sphere',mass=.00085,condim=1,solref=(.005,1),solimp=(.86,.95,.002))
    ET.indent(tree);tree.write(folder/'scene.xml',encoding='unicode')
    return mj.MjModel.from_xml_path(str(folder/'scene.xml'))
def quintic(u):return u**3*(10-15*u+6*u*u)
def schedule(k):
    ev=read(ROOT/k/'events.json');info=read(ROOT/k/'source.json')
    turns=int(ev['robot_turns_proposed']);lift=ev['tool_lifted_at_end']
    # Smooth variable-radius sweep. Same duration per turn in both clips, with centre entry.
    n=int(2.0*HZ*turns);rows=[]
    def store(phase,pos,src):
        rows.append((phase,np.r_[pos[:2],pos[2]+LEN],int(round(src))))
    s,t=ev['contact'];entry=ev['approach'][0];a,b=ev['repeat']
    depth=.0265
    for j in range(37):
        u=j/36;store('insert',(*CENTER,.125+(depth-.125)*quintic(u)),entry+(s-entry)*u)
    for j in range(1,16):
        u=j/15;store('engage',(*(CENTER+[.034*quintic(u),0]),depth),s+(a-s)*u)
    for j in range(1,n+1):
        u=j/n
        # Unit-mean speed with raised cosine ramps, C2 at the endpoints.
        beta=.12
        def integrate(t):
            if t<beta:return .5*(t-beta/np.pi*np.sin(np.pi*t/beta))/(1-beta)
            if t>1-beta:return 1-integrate(1-t)
            return (t-beta/2)/(1-beta)
        theta=2*np.pi*turns*integrate(u)
        rd=.034+.029*(.5-.5*np.cos(theta*.5))
        store('stir',(*(CENTER+rd*np.array([np.cos(theta),np.sin(theta)])),depth),a+(b-a)*u)
    final=rows[-1][1][:2]
    for j in range(1,13):
        u=j/12;store('pause',(*final,depth),b+(t-b)*u)
    end=info['last_frame']
    for j in range(1,37):
        u=j/36;store('lift' if lift else 'rest',(*final,depth+(.112*quintic(u) if lift else 0)),t+(end-t)*u)
    return np.array([r[0] for r in rows]),np.stack([r[1] for r in rows]),np.array([r[2] for r in rows])
def inverse(m,target):
    d=mj.MjData(m);J=np.empty((6,m.nv));lo,hi=m.jnt_range[:7].T
    q=np.array([0.,-.45,0.,-2.35,0.,1.9,np.pi/4]);out=[];errors=[]
    for xyz in target:
        for it in range(80):
            d.qpos[:7]=q;mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            hand=d.body('hand');R=hand.xmat.reshape(3,3);pos=hand.xpos+TCP*R[:,2]
            loss=np.r_[xyz-pos,Rot.from_matrix(np.diag([1,-1,-1])@R.T).as_rotvec()]
            mj.mj_jac(m,d,J[:3],J[3:],pos,m.body('hand').id);j=J[:,:7]
            if np.linalg.norm(loss)<1.e-9:break
            delta=j.T@np.linalg.solve(j@j.T+np.eye(6)*1e-7,loss)
            q=np.clip(q+delta/max(1.,abs(delta).max()/.18),lo+.015,hi-.015)
        if np.linalg.norm(loss)>1e-6:raise ValueError((len(out),q,xyz,loss))
        out.append(q.copy());errors.append([np.linalg.norm(loss[:3]),np.linalg.norm(loss[3:]),np.linalg.svd(j,compute_uv=False)[-1]])
    return np.asarray(out),np.asarray(errors)
def mixing(xy):
    left=initial()[:,0]<CENTER[0]
    near=np.argsort(cdist(xy,xy),axis=1)[:,1:7]
    opp=float((left[:,None]!=left[near]).mean())
    delta=np.linalg.norm(xy[left].mean(0)-xy[~left].mean(0))
    return opp,delta
def replay(m,k,export_camera=True):
    t0=time.perf_counter()
    ph,xyz,src=schedule(k);n=len(ph)
    q,e=inverse(m,xyz)
    spl=CubicSpline(np.arange(n)/HZ,q,bc_type='clamped')
    ts=np.arange((n-1)*SUB+1)*DT
    cmd=spl(ts);rate=spl(ts,1)
    d=mj.MjData(m);d.qpos[:7]=q[0];d.qpos[7:9]=.014
    mj.mj_forward(m,d);cam=d.camera('hero')
    r=np.diag([1.,-1.,-1.])@cam.xmat.reshape(3,3).T;t=-r@cam.xpos;f=360/np.tan(np.deg2rad(m.cam_fovy[0])*.5)
    if export_camera:save(ROOT/k/'camera.json',dict(R=r,t=t,K=[[f,0,639.5],[0,f,359.5],[0,0,1]],resolution=[1280,720],
        convention='Fixed simulated camera. OpenCV right, down, forward. cam = R @ base + t.'))
    qpos=np.empty((n,m.nq));qvel=np.empty((n,m.nv));load=np.zeros(len(ts));hits=np.zeros(len(ts),int)
    gnames=[m.geom(i).name for i in range(m.ngeom)];names=[m.body(i).name or 'world' for i in m.geom_bodyid]
    robots={'link'+str(i) for i in range(8)}|{'hand','left_finger','right_finger','adapter_whisk'}
    force=np.zeros(6);faults={};worst=0.;max_dist=0.
    start=time.perf_counter();pts=initial()
    for j in range(len(ts)):
        d.qpos[:7]=cmd[j];d.qvel[:7]=rate[j];d.qpos[7:9]=.014;d.qvel[7:9]=0
        d.qfrc_applied[:9]=d.qfrc_bias[:9]
        if j%SUB==0:qpos[j//SUB]=d.qpos;qvel[j//SUB]=d.qvel
        max_dist=max(max_dist,np.linalg.norm(d.qpos[9:].reshape(-1,2)+pts-CENTER,axis=1).max())
        mj.mj_step(m,d)
        for ci,c in enumerate(d.contact):
            a,b=c.geom
            if names[b] in robots:a,b=b,a
            if names[a] not in robots:continue
            if gnames[a].startswith('tine') and gnames[b].startswith('grain'):
                mj.mj_contactForce(m,d,ci,force);load[j]+=max(0.,float(force[0]));hits[j]+=1
                worst=max(worst,-c.dist)
            else:
                pair=(gnames[a] or names[a])+' / '+(gnames[b] or names[b]);faults[pair]=faults.get(pair,0)+1
    xy=pts+qpos[:,9:].reshape(n,-1,2)
    stats=np.array([mixing(frame) for frame in xy]);valid=np.arange(n)<n-1
    ev=read(ROOT/k/'events.json');cut=ev['cuts'][0]
    cover=np.r_[(src[:-1]<cut)&(src[1:]>=cut),False]
    labels=dict(phase=ph,frame_idx=np.arange(n),timestamp_s=np.arange(n)/HZ,qpos=qpos,qvel=qvel,q_rad=q,
        next_q_rad=np.vstack([q[1:],q[-1:]]),action_valid=valid,view_transition_valid=valid,
        source_frame_idx=src,source_crosses_cut=cover,source_pair_valid=valid&~cover,pos_xyz_base=xyz,
        pos_xyz_cam=xyz@r.T+t,quat_xyzw_base=np.tile([1.,0.,0.,0.],(n,1)),
        tip_xyz_base=xyz-[0,0,LEN],jaw_m=np.full(n,.028),next_width_target_m=np.full(n,.028),
        grain_xy_m=xy,group_a=(pts[:,0]<CENTER[0]),opposite_neighbors=stats[:,0],centroid_distance_m=stats[:,1],
        tool_load_N=load[::SUB],contact_flag=load[::SUB]>.0001,action_delta_m=np.diff(xyz,axis=0,append=xyz[-1:]))
    report=dict(**CREDIT,frames=n,hz=HZ,steps=len(ts),ik_solved=int((e[:,0]<1e-6).sum()),peak_fk_error_m=e[:,0].max(),
        peak_linear_speed_m_s=np.linalg.norm(np.diff(xyz,axis=0),axis=1).max()*HZ,peak_angular_speed_rad_s=0.,
        peak_joint_speed_rad_s=abs(rate).max(),minimum_singular_value=e[:,2].min(),unexpected_pairs=faults,
        peak_total_normal_N=load.max(),tool_contact_steps=int((load>.0001).sum()),peak_tool_overlap_m=worst,
        max_grain_radius_m=max_dist,min_clearance_tool_sweep_envelope_m=INNER-.023-np.linalg.norm(xyz[:,:2]-CENTER,axis=1).max(),
        opposite_neighbors_initial_final=stats[[0,-1],0],centroid_distance_initial_final_m=stats[[0,-1],1])
    trace=dict(time_s=ts,load_N=load,contacts=hits)
    return labels,report,trace,dict(plan_and_ik_s=start-t0,physics_and_measurements_s=time.perf_counter()-start)
if __name__=='__main__':
    for k in ('A','B'):
        m=build(k);x,r,h,t=replay(m,k)
        print(k,r,t,flush=True)
        np.savez_compressed(ROOT/k/'training.npz',**x)
        np.savez_compressed(ROOT/k/'contacts_600hz.npz',**h)
        save(ROOT/k/'physics.json',r);save(ROOT/k/'sim_time.json',t)
