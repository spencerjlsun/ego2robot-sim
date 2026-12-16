"""Fixed-tool retargeting for uncut YouCook2 intervals. Adapted from the project grain contact solver."""
from proposals import *
import imageio_ffmpeg as ff
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from pathlib import Path
import shutil
A=R.parents[1]/'outputs'
WROOT=A/'research/13_youtube'
sys.path.insert(0,str(WROOT))
from whisk import initial,CENTER,HZ,LEN,TCP,INNER,inverse,CREDIT,CubicSpline,quintic,mixing,mj,save
SUB=32;DT=1/960
spec={'batter_in':('v6_whisk_batter','A',0,107,5,'Stir flour into the wet center'), 'batter_out':('v6_whisk_batter','A',108,196,4,'Whisk batter and lift the tool'), 'eggs':('v6_beat_eggs','B',97,170,5,'Beat the eggs in the glass bowl')}
def schedule(k):
 eid,_,lo,hi,turns,_=spec[k]
 # Uncalibrated source. Turn count is a robot parameter.
 rows=[]
 def append(name,u,v,n,src):
  t0=rows[-1][2]if rows else lo
  for i in range(1 if rows else 0,n+1):
   rows.append((name,np.array(u)+(np.array(v)-u)*quintic(i/n),round(t0+(src-t0)*i/n)))
 x,y=CENTER;z=LEN+.0266
 a=k=='batter_in';b=k=='eggs'
 append('dip' if a or b else 'engage',[x,y,z+(.071 if a or b else .006)],[x,y,z],24 if a or b else 8,13 if a else 107 if b else 110)
 append('engage',[x,y,z],[x+.033,y,z],15,18 if a else 111 if b else 113)
 t=rows[-1][-1];n=turns*62;end=104 if a else 165 if b else 150
 for j in range(1,n+1):
  f=j/n;bt=.12
  def ramp(f):
   if f<bt:return (f-.5*bt/np.pi*np.sin(2*np.pi*f/bt))*.5/(1-bt)
   if f>1-bt:return 1-ramp(1-f)
   return (f-.5*bt)/(1-bt)
  theta=2*np.pi*turns*ramp(f)*(1 if a else -1)
  rd=.033+(.029 if a else .028 if b else .029)*(.5-.5*np.cos(.5*theta))
  rows.append(('stir',np.r_[x+rd*np.cos(theta),y+rd*np.sin(theta),z],round(t+(end-t)*f)))
 final=rows[-1][1]
 if k=='batter_out':
  append('lift',final,final+[0,0,.096],29,173)
  append('hold above bowl',final+[0,0,.096],final+[0,0,.096],14,hi)
 else:append('pause',final,final,9,hi)
 return tuple(map(np.array,zip(*rows)))
def model(k,p):
 v=spec[k][1]
 tree=ET.parse(WROOT/v/'scene.xml')
 r=tree.getroot();r.find('compiler').set('meshdir',str(A/'expansion/panda/model/assets'))
 r.find('option').set('timestep',str(DT))
 for g in r.find('worldbody').findall('geom'):
  if g.get('name','').startswith('jar_'):r.find('worldbody').remove(g)
 tex=r.find('asset/texture[@name="oak"]');tex.set('file','oak.png');shutil.copy(WROOT/'oak.png',p/'oak.png')
 tree.write(p/'scene.xml',encoding='unicode')
 return mj.MjModel.from_xml_path(str(p/'scene.xml'))
def replay(m,k,export_camera=False):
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
            worst=max(worst,-float(c.dist))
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
    cut=-1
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
        peak_total_normal_N=load.max(),tool_contact_steps=int((load>.0001).sum()),max_substep_overlap_m=worst,
        max_grain_radius_m=max_dist,min_clearance_tool_sweep_envelope_m=INNER-.023-np.linalg.norm(xyz[:,:2]-CENTER,axis=1).max(),
        opposite_neighbors_initial_final=stats[[0,-1],0],centroid_distance_initial_final_m=stats[[0,-1],1])
    trace=dict(time_s=ts,load_N=load,contacts=hits)
    return labels,report,trace,dict(plan_and_ik_s=start-t0,physics_and_measurements_s=time.perf_counter()-start)
def physical(k):
 p=E/'episodes'/k;p.mkdir(exist_ok=True,parents=True)
 m=model(k,p); x,r,h,tm=replay(m,k)
 np.savez_compressed(p/'training.npz',**x);np.savez_compressed(p/'contacts.npz',**h)
 first,last=r['opposite_neighbors_initial_final'];d0,d1=r['centroid_distance_initial_final_m']
 checks=dict(actual_tool_contact=r['tool_contact_steps']>100,grain_containment=r['max_grain_radius_m']<.095,rim=r['min_clearance_tool_sweep_envelope_m']>.005,continuous=r['peak_linear_speed_m_s']<=.6 and r['peak_joint_speed_rad_s']<2.175,ik=r['frames']==r['ik_solved'],mixed=last-first>.15 and d1/d0<.8,tool_exit=(x['tip_xyz_base'][-1,2]>.073 if k=='batter_out' else x['tip_xyz_base'][-1,2]<.035),contact_depth=r['max_substep_overlap_m']<=.003,no_faults=not r['unexpected_pairs'],one_shot=not x['source_crosses_cut'].any())
 save(p/'gate.json',dict(passed=all(checks.values()),checks=checks,metrics=r,timing=tm))
 print(k,len(x['qpos']),float(last-first),float(d1/d0),r['max_substep_overlap_m'],[a for a in checks if not checks[a]],flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]or spec:physical(k)
