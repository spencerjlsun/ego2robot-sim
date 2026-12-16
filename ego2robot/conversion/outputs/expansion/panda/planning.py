"""Object-state targets, piecewise rest-to-rest quintics and continuous Panda inverse kinematics."""
from scene import *
from scipy.spatial.transform import Rotation as Rot

def segments(k):
    """Each leg: label, destination TCP, servo aperture setpoint, duration in frames,
    source frame at end of leg, audit code. Each next leg inherits previous endpoint."""
    def above(p,z): return (*p[:2],z)
    if k==1:
        start=(.305,.155,.236,.077)
        legs=[
          ('approach',above(FRUIT,.129),.077,27,53,'vertical_pinch'),
          ('pre_grasp',FRUIT,.077,19,62,'vertical_pinch'),
          ('grasp',FRUIT,.0516,15,69,'vertical_pinch'),
          ('lift',above(FRUIT,.136),.0516,19,80,'rim_clearance'),
          ('transfer',(*BOWL,.136),.0516,31,97,'rim_clearance'),
          ('lower',(*BOWL,.047),.0516,18,108,'low_release'),
          ('release',(*BOWL,.047),.073,14,115,'low_release'),
          ('retreat',(*BOWL,.182),.073,22,133,'vertical_exit'),
          ('retreat',(.426,-.013,.244),.073,20,142,'vertical_exit')]
    elif k==2:
        pulled=(.330,*LIP[1:])
        start=(.34,-.111,.202,.055)
        legs=[
          ('approach',above(LIP,.14),.055,22,11,'pinch_lip'),
          ('pre_grasp',LIP,.055,16,18,'pinch_lip'),
          ('grasp',LIP,.0156,24,28,'pinch_lip'),
          ('pull',pulled,.0156,32,61,'rail_only'),
          ('settle',pulled,.0156,5,70,'rail_only'),
          ('release',pulled,.058,25,76,'two_grasps'),
          ('retreat',above(pulled,.153),.064,18,89,'two_grasps'),
          ('transfer',above(CUBE,.153),.069,32,104,'two_grasps'),
          ('pre_grasp',CUBE,.069,23,114,'cube_pinch'),
          ('grasp',CUBE,.0416,17,128,'cube_pinch'),
          ('lift',above(CUBE,.142),.0416,20,139,'clear_tray'),
          ('transfer',above(DROP,.142),.0416,29,154,'clear_tray'),
          ('lower',above(DROP,.037),.0416,19,163,'low_release'),
          ('release',above(DROP,.037),.067,15,170,'low_release'),
          ('retreat',above(DROP,.186),.067,24,180,'vertical_exit')]
    else:
        a,b,y=WIPE
        hold=.0396
        z=.0322
        pick=above(TOOL,.022)
        start=(.357,-.073,.209,.069)
        legs=[
          ('approach',above(TOOL,.125),.069,33,91,'short_side'),
          ('pre_grasp',pick,.069,20,101,'short_side'),
          ('grasp',pick,hold,18,110,'short_side'),
          ('lift',above(pick,.108),hold,17,121,'board_clearance'),
          ('transfer',(a,y,.108),hold,32,134,'board_clearance'),
          ('lower',(a,y,.040),hold,16,142,'flat_contact'),
          ('engage',(a,y,z),hold,8,150,'flat_contact'),
          ('wipe',(b,y,z),hold,28,169,'single_sweep'),
          ('settle',(b,y,z),hold,4,176,'flat_contact'),
          ('detach',(b,y,.110),hold,17,186,'board_clearance'),
          ('return',(*PARK,.110),hold,34,198,'controlled_park'),
          ('lower',(*PARK,.024),hold,20,203,'controlled_park'),
          ('release',(*PARK,.024),.068,18,209,'controlled_park'),
          ('retreat',(*PARK,.178),.068,31,221,'vertical_exit')]
    return start,legs

def plan(k):
    start,legs=segments(k)
    prev=np.array(start)
    src=0
    rows=[]
    for i,(phase,dest,width,duration,s,tag) in enumerate(legs):
        target=np.r_[dest,width]
        for j in range(0 if i==0 else 1,duration+1):
            u=j/duration
            z=u**3*(10-15*u+6*u*u)
            vec=prev+z*(target-prev)
            cmd='close' if phase=='grasp' else 'open' if phase=='release' or width>.055-1e-6 else 'hold'
            rows.append(dict(frame_idx=len(rows),timestamp_s=len(rows)/HZ,phase=phase,
                pos_xyz_base=vec[:3].tolist(),gripper_setpoint_m=float(vec[3]),gripper_cmd=cmd,
                source_time_s=(src+u*(s-src))/HZ,
                is_corrected_from_human=True,correction_tag=tag))
        prev=target
        src=s
    # Local +Z down, local Y (closing axis) along -Y or +X in robot_base.
    quat=[2**-.5,2**-.5,0.,0.]
    for r in rows: r['quat_xyzw_base']=quat
    return rows

def ik(m,rows,seed=None):
    """Damped Jacobian with warm starts. Keep the redundant coordinate on the same branch."""
    d=mj.MjData(m)
    tcp=m.site('tcp').id
    J=np.empty((6,m.nv))
    low,high=m.jnt_range[:7].T
    yaw=0 if rows[0]['quat_xyzw_base'][1]==0 else np.pi/2
    if seed is None and rows[0]['correction_tag']=='short_side': seed=[-.4,-.4,.2,-2.35,.05,1.9,-1.]
    if seed is None: seed=[0,-.45,0,-2.35,0,1.9,.785398-yaw]
    q=np.array(seed,dtype=float)
    qs=[]; stats=[]
    for r in rows:
        goal=Rot.from_quat(r['quat_xyzw_base']).as_matrix()
        for it in range(120):
            d.qpos[:7]=q
            mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            hand=d.body('hand')
            R=hand.xmat.reshape((3,3))
            point=hand.xpos+TCP*R[:,2]
            err=np.r_[r['pos_xyz_base']-point,Rot.from_matrix(goal@R.T).as_rotvec()]
            mj.mj_jac(m,d,J[:3],J[3:],point,m.body('hand').id)
            jac=J[:,:7]
            if np.linalg.norm(err)<1e-9: break
            step=jac.T@np.linalg.solve(jac@jac.T+1.e-7*np.eye(6),err)
            q=np.clip(q+step/max(1.,np.max(np.abs(step))/.18),low+.015,high-.015)
        if np.linalg.norm(err)>1.e-6:
            raise ValueError((r['frame_idx'],q,err))
        qs.append(q.copy())
        stats.append([np.linalg.norm(err[:3]),np.linalg.norm(err[3:]),np.linalg.svd(jac,compute_uv=False)[-1]])
    return np.array(qs),np.array(stats)
