# Jianli Sun | Institute of Automation, Chinese Academy of Science
"""A gravity-loaded terminal, two rectangular pins and an open two-channel fixture."""
import json,sys,math,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
CREDIT={'author':'Jianli Sun','affiliation':'Institute of Automation, Chinese Academy of Science'}
ROOT=Path(__file__).resolve().parent
F=15;SUB=64;DT=1/(F*SUB)
SIZE=np.array([.032,.024,.026]);PAD=SIZE[1]
L=.008;PIN=.003;SLOT=.005;PITCH=.016
Z0=.029;Z1=.046
P=np.array([.480,.055,Z0+SIZE[2]/2])
C=np.array([.480,-.075,Z1+SIZE[2]/2])
MODES=['direct','smoothed','corrected']
TCP=.1029
import time
from collections import Counter
from dual_control import VEL,ACC,JERK
from run_packing import check_grasp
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
VIS=json.loads((ROOT/'terminal/anchors.json').read_text())
PHASES=VIS['phases']
assert PHASES[0]['start_frame']==39 and PHASES[-1]['end_frame']==80
API_POINT=next(x['part_uv'] for x in VIS['landmarks'] if x['frame']==45)
# Fields: head-render frame, u,v of block centre, u,v of active receiver, visibility.
# At 43 the glove occludes the pick, so hold the last clear table offset.
MARKS=[[40,604,207,705,207,'visible'],[43,604,207,705,207,'held_from_40'],
       [44,622,200,716,211,'occluded_estimate'],[45,*API_POINT,720,211,'max_part_manual_slot'],
       [46,674,209,716,211,'partial'],[47,706,213,718,209,'partial'],
       [48,713,207,722,204,'partial'],[49,712,209,721,205,'partial'],
       [50,708,211,716,211,'partial'],[54,699,213,706,210,'partial'],
       [55,688,215,691,215,'partial']]
SCALE=(P[1]-C[1])/101
N=72
def ease(t):return t**3*(10-15*t+6*t*t)
def landmarks():
    marks=np.array([el[:5] for el in MARKS[1:]],float)
    xy=C[:2]-SCALE*(marks[:,1:3]-marks[:,3:5])[:,::-1]
    return marks[:,0],xy
def planar(mode):
    t=np.linspace(0,1,N+1)
    f,xy=landmarks()
    direct=np.stack([np.interp(43+12*t,f,axis) for axis in xy.T],1)
    if mode=='direct':return direct
    if mode=='smoothed':
        smooth=gaussian_filter1d(direct,sigma=6.,mode='nearest',axis=0)
        # Continuously join the same endpoints as the unsmoothed path.
        h=ease(t[:,None]);smooth+=(1-h)*(direct[0]-smooth[0])+h*(direct[-1]-smooth[-1])
        return smooth
    assert mode=='corrected'
    return P[:2]+ease(t[:,None])*(C-P)[:2]
def plan(mode):
    rows=[];xy=planar(mode)
    open_width=.042;closed=.0216
    prev=np.r_[P[:2],.148,open_width,39.]
    def step(phase,n,dest,z,w,f,track=None):
        nonlocal prev
        target=np.r_[dest,z,w,f]
        for i in range(int(len(rows)>0),n+1):
            a=i/n; val=prev+ease(a)*(target-prev)
            if track is not None:val[:2]=track[i]
            fr=prev[4]+a*(f-prev[4])
            tag={'direct':'slot_relative_pixels','smoothed':'gaussian_xy','corrected':'fixture_axis'}[mode]
            rows.append(dict(frame_idx=len(rows),timestamp_s=len(rows)/F,source_frame_idx=round(fr),
                source_time_s=fr/15,human_phase=next(k['phase'] for k in PHASES if k['start_frame']<=round(fr)<=k['end_frame']),source_clip_frame=round(fr)-39,phase=phase,mode=mode,
                pos_xyz_base=val[:3].tolist(),quat_xyzw_base=[1.,0.,0.,0.],
                gripper_setpoint_m=val[3],gripper_cmd='close' if phase=='grasp' else 'open' if phase in ['release','retreat','approach','pre_grasp'] else 'hold',
                is_corrected_from_human=mode=='corrected',correction_tag=tag))
        prev=target
    pickup=P[2]+.001
    step('approach',10,P[:2],.114,open_width,40)
    step('pre_grasp',13,P[:2],pickup,open_width,41)
    step('grasp',9,P[:2],pickup,closed,PHASES[0]['end_frame']-1)
    step('lift',16,P[:2],.124,closed,PHASES[0]['end_frame'])
    goal=xy[-1]
    step('transfer',N,goal,.124,closed,round((PHASES[3]['start_frame']+PHASES[3]['end_frame'])/2),track=xy)
    step('pre_insert',15,goal,C[2]+.014,closed,round((PHASES[4]['start_frame']+PHASES[4]['end_frame'])/2))
    step('insert',13,goal,C[2]+.0017,closed,PHASES[5]['start_frame']+2)
    step('seat',7,goal,C[2]+.0017,closed,PHASES[5]['end_frame']-1)
    step('release',9,goal,C[2]+.0017,open_width,PHASES[-1]['start_frame'])
    step('retreat',15,goal,.136,open_width,PHASES[-1]['end_frame'])
    return rows
def simulate(m,rows,q):
    d=mj.MjData(m)
    t=np.arange(len(rows))/F
    dense=np.arange((len(rows)-1)*SUB+1)*DT
    sp=CubicSpline(t,np.c_[q,[r['gripper_setpoint_m'] for r in rows]],bc_type='clamped')
    cmd,v=sp(dense),sp(dense,1)
    d.qpos[:7]=q[0];d.qpos[7:9]=cmd[0,7]/2
    mj.mj_forward(m,d)
    names=[m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    bodies=[m.body(i).name for i in m.geom_bodyid]
    links=set(['link%d'%i for i in range(8)]+['hand','left_finger','right_finger'])
    states=[];forces=[];lookup=['left_pad','right_pad']
    illegal=Counter(); contacts=Counter();closures=[]
    wrench=np.zeros(6);jac=np.zeros((6,m.nv));geometry=[]
    for j,(u,du) in enumerate(zip(cmd,v)):
        i=j//SUB;r=rows[i]
        d.qpos[:7]=u[:7];d.qvel[:7]=du[:7]
        d.qfrc_applied[:7]=d.qfrc_bias[:7]
        d.qfrc_applied[7:9]=np.clip(8500*(u[7]/2-d.qpos[7:9])+34*(du[7]/2-d.qvel[7:9]),-14,14)
        sample=j%SUB==0
        if sample:pose=d.qpos.copy();vel=d.qvel.copy()
        mj.mj_step(m,d)
        f=np.zeros(4)
        for ci,c in enumerate(d.contact):
            a,b=c.geom
            if bodies[b] in links or (bodies[a] not in links and bodies[b]=='terminal'):a,b=b,a
            A,B=bodies[a],bodies[b]
            if A in links:
                if names[a] in lookup and B=='terminal':
                    mj.mj_contactForce(m,d,ci,wrench);f[lookup.index(names[a])]+=wrench[0]
                else:illegal[names[a]+'/'+names[b]]+=1
            elif A=='terminal' and names[b].startswith('guide_'):
                mj.mj_contactForce(m,d,ci,wrench)
                f[2 if names[a].startswith('pin') else 3]+=wrench[0]
                contacts[names[a]+'/'+names[b]]+=1
            elif A=='terminal' and not names[b].startswith('feeder_'):
                illegal[names[a]+'/'+names[b]]+=1
        forces.append(f)
        tcp=d.site('tcp')
        mj.mj_jac(m,d,jac[:3],jac[3:],tcp.xpos,m.body('hand').id)
        twist=jac[:,:7]@du[:7]
        clearance=min(d.geom(n).xpos[2]-abs(d.geom(n).xmat.reshape(3,3)[2])@m.geom(n).size for n in lookup)
        geometry.append([np.linalg.norm(twist[:3]),np.linalg.norm(twist[3:]),tcp.xpos[2],np.linalg.norm(tcp.xpos),
                       np.linalg.norm(tcp.xpos[:2]),clearance])
        if not sample:continue
        obj=d.body('terminal')
        tips=np.array([d.site('pin%d_end'%s).xpos for s in [-1,1]])
        err=tips[:,:2]-C[:2]-np.array([[-.008,0],[.008,0]])
        depths=Z1-tips[:,2]
        # Evaluate every corner at both ends, not just each pin centre.
        corner_error=[]
        for side in [-1,1]:
            g=d.geom('pin%d'%side)
            box=np.array([[a,b,c] for a in [-1,1] for b in [-1,1] for c in [-1,1]])
            points=g.xpos+(box*m.geom('pin%d'%side).size)@g.xmat.reshape(3,3).T
            offset=points[:,:2]-(C[:2]+[.008*side,0])
            corner_error.append(np.max(abs(offset))-SLOT/2)
        if r['phase'] in ['lift','transfer','pre_insert'] and min(f[:2])>.05:closures.append(check_grasp(m,d,'terminal'))
        r.update(joint_positions_rad=pose[:7].tolist(),joint_velocities_rad_s=vel[:7].tolist(),finger_qpos_m=pose[7:9].tolist(),
           gripper_width_m=float(sum(pose[7:9])),pad_normals_N=f[:2].tolist(),contact_flag=bool(max(f[:2])>.01),
           contact_object='terminal' if max(f[:2])>.01 else None,terminal_xyz_m=obj.xpos.copy().tolist(),
           terminal_quat_xyzw=np.roll(obj.xquat, -1).tolist(),pin_guide_N=f[2],housing_seat_N=f[3],
           pin_depth_m=depths.tolist(),peg_offset_m=np.linalg.norm(err,axis=1).tolist(),
           pin_xy_clearance_m=(-np.array(corner_error)).tolist(),pin_tips_m=tips.tolist())
        states.append(dict(frame_idx=i,timestamp_s=i/F,qpos=pose.tolist(),qvel=vel.tolist(),
          terminal_xyz_m=r['terminal_xyz_m'],terminal_quat_xyzw=r['terminal_quat_xyzw'],
          pad_normals_N=r['pad_normals_N'],pin_depth_m=r['pin_depth_m'],pin_guide_N=f[2],housing_seat_N=f[3]))
    forces=np.array(forces);geometry=np.array(geometry)
    loaded=np.isin([r['phase'] for r in rows],['lift','transfer','pre_insert'])
    active=np.repeat(loaded,SUB)[:len(forces)]
    last=rows[-1]
    peak=[abs(sp(dense,k)[:,:7]).max(0) for k in (1,2,3)]
    gap=np.minimum(cmd[:,:7]-m.jnt_range[:7,0],m.jnt_range[:7,1]-cmd[:,:7]).min()
    stats=dict(physics_steps=len(forces),simulator_warning_count=int(sum(d.warning.number)),min_loaded_pad_N=forces[active,:2].min(),
       missing_pad_samples=int(np.sum(forces[active,:2].min(1)<.05)),min_force_closure_margin=min(closures,default=0.),
       peak_guide_contact_N=forces[:,2].max(),guide_contact_substeps=int(np.count_nonzero(forces[:,2]>.01)),
       support_N=forces[-1,3],peak_support_N=forces[:,3].max(),seat_pairs=dict(contacts),unexpected_contacts=dict(illegal),
       peak_terminal_z_m=max(r['terminal_xyz_m'][2] for r in rows),final_pin_depth_m=last['pin_depth_m'],
       final_pin_radial_error_m=last['peg_offset_m'],final_signed_clearance_m=last['pin_xy_clearance_m'],
       final_terminal_position_error_m=np.linalg.norm(last['terminal_xyz_m']-C),
       final_finger_force_N=max(last['pad_normals_N']),end_drift_m=np.linalg.norm(np.subtract(last['terminal_xyz_m'],rows[-8]['terminal_xyz_m'])),
       max_linear_m_s=geometry[:,0].max(),max_angular_rad_s=geometry[:,1].max(),min_tcp_z_m=geometry[:,2].min(),
       radius_m=[geometry[:,3].min(),geometry[:,3].max()],planar_radius_m=[geometry[:,4].min(),geometry[:,4].max()],
       min_finger_z_m=geometry[:,5].min(),limits_margin_rad=gap,max_joint_rad_s=max(peak[0]),
       per_axis_dq=peak[0],per_axis_ddq=peak[1],per_axis_jerk=peak[2],joint_speed_pass=bool(np.all(peak[0]<VEL)),
       joint_acceleration_pass=bool(np.all(peak[1]<ACC)),joint_jerk_pass=bool(np.all(peak[2]<JERK)))
    return states,stats,forces
def predicates(a):
    return dict(held_and_lifted=a['min_loaded_pad_N']>.1 and a['missing_pad_samples']==0 and a['peak_terminal_z_m']>.10 and a['min_force_closure_margin']>0,
      both_pin_depths=all(.0075<=depth<=.0085 for depth in a['final_pin_depth_m']),
      both_pins_fit=min(a['final_signed_clearance_m'])>0,
      supported_by_housing=a['support_N']>.1,
      released_and_stable=a['final_finger_force_N']<.01 and a['end_drift_m']<.0005,
      no_out_of_scope_collision=not a['unexpected_contacts'] and a['simulator_warning_count']==0)
def check_success(metrics):return all(predicates(metrics).values())

def run(m,mode):
        t0=time.perf_counter()
        rows=plan(mode)
        q,stats=ik(m,rows)
        states,a,forces=simulate(m,rows,q)
        idx=[r['frame_idx'] for r in rows if r['phase']=='transfer']
        path=np.array([r['pos_xyz_base'] for r in rows])[idx[0]-1:idx[-1]+1]
        jerk=np.linalg.norm(np.diff(path,n=3,axis=0),axis=1)*F**3
        checks=dict(ik_solved=np.all(np.max(stats[:,:2],axis=1)<1.e-6),workspace=a['min_tcp_z_m']>=.01 and
          min(a['radius_m']+a['planar_radius_m'])>=.25 and max(a['radius_m']+a['planar_radius_m'])<=.80 and a['min_finger_z_m']>0,
          smooth_limits=a['joint_speed_pass'] and a['joint_acceleration_pass'] and a['joint_jerk_pass'] and a['limits_margin_rad']>0,
          tcp_speed=a['max_linear_m_s']<=.6 and a['max_angular_rad_s']<=1.5,
          finger_travel=all(0<=r['gripper_width_m']<=.08 for r in rows),
          no_unintended_contact=not a['unexpected_contacts'] and a['guide_contact_substeps']==0,
          task_success=check_success(a))
        result=dict(mode=mode,passed=all(checks.values()),object_success=check_success(a),frames=len(rows),hz=F,duration_s=len(rows)/F,
              ik_solved=int(np.sum(np.max(stats[:,:2],axis=1)<1.e-6)),ik_success_rate=np.mean(np.max(stats[:,:2],axis=1)<1.e-6),
              max_linear_m_s=a['max_linear_m_s'],max_angular_rad_s=a['max_angular_rad_s'],max_joint_rad_s=a['max_joint_rad_s'],
              max_transfer_jerk_m_s3=max(jerk),xy_path_m=np.sum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)),
              target_offset_mm=np.linalg.norm(path[-1,:2]-C[:2])*1000,
              end_peg_offset_mm=max(a['final_pin_radial_error_m'])*1000,
              min_insertion_depth_mm=min(a['final_pin_depth_m'])*1000,
              peak_pin_rim_N=a['peak_guide_contact_N'],peak_housing_seat_N=a['peak_support_N'],
              unexpected_arm_and_environment_pairs=len(a['unexpected_contacts']),pin_guide_substeps=a['guide_contact_substeps'],
              force_proxy_pass=a['min_force_closure_margin']>0 and a['missing_pad_samples']==0,
              retry_count=0,simulation_and_export_s=time.perf_counter()-t0)

        return rows,states,forces,result,checks,a
