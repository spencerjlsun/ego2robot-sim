"""Arc-constrained quintics, Panda IK and dynamic normal-load simulation."""
from cell import *
from collections import Counter
# [raw frame, approximate azimuth of the tool in the frame relative to the bore].
# 0° points right, 90° down. The hole occludes part of the work.
A=[(0,-33),(32,-12),(54,-24),(81,-12),(100,-23),(150,35),(174,-23),(208,30),(228,10),
   (267,46),(290,91),(325,80),(360,49),(385,90),(404,37),(455,101),(503,134),
   (536,154),(554,129),(586,161),(623,127),(686,141),(724,198),(747,136),(779,190)]
B=[(893,14),(925,-14),(962,-59),(1010,-48),(1044,-60),(1084,-19),(1102,-29),
   (1153,-1),(1203,30),(1228,17),(1270,29),(1318,43),(1372,27),(1428,31),(1452,53),
   (1521,66),(1551,82),(1576,120),(1602,45),(1634,103),(1655,138),(1683,115),
   (1707,133),(1741,149),(1778,158),(1820,178),(1852,169),(1894,180),(1939,197),(1971,100)]
def plan():
    rows=[]
    def add(phase,a,r,z,src,pass_id,n=0,tag='align_bore'):
        nonlocal prev
        a0,r0,z0,t0=prev
        if n==0:n=max(9,round((src-t0)*.5),math.ceil(abs(a-a0)/4.0))
        for j in range(0 if not rows else 1,n+1):
            u=j/n
            h=u**3*(10-15*u+6*u*u)
            az,rad,depth=np.array([a0,r0,z0])+h*np.subtract([a,r,z],[a0,r0,z0])
            t=(t0+(src-t0)*u)
            ang=np.deg2rad(az)
            pos=C+[rad*np.sin(ang),rad*np.cos(ang),L+depth]
            rows.append(dict(frame_idx=len(rows),timestamp_s=len(rows)/F,phase=phase,pass_id=pass_id,
                        source_frame_idx=round(t),source_time_s=t/30,
                        pos_xyz_base=pos.tolist(),quat_xyzw_base=[1.,0.,0.,0.],
                        gripper_setpoint_m=.038,gripper_width_m=.038,gripper_cmd='hold',fixed_mount=True,
                        target_sector_deg=az,is_corrected_from_human=True,correction_tag=tag))
        prev=a,r,z,src
    prev=A[0][1],.0,.063,0
    for k,group in enumerate([A,B],1):
        t,a=group[0]
        z=-.014 if k==1 else -.021
        add('approach',a,.023,.025,max(t-23,0),k,12)
        add('insert',a,.040,z,max(t-11,0),k,12)
        add('engage',a,R-TIP+DR,z,t,k,11,'radial_preload')
        last=0
        for i,(t,a) in enumerate(group[1:]):
            diff=a-prev[0]
            tag='reverse_sweep' if diff*last<0 else 'arc_follow'
            add('polish',a,R-TIP+DR,z,t,k,tag=tag)
            last=diff
        add('unload',a,.036,z,min(t+12,1971),k,11,'radial_unload')
        add('withdraw',a,.017,.033,min(t+25,1971),k,14,'axial_clearance')
        if k==1:
            add('inspect',a,.0,.057,836,1,17,'clear_before_reentry')
            add('realign',B[0][1],.0,.057,854,2,13,'clear_before_reentry')
        else:add('retreat',a,.0,.071,1971,2,14,'axial_clearance')
    return rows
def run(m,rows,q):
    d=mj.MjData(m)
    d.qpos[:7]=q[0];d.qpos[7:9]=.019
    mj.mj_forward(m,d)
    cameras={k:get_cam(m,d,k) for k in ['wide','ego']}
    spline=CubicSpline(np.arange(len(q))/F,q,bc_type='clamped')
    tt=np.arange((len(q)-1)*SUB+1)*DT
    p,v=spline(tt),spline(tt,1)
    names=[m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    invalid=Counter();wrench=np.zeros(6)
    stats=[];states=[]
    for j in range(len(p)):
        d.qpos[:7]=p[j];d.qvel[:7]=v[j]
        d.qpos[7:9]=.019;d.qvel[7:9]=0.
        d.qfrc_applied[:9]=d.qfrc_bias[:9]
        if not j%SUB:raw=d.qpos.copy();rate=d.qvel.copy()
        mj.mj_step(m,d)
        load=0.;contacts=0
        for ix,c in enumerate(d.contact):
            ga,gb=names[c.geom1],names[c.geom2]
            if gb=='ball':ga,gb=gb,ga
            if ga=='ball' and gb.startswith('bore_'):
                mj.mj_contactForce(m,d,ix,wrench)
                load+=float(wrench[0]);contacts+=1
            else:invalid[(ga,gb)]+=1
        tip=d.site('tip').xpos
        vec=tip-C
        angle=np.rad2deg(np.arctan2(vec[0],vec[1]))
        if angle< -90:angle+=360
        tang=np.linalg.norm(vec[:2])
        if tang<1e-6:angle=0.0  # At the centre the azimuth is undefined.
        stats.append([load,tang,angle,vec[2],contacts])
        if not j%SUB:
            r=rows[j//SUB]
            r.update(joint_positions_rad=raw[:7].tolist(),joint_velocities_rad_s=rate[:7].tolist(),finger_qpos_m=raw[7:9].tolist(),
                     contact_flag=load>.05,contact_object='mold_bore' if load>.05 else None,
                     contact_pair='tool_to_bore',normal_force_N=load,tip_xyz_base=tip.copy().tolist(),
                     bore_azimuth_deg=angle,bore_azimuth_valid=tang>=1e-6,flex_xy_m=raw[9:].tolist(),tool_deflection_m=np.linalg.norm(raw[9:]))
            states.append(dict(frame_idx=r['frame_idx'],timestamp_s=r['timestamp_s'],qpos=raw.tolist(),qvel=rate.tolist(),
                   tip_xyz_base=r['tip_xyz_base'],normal_force_N=load,contact_flag=r['contact_flag'],bore_center_xyz_m=C.tolist()))
    arr=np.array(stats)
    active=np.zeros(len(tt),int)
    for k in [1,2]:
        ids=[r['frame_idx'] for r in rows if r['phase']=='polish' and r['pass_id']==k]
        active[(ids[0]-1)*SUB:ids[-1]*SUB+1]=k
    report=dict(steps=len(tt),rate_hz=F*SUB,unexpected_collisions={' / '.join(key):val for key,val in invalid.items()},
                peak_force_N=arr[:,0].max(),passes=[])
    for k in [1,2]:
        sub=arr[active==k]
        f=sub[:,0]
        sectors=np.unique(np.floor(sub[f>.05,2]).astype(int))
        report['passes'].append(dict(pass_id=k,min_normal_N=f.min(),peak_normal_N=f.max(),mean_normal_N=f.mean(),
                   loaded_samples=len(f),missing_contact=int(np.sum(f<=.05)),sampled_degrees=len(sectors),
                   depth_m=-np.mean(sub[:,3]),angle_span_deg=[min(sub[:,2]),max(sub[:,2])],
                   travel_m=float(R*np.sum(abs(np.diff(np.deg2rad(sub[:,2])))))))
    return states,cameras,report,arr
def build():
    m=model();rows=plan()
    q,stats=ik(m,rows)
    states,camera,report,series=run(m,rows,q)
    print(len(rows),report,flush=True)
    write(ROOT/'object_states.json',states);write(ROOT/'physics.json',report)
    write(ROOT/'camera_pair.json',camera);write(ROOT/'motion.json',rows)
    np.savez_compressed(ROOT/'forces_960hz.npz',normal_N=series[:,0],tip_radius_m=series[:,1],
                  azimuth_deg=series[:,2],azimuth_valid=series[:,1]>=1.e-6,height_relative_to_face_m=series[:,3],contact_points=series[:,4].astype('i'))
if __name__=='__main__':build()
