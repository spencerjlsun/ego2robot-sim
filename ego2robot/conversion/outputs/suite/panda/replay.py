"""Physics replay. No welding, reparenting or teleporting objects at contact."""
from planning import *
from scipy.interpolate import CubicSpline
from collections import Counter

def run_physics(k,m,rows,q,verbose=False):
    n=len(rows)
    d=mj.MjData(m)
    knots=np.arange(n)/HZ
    times=np.arange((n-1)*SUBSTEPS+1)*DT
    aperture=np.array([r['gripper_setpoint_m'] for r in rows])
    spline=CubicSpline(knots,np.c_[q,aperture],bc_type='clamped')
    desired=spline(times)
    speed=spline(times,1)
    d.qpos[:7]=q[0]; d.qpos[7:9]=aperture[0]/2
    mj.mj_forward(m,d)
    camera=camera_info(m,d)
    obj=OBJECT[k-1]
    geom_names=[m.geom(i).name for i in range(m.ngeom)]
    bodies=[m.body(i).name or 'world' for i in m.geom_bodyid]
    robot=set(['link%d'%i for i in range(8)]+['hand','left_finger','right_finger'])
    allowed={'fruit':'fruit_skin','drawer':'front','cube':'orange','eraser':'case'}
    force=np.zeros(6)
    illegal=Counter()
    frames=[];hist=[];histsides=[]
    pairs=Counter(); maxpenetration=0
    for j,(p,v) in enumerate(zip(desired,speed)):
        # Prescribed joint servo at 960 Hz, ideal tracking of the arm, dynamic fingers.
        d.qpos[:7]=p[:7]; d.qvel[:7]=v[:7]
        d.qfrc_applied[:7]=d.qfrc_bias[:7]
        d.qfrc_applied[7:9]=np.clip(8500*(p[7]/2-d.qpos[7:9])+34*(v[7]/2-d.qvel[7:9]),-14,14)
        sample=j%SUBSTEPS==0
        if sample:
            qnow=d.qpos.copy(); vnow=d.qvel.copy()
        mj.mj_step(m,d)
        # mj_step uses contacts and body transforms from the beginning of this substep.
        touches={}; normal=0.; support=set()
        for cidx,c in enumerate(d.contact):
            a,b=c.geom
            if bodies[b] in robot: a,b=b,a
            A,B=bodies[a],bodies[b]
            ga,gb=geom_names[a],geom_names[b]
            if A in robot:
                if ga in ('left_pad','right_pad') and B in allowed and gb==allowed[B]:
                    mj.mj_contactForce(m,d,cidx,force)
                    touches.setdefault(B,[0.,0.])[int(A=='right_finger')]+=max(0.,float(force[0]))
                    pairs[(ga or A,gb or B)]+=1
                    maxpenetration=max(maxpenetration,-float(c.dist))
                else: illegal[(ga or A,gb or B)]+=1
            elif obj in (A,B) or 'compliant_felt' in (A,B):
                other=gb if A in (obj,'compliant_felt') else ga
                if other=='board':
                    mj.mj_contactForce(m,d,cidx,force)
                    normal+=float(force[0])
                support.add(other)
        contact=max(touches,key=lambda x:sum(touches[x]),default=None)
        side=touches.get(contact,[0.,0.])
        if max(side)<.01: contact=None
        if sample:
            i=j//SUBSTEPS;r=rows[i]
            # Derive gripper-centre coordinates and actual jaw opening from replay.
            pos=np.array(r['pos_xyz_base'])
            r.update(pos_xyz_cam=(camera['R']@pos+camera['t']).tolist(),
                     gripper_width_m=float(qnow[7:9].sum()),contact_flag=contact is not None,
                     contact_object=contact,joint_positions_rad=qnow[:7].tolist(),
                     joint_velocities_rad_s=vnow[:7].tolist(),finger_qpos_m=qnow[7:9].tolist(),
                     pad_normals_N=side,tool_board_contact=normal>.01,board_normal_N=normal)
            entity=d.body(obj)
            frames.append(dict(frame_idx=i,timestamp_s=i/HZ,body=obj,pos_xyz_base=entity.xpos.copy().tolist(),
                quat_xyzw_base=np.roll(entity.xquat, -1).tolist(),object_linear_velocity=vnow[9+(k==2):12+(k==2)].tolist(),
                compression_m=float(qnow[-1]) if k==3 else None,drawer_travel_m=float(qnow[9]) if k==2 else None,
                object_support_contacts=sorted(support),qpos=qnow.tolist(),qvel=vnow.tolist()))
            if verbose and (i%6==0 or 134<=i<=180 or i==n-1):
                print(i,r['phase'],np.round(entity.xpos,4),np.round(qnow[7:9]*1e3,2),contact,np.round(side,2),round(normal,3),round(qnow[9],5) if k==2 else '',support)
        hist.append([*side,normal,*(v[:7])])
        histsides.append(contact)
    if verbose: print('illegal',illegal,'pairs',pairs)
    history=np.asarray(hist)
    report={'substeps':len(times),'dt_s':DT,'unexpected_robot_contact_count':sum(illegal.values()),
            'unexpected_pairs':{' / '.join(p):v for p,v in illegal.items()},'allowed_pair_samples':{' / '.join(p):v for p,v in pairs.items()},
            'max_pad_indentation_mm':maxpenetration*1e3,'max_finger_force_N':float(history[:,:2].max()),
            'interpolated_max_joint_speed_rad_s':np.abs(history[:,3:10]).max(0).tolist(),
            'max_board_normal_N':float(history[:,2].max())}
    # Check every substep of loaded legs, including their start and stop.
    for target in (['drawer','cube'] if k==2 else [obj]):
        a,b=[i for i in range(1,n) if (rows[i]['contact_object']==target)!=(rows[i-1]['contact_object']==target)]
        a=next(i for i in range(a,b) if rows[i]['phase']!='grasp')-1
        b=next(i for i in range(a,b) if rows[i]['phase']=='release')-1
        clip=slice(a*SUBSTEPS,b*SUBSTEPS+1)
        report[target+'_loaded']={'frame_span_inclusive':[a,b],'min_opposing_normal_N':history[clip,:2].min(),
            'missing_contact_substeps':sum(x!=target for x in histsides[clip])}
    if k==3:
        active=[i for i,r in enumerate(rows) if r['phase']=='wipe']
        load=history[(active[0]-1)*SUBSTEPS:active[-1]*SUBSTEPS+1,2]
        report['wipe_normal_N']={'min':load.min(),'mean':load.mean(),'max':load.max(),'samples':len(load),'no_contact':sum(load<=.01)}
    return frames,camera,report
if __name__=='__main__':
    import sys
    for k in map(int,sys.argv[1:] or [1,2,3]):
        m=build(k); rows=plan(k); q,_=ik(m,rows)
        f,cam,report=run_physics(k,m,rows,q,True)
        print(report)
