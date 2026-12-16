"""Rebuild both motion episodes. Re-run companion renderer afterward to refresh camera annotations."""
from tasks import *
from scipy.spatial import ConvexHull

def contact_hulls(m,frames,target,lo,hi):
    """Soft-finger grasp feasibility using the four simulated pad contact patches."""
    d=mj.MjData(m);ids={m.geom(s+'_'+f+'_pad').id for s in SIDES for f in SIDES}
    body=m.body(target).id
    values=[]
    for f in frames[lo:hi+1]:
        d.qpos[:]=f['qpos'];d.qvel[:]=f['qvel'];mj.mj_forward(m,d)
        center=d.body(body).xpos
        patches={g:[] for g in ids}
        for c in d.contact:
            a,b=c.geom
            if a in ids and m.geom_bodyid[b]==body:g=a;sign=1
            elif b in ids and m.geom_bodyid[a]==body:g=b;sign=-1
            else:continue
            patches[g].append((c.pos.copy(),sign*c.frame[:3].copy()))
        if any(not x for x in patches.values()):values.append(-1.0);continue
        rays=[]
        for g in sorted(patches):
            p,n=np.mean(patches[g],axis=0)
            n/=np.linalg.norm(n)
            v=np.cross(n,[0,0,1]);v/=np.linalg.norm(v)
            u=np.cross(n,v)
            mu,spin=m.geom_friction[g,:2]
            for s in [-1.,1.]:
                for fric,torsion in [(mu*v,0),(mu*u,0),(np.zeros(3),spin)]:
                    force=n+s*fric
                    torque=np.cross(p-center,force)+s*torsion*n
                    rays.append(np.r_[force,torque/.05])
        values.append(-ConvexHull(rays).equations[:,-1].max())
    return float(min(values))

def evaluate(k,target,rows,frames,phys):
    obs=lambda name:np.array([f['objects'][name]['pos_xyz_world'] for f in frames])
    traj=obs(target)
    goal=np.array([[.57,0,.006],[.485,.105,.0275]][k-1])
    final=np.linalg.norm(traj[-10:]-goal,axis=1)
    speed=max(np.linalg.norm(f['objects'][target]['linear_velocity_world_m_s']) for f in frames[-10:])
    released=all(not r[s]['contact_flag'] for r in rows[-10:] for s in SIDES)
    check=dict(both_grip=phys['both_arms_simultaneously_gripping_s']>1.,lifted=traj[:,2].max()-traj[0,2]>.09,
          released=released,at_goal=final.max()<.006,at_rest=speed<.010,
          retreat=all(rows[-1][s]['pos_xyz_world'][2]>.14 for s in SIDES))
    facts=dict(goal_xyz_world=goal,final_xyz_world=traj[-1],max_goal_error_last_10_m=final.max(),max_speed_last_10_m_s=speed,
        lift_m=traj[:,2].max()-traj[0,2])
    if k==1:
        check['supported_in_basket']=all(['obj_basket','obj_tray'] in [list(q) for q in f['object_contacts']] for f in frames[-10:])
        for part in ['obj_tube','obj_sponge']:
            rel=obs(part)-traj
            drift=np.max(np.linalg.norm(rel-rel[0],axis=1))
            facts[part+'_max_relative_drift_m']=drift
            check[part+'_retained']=drift<.012 and np.all(rel[:,2]>.008)
    else:
        quat=np.array([f['objects'][target]['quat_xyzw_world'] for f in frames[-10:]])
        lateral=Rot.from_quat(quat).apply([0,1,0])
        dev=np.degrees(np.arccos(np.clip(abs(lateral[:,1]),0,1))).max()
        gap=traj[-1,0]-.405-.055
        check['parallel']=dev<3 and abs(traj[-1,1]-.105)<.004
        check['rows_clear']=.015<gap<.035
        check['table_support']=all(['obj_cups','table'] in [list(q) for q in f['object_contacts']] for f in frames[-10:])
        facts.update(gap_m=gap,max_axis_error_deg=dev)
    return check,facts

def check_success(state):
    return all(evaluate(**state)[0].values())

def align(k,rows):
    both=np.array([all(r[s]['opposing_contact'] for s in SIDES) for r in rows])
    start,end=np.flatnonzero(both)[[0,-1]];end+=1
    pairs={0:[3200,2456][k-1],start:[3223,2471][k-1],end:[3255,2527][k-1],len(rows)-1:[3272,2540][k-1]}
    for phase,source in [[('lift',3232),('transfer',3243),('lower',3251)],[('lift',2485),('transfer',2505),('align',2515)]][k-1]:
        pairs[max(i for i,r in enumerate(rows) if r['phase']==phase)]=source
    times=np.interp(np.arange(len(rows)),sorted(pairs),[pairs[i] for i in sorted(pairs)])
    for r,t in zip(rows,times):r.update(source_frame_idx=int(round(t)),source_time_s=t/30)
    return [dict(robot_frame=int(i),source_frame=int(pairs[i])) for i in sorted(pairs)]
def produce(k):
    tick=time.perf_counter()
    timeline,mounts,objects,target=task(k)
    folder=HERE/f'{k:02}'
    folder.mkdir(exist_ok=True)
    m=build(folder,mounts,objects)
    phase,seconds,poses=timeline.samples()
    q=[];meta={}
    for i,side in enumerate(SIDES):
        qi,stats=solve(m,side,poses[:,i])
        meta[side]=kinematics(m,side,poses[:,i],qi,stats,mounts[side])
        q.append(qi)
    ready=time.perf_counter()
    targets={s:[target] for s in SIDES}
    rows,frames,phys,hist=simulate(m,phase,seconds,poses,q,mounts,targets,30)
    pairs=align(k,rows)
    replayed=time.perf_counter()
    lo=phase.index('lift')-1
    hi=phase.index('release')-1
    minimum_force=hist[lo*SS:hi*SS+1].min()
    margin=contact_hulls(m,frames,target,lo,hi)
    phys.update(load_frames_inclusive=[lo,hi],min_each_pad_force_loaded_N=minimum_force,grasp_min_hull_margin=margin,
       grasp_test='Four pad resultants, six sampled soft-finger friction wrench rays each, moments scaled by 0.05 m. Geometric check under assumed friction.')
    predicates,result=evaluate(k,target,rows,frames,phys)
    checks=dict(arms=all(v['passed'] for v in meta.values()),joint_and_finger_order=all(
        np.allclose(f['qpos'][i*9:i*9+7],r[s]['joint_positions_rad']) and np.allclose(f['qpos'][i*9+7:i*9+9],r[s]['finger_qpos_m'])
        for i,s in enumerate(SIDES) for f,r in zip(frames,rows)),
        gripper_limits=all(0<=r[s]['gripper_width_m']<=.08 for r in rows for s in SIDES),
        opposing_contacts=minimum_force>1,force_closure=margin>0,
        no_collision=phys['unexpected_robot_contact_count']==0,table_clearance=phys['minimum_sampled_pad_clearance_m']>0,
        source_monotone=all(a['source_time_s']<=b['source_time_s'] for a,b in zip(rows,rows[1:])),task_success=all(predicates.values()))
    report=dict(task=k,frames=len(rows),hz=HZ,valid_transitions=len(rows)-1,
       ik_solved=sum(v['ik_solved'] for v in meta.values()),ik_success_rate=min(v['ik_success_rate'] for v in meta.values()),
       passed=all(checks.values()),checks=checks,arms=meta,physics=phys,predicates=predicates,result=result,
       **{key:max(v[key] for v in meta.values()) for key in ['max_linear_m_s','max_angular_rad_s','max_joint_rad_s']})
    print(k,len(rows),checks,predicates,minimum_force,margin,result,flush=True)
    write(folder/'validation_report.json',report)
    assert report['passed']
    for key,data in [('eef_trajectory',rows),('object_states',frames),('alignment',pairs),('physics',phys)]:
        write(folder/(key+'.json'),data)
    to_csv(folder,rows)
    np.save(folder/'qpos.npy',np.asarray([f['qpos'] for f in frames]))
    done=time.perf_counter()
    return dict(task=k,frames=len(rows),model_ik_checks_s=ready-tick,contact_dynamics_s=replayed-ready,
                validation_and_export_s=done-replayed,total_s=done-tick)
if __name__=='__main__':
    tic=time.perf_counter()
    times=[produce(k) for k in [1,2]]
    write(HERE/'physics_timing.json',dict(elapsed_s=time.perf_counter()-tic,tasks=times,
         scope='Build two MJCFs, solve, simulate, validate and export. No video extraction, model dependencies or rendering.'))
