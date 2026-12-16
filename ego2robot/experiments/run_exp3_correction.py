"""Native-rate contact measurements, paired resets and a fixed task per comparison."""
import hashlib
import os
from datetime import datetime,timezone
from time import perf_counter
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from bench import *
from trial_io import digest,motion_valid
import mujoco as mj
from concurrent.futures import ProcessPoolExecutor

CASES={
 'insertion':('humyn_terminal-00150','precision_panda','Dual pins, 1 mm lateral clearance'),
 'cap':('smartdeer_01-00000','dual_panda','Driver reset ablation and continuous tripod gait'),
 'drawer':('v6_open_drawer','iiwa','Source drawer'),
 'oven_door':('humyn_36258d50-01080','iiwa','Cabinet closing clip transferred to bottom hinge opening proxy; no oven clip in corpus'),
 'board_wipe':('v6_erase_board','panda','Board selected as contact surface; jaw contact footprint'),
 'bore_polish':('galafinger_00-00630','precision_panda','Coverage is the fraction of bore facets contacted'),
 'mobile_tray':('humyn_36258d50-01260','mobile_bimanual','Serving tray with only the explicitly registered obstacles.')}
MODES=['direct_1to1','gaussian_smooth','astra_corrected']
CAP=['closed_reset','open_reset','tripod_twist']

def setup(case,variant):
    eid,robot,note=CASES[case]
    spec=source(eid)
    if case=='oven_door':
        obj=next(o for o in spec['selective_partition']['active_3d_objects'] if o['name']==spec['plan']['subject'])
        obj.update(shape_primitive='oven_door',joint_axis=[0,-1,0],
                   joint_travel_m_or_deg=abs(obj['joint_travel_m_or_deg']))
    if case=='board_wipe':
        surface=next(o for o in spec['selective_partition']['active_3d_objects']
                     if o['shape_primitive']=='wiping_board')
        spec['plan']['subject']=surface['name']
    if variant=='tripod_twist':
        robot='dexterous_allegro'
    w=sc.make_world(spec,robot)
    s=compose_scene(robot,w)
    cmds=sc.motion_plan(s,spec['plan'])
    q=sc.initial(s,cmds[0])
    sc.check_spawn(s,q)
    if variant in MODES[:2]:
        cmds=sc.baseline(s,spec,len(cmds),variant==MODES[1])
    if variant=='closed_reset':
        for c in cmds:
            c['jaw'][1]=.035
    return s,cmds,q

def run(job):
    t0=perf_counter()
    case,variant=job
    eid,_,note=CASES[case]
    s,commands,q=setup(case,variant)
    m=s.model
    dt=m.opt.timestep
    common=dict(mechanism=case,variant=variant,episode_id=eid,embodiment=s.embodiment_id)
    trace=[]
    off_axis=tilt=contacts=0
    cap=m.body('payload_cap').id if case=='cap' else None
    ids=s.indices(BASE) if s.spec.mobile else []
    force=np.zeros(6)
    def observe(d,load,clearance,touching):
        nonlocal off_axis,tilt,contacts
        b=d.body('payload')
        sample={}
        contact=bool(touching)
        if case=='insertion':
            tips=np.array([d.site(f'tip{i}').xpos for i in (0,1)])
            sample=dict(insertion_depth_mm=1000*(.03-(tips[:,2]-b.xpos[2]).max()),rim_load_N=load)
        elif case=='cap':
            # Exclude the stationary bottle brace from driver contact.
            contact=False
            for j,c in enumerate(d.contact):
                bodies=m.geom_bodyid[c.geom]
                if cap in bodies and any(m.body(i).name.startswith('arm') for i in bodies):
                    mj.mj_contactForce(m,d,j,force)
                    if force[0]>.001:
                        contacts+=1
                        contact=True
                        break
            sample=dict(rotation_deg=np.degrees(np.arctan2(d.body('payload_cap').xmat[3],d.body('payload_cap').xmat[0])))
        elif case=='mobile_tray':
            sample=dict(base_speed_m_s=np.linalg.norm(d.qvel[ids[:2]]),
                tray_tilt_deg=np.degrees(np.arccos(np.clip(b.xmat[8],-1,1))),
                obstacle_clearance_m=clearance if np.isfinite(clearance) else None)
        elif case in ('board_wipe','bore_polish'):
            angle=np.degrees(np.arccos(np.clip(-d.site(s.sites[0]).xmat[8],-1,1)))
            sample=dict(normal_tilt_error_deg=angle,rim_load_N=load)
            tilt=max(tilt,angle)
        elif case in ('drawer','oven_door'):
            # Net robot load orthogonal to instantaneous handle motion.
            tangent=np.array([-1.,0,0])
            if case=='oven_door':
                tangent=np.cross([0,-1,0],d.geom('payload_handle').xpos-b.xpos)
                tangent/=np.linalg.norm(tangent)
            net=np.zeros(3)
            for j,c in enumerate(d.contact):
                a,h=m.geom_bodyid[c.geom]
                if b.id in (a,h) and any(m.body(k).name.startswith('arm') for k in (a,h)):
                    mj.mj_contactForce(m,d,j,force)
                    net+=(1 if h==b.id else -1)*(c.frame.reshape(3,3).T@force[:3])
            value=np.linalg.norm(net-tangent*(net@tangent))
            sample=dict(off_axis_load_N=value,payload_joint=float(d.joint('payload_joint').qpos[0]))
            off_axis=max(off_axis,value)
        if sample:
            # mj_step contact and Cartesian state correspond to the pre-integration time.
            trace.append(dict(**common,time_s=len(trace)*dt,contact=contact,arms_in_contact=len(touching),**sample))
    t=[]
    r=pv.verify(s,commands,initial_q=q,settle=1.,observe=observe,trace=t)
    if case=='cap':
        angles=np.unwrap([t['rotation_deg'] for t in trace],period=360)
        for sample,angle in zip(trace,angles):
            sample['rotation_deg']=angle
    row=dict(**common,hz=r['hz'],steps=r['steps'],task_success=r['task_success'],
        ik_success_rate=r['ik_success_rate'],continuous_contact_rate=r['continuous_contact_rate'],
        peak_jerk_m_s3=r['peak_jerk_m_s3'],note=note)
    if case=='insertion':
        # Signed height relative to rim is not evidence of engagement outside the aperture.
        row.update(engaged_depth_mm=max(0,r['insertion_depth_m']*1000) if r['pin_offset_m']<=.001 else 0,
                   insertion_depth_mm=r['insertion_depth_m']*1000,final_pin_offset_mm=r['pin_offset_m']*1000,
                   peak_rim_load_N=r['peak_rim_load_N'])
    elif case=='cap':
        resets=0
        if s.spec.arms==2:
            yaw=np.unwrap([np.arctan2(c['rotations'][1][1,0],c['rotations'][1][0,0]) for c in commands])
            backwards=np.diff(yaw)<-1e-7
            resets=int(np.sum(backwards & ~np.r_[False,backwards[:-1]]))
        row.update(rotation_deg=r['rotation_deg'],wrist_reset_count=resets,
                   continuous_contact_rate=contacts/r['steps'],continuous_contact_pct=100*contacts/r['steps'])
    elif case in ('drawer','oven_door'):
        row['opening_m' if case=='drawer' else 'opening_deg']=r['opening'] if case=='drawer' else np.degrees(r['opening'])
        row.update(peak_off_axis_load_N=off_axis)
    elif case in ('board_wipe','bore_polish'):
        row.update(surface_coverage_fraction=r.get('coverage',r.get('bore_contact_fraction')),
                   max_normal_tilt_error_deg=tilt)
    elif case=='mobile_tray':
        err=t[-1][1][ids[:2]]-s.world['base_goal'][:2]
        row.update(registered_obstacles=len(s.world['obstacles']),
                   max_tray_tilt_deg=r['max_tilt_deg'],min_obstacle_clearance_m=r['obstacle_clearance_m'],
                   bilateral_support_fraction=r['supported_fraction'],base_stop_error_m=np.linalg.norm(err))
    row['motion_valid_success']=motion_valid(r)
    print(case,variant,r['task_success'],flush=True)
    metadata=dict(**common,wall_s=perf_counter()-t0,steps=r['steps'],commands=len(commands),
        initial_q_sha256=hashlib.sha256(np.asarray(q,dtype='<f8').tobytes()).hexdigest(),
        pin_fixture=bool(s.spec.precision),input_sha256=digest(eid),metrics=r)
    return row,trace,metadata

def jobs():
    return [(c,v) for c in CASES for v in (CAP if c=='cap' else MODES)]

if __name__=='__main__':
    start=perf_counter()
    timings=dict(start_utc=datetime.now(timezone.utc).isoformat(),workers=int(os.environ.get('EXP3_WORKERS',2)),tokens=0,api_usd=0)
    with ProcessPoolExecutor(timings['workers']) as pool:
        pairs=list(pool.map(run,jobs()))
    dense={'insertion','cap','mobile_tray'}
    rows=[r for r,_,_ in pairs]
    primary=[t for r,seq,_ in pairs if r['mechanism'] in dense for t in seq]
    aux=[t for r,seq,_ in pairs if r['mechanism'] not in dense for t in seq]
    assert len(primary)+len(aux)==sum(r['steps'] for r in rows)
    write('exp3_correction',rows)
    write('exp3_traces',primary)
    write('exp3_aux_traces',aux)
    timings.update(end_utc=datetime.now(timezone.utc).isoformat(),wall_s=perf_counter()-start)
    dump(RESULTS/'exp3_runtime.json',timings)
    dump(RESULTS/'exp3_summary.json',dict(timings=timings,trials=[m for _,_,m in pairs],
        rows=rows,trace_samples=len(primary),aux_samples=len(aux),
        measurement='MuJoCo physics steps before integration. Contact threshold 1 mN. Cap contact is driver-only.',
        protocols='Matched initial state and command horizon within each mechanism and embodiment. '
        'Tripod cap switches to Allegro. Insertion and bore use a controlled dual-pin fixture. '
        'The bottom hinge is a transfer from the cabinet clip.'))
    print(timings,flush=True)
