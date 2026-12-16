"""Optional compiled substeps for Exp 5. Gate each episode by a Python parity run.

All robot setpoints, contact metrics and predicates follow sim.physics_verifier.
The reference path remains available for platforms without a compiler, callbacks,
unsupported tasks and scenes that fail parity. E2R_ACCEL=0 forces that path.
"""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import mujoco as mj
import numpy as np
from sim import physics_verifier as ref
from sim.embodiments import BASE,WHEELS,compose_scene
from copy import deepcopy
from sim.kinematics import solve_ik

def supported(scene):
    return (scene.world.get('task_family') not in ('wipe','wiping','collar')
            and not scene.world.get('polish') and scene.model.nflex==0
            and hasattr(scene.model,'_address') and os.getenv('E2R_ACCEL','1')!='0')

@lru_cache(maxsize=1)
def library():
    """Build against headers and library provided by the imported MuJoCo package."""
    compiler=shutil.which('cc')
    path=Path(mj.__file__).resolve().parent
    src=Path(__file__).with_name('contact_step.c')
    if not compiler or not src.is_file() or sys.platform not in ('linux','darwin'):return None
    name='libmujoco.*.dylib' if sys.platform=='darwin' else 'libmujoco.so*'
    libs=sorted(path.glob(name))
    if not libs:return None
    with tempfile.TemporaryDirectory() as dir:
        dest=Path(dir)/'rollouts.so'
        flags=['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC']
        args=[compiler,*flags,'-O3','-ffp-contract=off','-std=c11','-I'+str(path/'include'),
              '-Wl,-rpath,'+str(path),str(src),str(libs[0]),'-o',str(dest),'-lm']
        try:
            subprocess.run(args,check=True,capture_output=True,text=True)
            lib=ct.CDLL(str(dest))
        except (OSError,subprocess.CalledProcessError) as e:
            print('Using Python reference',getattr(e,'stderr',str(e)),flush=True)
            return None
    if lib.abi_version()!=mj.mj_version():return None
    lib.advance.argtypes=[ct.c_void_p]*7+[ct.c_int]+[ct.c_void_p]*3
    lib.advance.restype=ct.c_int
    return lib

def flags_for(scene,ramp):
    m=scene.model
    w=scene.world
    subject=ref._subject(scene)
    body_ids=ref._descendants(m,subject) if subject else set()
    tray=w.get('task_family') in ('tray','mobile_bimanual','tray_transport')
    robot=set()
    by_arm=np.full(m.nbody,-1,dtype=np.int32)
    for j,names in enumerate(scene.arms):
        for b in ref._descendants(m,m.body(m.jnt_bodyid[m.joint(names[0]).id]).name):
            robot.add(b)
            by_arm[b]=j
    base=[0]*8
    wheels=np.zeros((4,3))
    if scene.spec.mobile:
        robot=ref._descendants(m,'chassis')
        base=[m.joint(k).dofadr[0] for k in BASE]+[m.joint('mobile_yaw').qposadr[0]]
        base+=[m.actuator('spin_'+k).id for k in WHEELS]
        wheels=np.stack([ref.wheels(*v) for v in np.eye(3)],axis=1)
    obstacle=set()
    for o in w['obstacles']:obstacle.update(ref._descendants(m,o['name']))
    coll=np.flatnonzero(m.geom_contype|m.geom_conaffinity)
    pairs=[(int(g),int(h)) for h in coll if m.geom_bodyid[h] in obstacle
           for g in coll if m.geom_bodyid[g] in robot or ((tray or scene.spec.mobile) and m.geom_bodyid[g] in body_ids)]
    bounds=w.get('workspace',[[0.,0.,w['table_z']],[0.,0.,0.]])
    box=np.stack([np.broadcast_to(b,(3,)) for b in bounds])
    shape=np.array([ramp,scene.spec.arms,scene.spec.mobile,tray,m.body(subject).id if subject else 0,
                    'workspace' in w,len(pairs)],dtype=np.int32)
    flags=np.concatenate([by_arm,[b in robot for b in range(m.nbody)],[b in body_ids for b in range(m.nbody)],
                          ['_rim' in m.geom(i).name for i in range(m.ngeom)],
                          [m.site(k).id for k in scene.sites],np.array(pairs).ravel(),base]).astype(np.int32)
    params=np.concatenate([box.ravel(),wheels.ravel()]).astype(np.float64)
    assert len(flags)==m.nbody*3+m.ngeom+scene.spec.arms+len(pairs)*2+8 and len(params)==18
    return shape,flags,params

def verify(scene,commands,*,period=.04,settle=.65,initial_q=None,trace=None,calibration=None,
           observe=None,feedback=None,ik_options=None):
    if observe is not None or not supported(scene) or library() is None:
        return ref.verify(scene,commands,period=period,settle=settle,initial_q=initial_q,trace=trace,
                          calibration=calibration,observe=observe,feedback=feedback,ik_options=ik_options)
    m,w=scene.model,scene.world
    dt=m.opt.timestep
    d=scene.data(initial_q)
    previous=d.qpos.copy()
    commands=list(commands)
    if not commands or period<dt or settle<0: raise ValueError('Invalid control horizon')
    ramp=round(period/dt)
    steps=ramp*len(commands)+round(settle/dt)
    shape,flags,params=flags_for(scene,ramp)
    subject=ref._subject(scene)
    initial=d.body(subject).xpos.copy() if subject else None
    positions=np.empty((steps,scene.spec.arms,3),dtype=np.float64)
    zaxis=np.empty(steps,dtype=np.float64)
    summaries=np.empty((len(commands),7),dtype=np.float64)
    advance=library().advance
    prefix=(m._address,d._address,shape.ctypes.data,flags.ctypes.data,params.ctypes.data)
    good=0
    err=[]
    if trace is not None:trace.append((0.,d.qpos.copy()))
    for idx,cmd in enumerate(commands):
        if feedback is not None:
            mj.mj_forward(m,d)
            cmd=feedback(idx,d)
            commands[idx]=cmd
        ik=solve_ik(scene,previous=previous,**(ik_options or {}),**{k:v for k,v in cmd.items() if k!='jaw'})
        previous=ik.qpos
        good+=ik.success
        err.append(ik.err_m)
        start=d.ctrl.copy()
        ref._command(scene,d,previous,cmd)
        change=d.ctrl-start
        offset=idx*ramp
        frames=ramp if idx<len(commands)-1 else steps-offset
        done=0
        while done<frames:
            n=min(frames-done,ramp) if trace is not None else frames
            shape[0]=ramp if done==0 else 0
            # Only trace mode splits the final hold. Aggregate subblocks without extra steps.
            stats=summaries[idx] if not done else np.empty(7)
            ret=advance(*prefix,start.ctypes.data,change.ctypes.data,n,
                        positions[offset+done].ctypes.data,zaxis[offset+done:].ctypes.data,stats.ctypes.data)
            if ret:raise RuntimeError('Unexpected deformable contact in a rigid control')
            if done:
                summaries[idx,:4]+=stats[:4]
                summaries[idx,4]=max(stats[4],summaries[idx,4])
                summaries[idx,5:]=np.minimum(stats[5:],summaries[idx,5:])
            done+=n
            if trace is not None:trace.append((float(d.time),d.qpos.copy()))
    mj.mj_forward(m,d)
    if not np.isfinite(d.qpos).all() or abs(steps*dt-d.time)>dt/2 or any(x.number for x in d.warning):
        raise RuntimeError('Unstable or incomplete MuJoCo rollout')
    contacts,held,violations,self_hits=map(int,summaries[:,:4].sum(0))
    peak_load=float(summaries[:,4].max())
    clearance,min_height=summaries[:,5:].min(0)
    max_tilt=float(np.rad2deg(np.arccos(np.clip(zaxis,-1,1))).max()) if shape[3] else 0.
    jerk=np.diff(positions,n=3,axis=0)/dt**3
    metrics=dict(ik_success_rate=good/len(commands),max_ik_err_m=max(err),
            continuous_contact_rate=contacts/steps,peak_rim_load_N=peak_load,
            peak_jerk_m_s3=float(np.linalg.norm(jerk,axis=-1).max(initial=0)),
            self_collision_count=self_hits,workspace_violation_count=violations,
            obstacle_clearance_m=float(clearance) if shape[6] else None,
            reprojection_err_px=ref.reprojection_error(calibration or w.get('calibration')),steps=steps,hz=1/dt)
    success=ref._predicate(scene,d,metrics,commands[-1],subject,initial,min_height,max_tilt,held/steps)
    if scene.spec.mobile and w.get('check_stop'):
        ids=[m.joint(k).dofadr[0] for k in BASE]
        metrics['base_error']=float(np.linalg.norm(d.qpos[scene.indices(BASE)]-w['base_goal']))
        metrics['base_stop_speed']=float(np.linalg.norm(d.qvel[ids]))
        success=success and metrics['base_error']<=w.get('tolerance',.012) and metrics['base_stop_speed']<=.01
    metrics['task_success']=bool(success and clearance>=0 and not violations)
    return metrics

def same_scores(left,right):
    return bool(set(left)==set(right) and all(v==right[k] if v is None or right[k] is None
        else np.isclose(v,right[k],rtol=1.e-12,atol=1.e-12) for k,v in left.items()))

def parity(scene,cmds,q):
    if not supported(scene) or library() is None:
        return dict(backend='python',reason='unsupported task or local compiler unavailable')
    traces=[[],[]]
    scores=[]
    timings=[]
    for fn,seq in zip([ref.verify,verify],traces):
        start=perf_counter()
        scores.append(fn(scene,cmds,initial_q=q,settle=1.,trace=seq))
        timings.append(perf_counter()-start)
    positions=[np.stack([p[1] for p in seq]) for seq in traces]
    same=np.allclose(positions[0],positions[1],rtol=1e-12,atol=1e-12)
    matched=same_scores(*scores)
    ok=same and matched and np.array_equal(*positions)
    return dict(backend='native' if ok else 'python',reference_s=timings[0],compiled_s=timings[1],
                exact_trace=bool(np.array_equal(*positions)),metric_parity=bool(matched),max_qpos_delta=float(np.max(np.abs(positions[0]-positions[1]))),
                steps=scores[0]['steps'],frames=len(positions[0]))

# Preserve the reference RNG order, body selection, inertias and reset, with an explicit runner.
def evaluate_perturbed(runner,scene,commands,n_draws=30,seed=None,**kwargs):
    rng = np.random.default_rng(scene.seed if seed is None else seed)
    runs = []
    commands = list(commands)
    for _ in range(n_draws):
        world = deepcopy(scene.world)
        offsets = {}
        # Some tasks have only a fixed workpiece (e.g. a socket).
        subjects = world['objects'] or [o for o in world['fixtures'] if o['name']==ref._subject(scene)]
        for o in subjects:
            delta = rng.uniform(-.01,.01,2)
            o['pos'] = np.asarray(o['pos'])+np.r_[delta,0]
            offsets[o['name']] = delta.tolist()
        scale = rng.uniform(.8,1.2)
        friction = rng.uniform(.65,1.4)
        perturbed = compose_scene(scene.embodiment_id,world)
        m = perturbed.model
        for o in subjects:
            b = list(ref._descendants(m,o['name']))
            m.body_mass[b] *= scale
            m.body_inertia[b] *= scale
        for i,b in enumerate(m.geom_bodyid):
            if any(k in m.body(b).name for k in ('finger','_pad','_tip','_distal','_proximal','_medial')):
                m.geom_friction[i,0] *= friction
        mj.mj_setConst(m,mj.MjData(m))
        options = dict(kwargs)
        if options.get('initial_q') is not None:
            q = perturbed.home.copy()
            names = sum(scene.arms+scene.fingers,[]) + (list(BASE) if scene.spec.mobile else [])
            ids = scene.indices(names)
            q[ids] = np.asarray(options['initial_q'])[ids]
            options['initial_q'] = q
        runs.append(dict(offsets_m=offsets,mass_scale=scale,friction_scale=friction,
                         **runner(perturbed,commands,**options)))
    return runs
