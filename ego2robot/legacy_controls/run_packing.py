"""Fixed open-loop Panda commands, one nominal replay and 30 independent perturbations."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,csv,hashlib,json,math,sys,time,datetime,platform
import numpy as np
import scipy,mujoco as mj
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT.parent/"results"
SEEDS=range(30)
SUB=64
FPS=15
DT=1/(FPS*SUB)
NAMES=['tube','sponge']
def trial(seed):
    # Input perturbations are drawn in this order once per complete episode.
    if seed==-1:var=[0.,0.,0.,0.,1.,1.,1.25]
    else:
        rng=np.random.Generator(np.random.PCG64(seed))
        var=[*rng.uniform(-6,6,4),*rng.uniform(.80,1.20,2),float(rng.uniform(.65,1.40))]
    return dict(seed=seed,**dict(zip(('tube_dx_mm','tube_dy_mm','sponge_dx_mm','sponge_dy_mm','tube_mass_ratio','sponge_mass_ratio','pad_friction'),map(float,var))))
def load(p):return json.loads(p.read_text())
def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def to_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def initialize():
    global src,rows,ops,command,velocity,check_grasp
    src=ROOT/"packing"
    rows=load(src/'motion.json');ops=load(src/'operations.json')
    assert len(rows)==2782 and len(ops)==40 and [o['direction'] for o in ops]==['in','in','out','out']*10
    ts=np.arange(len(rows))/FPS
    dense=np.arange((len(rows)-1)*SUB+1)*DT
    spline=CubicSpline(ts,np.array([r['joint_positions_rad']+[r['gripper_setpoint_m']] for r in rows]),bc_type='clamped')
    command=spline(dense);velocity=spline(dense,1)
def simulate(params):
    start=time.perf_counter()
    m=mj.MjModel.from_xml_path(str(src/'scene.xml'))
    assert abs(m.opt.timestep-DT)<1.e-10
    pads=['left_pad','right_pad']
    for item in NAMES:
        bid=m.body(item).id;scale=params[item+'_mass_ratio']
        m.body_mass[bid]*=scale;m.body_inertia[bid]*=scale
    for pad in pads:
        assert m.geom(pad).priority[0]>m.geom('sponge').priority[0]
        m.geom(pad).friction[0]=params['pad_friction']
    d=mj.MjData(m)
    mj.mj_setConst(m,d)
    d.qpos[:7]=command[0,:7];d.qpos[7:9]=command[0,7]/2
    for item in NAMES:
        offset=m.joint(item+'_free').qposadr[0]
        d.qpos[offset:offset+2]+=np.array([params[item+'_dx_mm'],params[item+'_dy_mm']])*.001
    mj.mj_forward(m,d)
    names=[m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    bodies=[m.body(i).name for i in m.geom_bodyid]
    links=set(['link%d'%i for i in range(8)]+['hand','left_finger','right_finger'])
    wrench=np.empty(6)
    metrics=[];previous=-1
    for j,(u,du) in enumerate(zip(command,velocity)):
        i=j//SUB;r=rows[i];k=r['operation']-1;op=ops[k];item=r['item']
        if k!=previous:
            peak=0.;pad_min=math.inf;closure=math.inf;missing=0
            collisions=set();objects_hit=False;closed=[];positions=[];jaw_ok=True
            previous=k
        # Same tracking and force-limited independent finger servo as 04_long/build.py.
        d.qpos[:7]=u[:7];d.qvel[:7]=du[:7]
        d.qfrc_applied[:7]=d.qfrc_bias[:7]
        d.qfrc_applied[7:9]=np.clip(8500*(u[7]/2-d.qpos[7:9])+34*(du[7]/2-d.qvel[7:9]),-14,14)
        mj.mj_step(m,d)
        normal=[0.,0.]
        for ci,c in enumerate(d.contact):
            a,b=c.geom
            if bodies[b] in links:a,b=b,a
            A,B=bodies[a],bodies[b]
            if A in links:
                if names[a] in pads and B==item:
                    mj.mj_contactForce(m,d,ci,wrench)
                    normal[pads.index(names[a])]+=max(0.,wrench[0])
                else:collisions.add(names[a]+'/'+names[b])
            elif A in NAMES and B in NAMES and A!=B:objects_hit=True
        loaded=r['phase'] in ('lift','transfer','place')
        if loaded:
            pad_min=min(pad_min,min(normal))
            missing+=int(min(normal)<.05)
            peak=max(peak,float(d.body(item).xpos[2]))
        if j%SUB:continue
        positions.append(d.body(item).xpos.copy())
        if max(normal)>.01:closed.append(i)
        if loaded and min(normal)>.05:closure=min(closure,check_grasp(m,d,item))
        jaw_ok&=0<=sum(d.qpos[7:9])<=.08
        if i!=op['robot_frames'][1]:continue
        pos=positions[-1]
        error=np.linalg.norm(pos-op['goal'][:3])
        drift=np.linalg.norm(pos-positions[-3])
        if op['direction']=='in':
            corners=Rot.from_quat(np.roll(d.body(item).xquat,-1)).apply(
              np.array([[s,t,0] for s in [-1,1] for t in [-1,1]])*m.geom(item).size)+pos
            destination=np.max(abs(corners[:,0]-.466))<.094 and np.max(abs(corners[:,1]-.05))<.0645
        else:destination=pos[2]<.018 and pos[1]<0
        failures=[]
        if collisions:failures.append('unexpected_arm_contact')
        if objects_hit:failures.append('object_collision')
        if not jaw_ok:failures.append('jaw_out_of_range')
        if missing or pad_min<=.1:failures.append('insufficient_pad_load')
        if peak<=.090:failures.append('insufficient_lift')
        if math.isfinite(closure) and closure<=0:failures.append('force_closure_proxy')
        if not closed or len(closed)!=closed[-1]+1-closed[0]:failures.append('contact_window')
        if max(normal)>.01:failures.append('no_release')
        if drift>=.002:failures.append('unstable_after_release')
        if not destination:failures.append('outside_destination')
        if error>=.009:failures.append('target_error')
        if k==39 and d.body('tube').xpos[0]<=d.body('sponge').xpos[0]:failures.append('final_swap')
        metrics.append(dict(seed=params['seed'],operation=k+1,cycle=op['cycle'],item=item,direction=op['direction'],
            end_frame=i,passed=not failures,failure_tags='|'.join(failures),error_mm=error*1000,drift_mm=drift*1000,
            peak_z_mm=peak*1000,min_pad_N=pad_min,low_force_substeps=missing,contact_frames=len(closed),
            min_closure_margin=closure if math.isfinite(closure) else '',unexpected_pairs='|'.join(sorted(collisions))))
    assert len(metrics)==40 and np.all(np.isfinite(d.qpos)) and not np.any(d.warning.number)
    first=next((x for x in metrics if not x['passed']),None)
    summary=dict(**params,all_40_passed=first is None,first_failed_transfer=first['operation'] if first else '',
                 first_failed_cycle=first['cycle'] if first else '',first_failed_item=first['item'] if first else '',
                 first_failed_direction=first['direction'] if first else '',first_failure_tags=first['failure_tags'] if first else '',
                 first_failure_error_mm=first['error_mm'] if first else '',passed_prefix=first['operation']-1 if first else 40,
                 max_error_mm=max(x['error_mm'] for x in metrics),time_s=time.perf_counter()-start)
    return summary,metrics

from scipy.spatial import ConvexHull
def unit(v): return v/np.linalg.norm(v)
def check_grasp(m,d,body):
    """Conservative 6-ray inner approximation to each simulated soft finger friction ellipsoid.
    Use a resultant point at each simulated contact centroid. Unit normal force, torque / 50 mm.
    Return the smallest signed distance from zero to a face of the normalized wrench hull.
    """
    center=d.body(body).xpos
    rays=[]
    for side in ['left_pad','right_pad']:
        pad=m.geom(side).id
        patches=[]
        for c in d.contact:
            a,b=c.geom
            if pad not in (a,b): continue
            other=a if b==pad else b
            if m.geom_bodyid[other]!=m.body(body).id:continue
            normal=c.frame[:3].copy()*(1 if a==pad else -1)
            patches.append((c.pos.copy(),normal))
        if not patches:return -1.
        pt,n=np.mean(patches,axis=0)
        n=unit(n)
        t1=unit(np.cross(n,[0,0,1])); t2=np.cross(n,t1)
        mu,spin=m.geom_friction[pad,:2]
        for sign in [-1.,1.]:
            for tangential,torsion in [(t1,0),(t2,0),(np.zeros(3),sign*spin)]:
                f=n+sign*mu*tangential
                rays.append(np.r_[f,(np.cross(pt-center,f)+n*torsion)/.05])
    if np.linalg.matrix_rank(np.array(rays)-rays[0])!=6:return -1.
    return float(-np.max(ConvexHull(rays).equations[:,-1]))


def execute():
    workers=int(os.environ.get('PACKING_WORKERS',1))
    start=time.perf_counter()
    t0=datetime.datetime.now(datetime.timezone.utc).isoformat()
    draws=[trial(i) for i in [-1,*SEEDS]]
    summaries=[]
    transfers=[]
    with ProcessPoolExecutor(workers,initializer=initialize) as pool:
        for x,y in pool.map(simulate,draws):
            summaries.append(x)
            transfers+=y
            print(x['seed'],x['passed_prefix'],x['first_failure_tags'],round(time.perf_counter()-start,2),flush=True)
    assert len(summaries)==31 and len(transfers)==1240
    OUTPUT.mkdir(parents=True,exist_ok=True)
    to_csv(OUTPUT/'legacy_controls_packing.csv',summaries)
    to_csv(OUTPUT/'legacy_controls_transfers.csv',transfers)
    result=dict(workers=workers,start_utc=t0,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                wall_s=time.perf_counter()-start,api_usd=0,tokens=0,physics_hz=960,source_fps=FPS,frames=2782,
                nominal_pass=summaries[0]['all_40_passed'],perturbations=30,
                all_steps_pass=sum(r['all_40_passed'] for r in summaries[1:]),
                all_transfers=1200,transfers_pass=sum(r['passed'] for r in transfers if r['seed']>=0),
                python=platform.python_version(),mujoco=mj.__version__,numpy=np.__version__,scipy=scipy.__version__)
    write(OUTPUT/'legacy_controls_packing.json',result)
    print(result)
if __name__=='__main__':
    execute()
