"""Paired rigid-registration perturbations of the primary and extended native V8 replays.

The independent unit is a source episode. A draw offsets the entire recorded
object path and its TCP targets in world XY. Both methods keep the original
base and finger states, clock and tool orientations. The outcome is feasibility
of all frames, with no simulator feedback or object dynamics.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter,sleep,time

for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sim.embodiments import BASE, REGISTRY, compose_scene
from sim.kinematics import solve_ik

DRAWS=30
SEED=62000
FIELDS=('time_s','qpos','tcp_target','tcp_rotation','object_xyz','base')
LIMITS=dict(position_mm=1.,orientation_rad=.01,linear_m_s=.6,angular_rad_s=1.5,
            arm_joint_rad_s=2.175,radius_min_m=.25,radius_max_m=.8,z_min_m=.01,
            overlap_mm=1.)

def dump_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def load(path):
    meta=json.loads((path/'task_analysis.json').read_text())
    with np.load(path/'replay.npz') as replay:
        arrays={k:replay[k] for k in FIELDS}
    info=dict(robot=meta['robot'],mounts=meta['mounts'])
    digest=hashlib.sha256(json.dumps(info,sort_keys=True).encode())
    for name,a in arrays.items():
        assert np.isfinite(a).all(),(path,name)
        digest.update(a.astype('<f8').tobytes())
    return info,arrays,digest.hexdigest()

def angle(m):
    return Rotation.from_matrix(m.reshape(-1,3,3)).magnitude().reshape(m.shape[:-2])

def speed(p,r):
    linear=np.linalg.norm(np.diff(p,axis=0),axis=-1).max()*20.
    angular=angle(r[1:].swapaxes(-1,-2)@r[:-1]).max()*20.
    return linear,angular

def fk(s,q):
    p=np.empty((len(q),len(s.sites),3))
    r=np.empty(p.shape+(3,))
    min_distance=0.
    count=0
    body=[s.model.body(b).name for b in s.model.geom_bodyid]
    for i,v in enumerate(q):
        d=s.data(v)
        for j,site in enumerate(s.sites):
            p[i,j]=d.site(site).xpos
            r[i,j]=d.site(site).xmat.reshape(3,3)
        hit=False
        for c in d.contact:
            x,y=(body[k] for k in c.geom)
            if ((x.startswith('arm') and (y.startswith('arm') or y=='world')) or
                    (y.startswith('arm') and x=='world')):
                min_distance=min(min_distance,c.dist)
                hit |= c.dist<-.001
        count+=int(hit)
    return p,r,-1000*min_distance,count

def metrics(s,q,nominal,goal,rotation,mounts,origin,heading,object_anchor):
    p,r,depth,hit=nominal
    dx=1000*np.linalg.norm(p-goal,axis=-1)
    dr=angle(r.swapaxes(-1,-2)@rotation)
    # The source object anchor can be displaced from the actual grasp site.
    # Compare TCP-to-object vectors, preserving that task-specific offset.
    relative_delta=(p-object_anchor[:,None])-(goal-object_anchor[:,None])
    assert np.allclose(dx,1000*np.linalg.norm(relative_delta,axis=-1))
    ok=((dx<=1)&(dr<=.01)).all(1)
    base_p=(p-origin[:,None])@heading
    base_r=heading[:,None].swapaxes(-1,-2)@r
    vel,omega=np.maximum(speed(p,r),speed(base_p,base_r))
    joint=q[:,s.indices(sum(s.arms,[]))]
    vmax=abs(np.diff(joint,axis=0)).max()*20.
    rad=np.linalg.norm(base_p-mounts[None],axis=-1)
    z=(base_p[:,:,2]-mounts[:,2]).min()
    mask=s.model.jnt_limited.astype(bool)
    limits=s.model.jnt_range[mask]
    bounded=q[:,s.model.jnt_qposadr[mask]]
    out=int(((bounded<limits[:,0]-1.e-8)|(bounded>limits[:,1]+1.e-8)).sum())
    flags=dict(tracking=ok.all(),workspace=rad.min()>=.25 and rad.max()<=.80 and z>=.01,
               speed=vel<=.6 and omega<=1.5 and vmax<=2.175,limits=out==0,geometry=hit==0)
    return dict(motion_pass=bool(all(flags.values())),failures='|'.join(k for k,v in flags.items() if not v),
                frame_count=len(q),tracked_frames=int(ok.sum()),max_error_mm=dx.max(),rms_error_mm=np.sqrt((dx**2).mean()),
                max_orientation_rad=dr.max(),max_linear_m_s=vel,max_angular_rad_s=omega,
                max_joint_rad_s=vmax,min_radius_m=rad.min(),max_radius_m=rad.max(),min_z_m=z,
                limit_violations=out,overlap_frames=hit,max_overlap_mm=depth)

def run(job):
    path,index=job
    begin=time()
    t0=perf_counter()
    meta,a,digest=load(path)
    robot=meta['robot']
    cfg=dict(base_mounts=meta['mounts'],precision_tool='jaw',table=not REGISTRY[robot].mobile,
             table_pos=(.47,0,-.036),table_size=(.76,.82,.036))
    s=compose_scene(robot,cfg)
    assert all('adapter' not in s.model.body(i).name for i in range(s.model.nbody))
    q=a['qpos']
    assert q.shape[1]==s.model.nq and np.allclose(np.diff(a['time_s']),.05)
    mounts=np.array(meta['mounts'])
    base=a['base']
    origin=np.pad(base[:,:2],((0,0),(0,1)))
    heading=Rotation.from_euler('z',base[:,2]).as_matrix()
    if s.spec.mobile:
        assert np.allclose(q[:,s.indices(BASE)],base)
    original=fk(s,q)
    targets=(a['tcp_target']@heading.transpose(0,2,1))+origin[:,None]
    rot=heading[:,None]@a['tcp_rotation']
    anchor=(heading@a['object_xyz'][:,:,None]).squeeze(-1)+origin
    # Reapply each original object-relative approach offset after translation.
    offset=targets-anchor[:,None]
    nominal=metrics(s,q,original,targets,rot,mounts,origin,heading,anchor)
    rng=np.random.default_rng(SEED+index)
    rows=[]
    nonarm=np.setdiff1d(np.arange(s.model.nq),s.indices(sum(s.arms,[])))
    for draw in range(DRAWS):
        delta=np.r_[rng.uniform(-.01,.01,2),0.]
        shifted=anchor+delta
        goals=shifted[:,None]+offset
        base_row=dict(episode_id=path.name,robot=robot,arms=len(s.sites),seed=SEED+index,draw=draw,
                      dx_m=delta[0],dy_m=delta[1])
        frozen=metrics(s,q,original,goals,rot,mounts,origin,heading,shifted)
        rows.append(dict(**base_row,method='fixed_q',**frozen))
        out=np.empty_like(q)
        for i,q0 in enumerate(q):
            out[i]=solve_ik(s,goals[i],rot[i],previous=q0,base=base[i],
                tol=.0001,angle_tol=.001,max_iter=20).qpos
        assert np.array_equal(out[:,nonarm],q[:,nonarm])
        revised=metrics(s,out,fk(s,out),goals,rot,mounts,origin,heading,shifted)
        rows.append(dict(**base_row,method='retarget_ik',**revised))
    ep=dict(episode_id=path.name,robot=robot,frames=len(q),draws=DRAWS,
            input_sha256=digest,wall_s=perf_counter()-t0,start_unix_s=begin,end_unix_s=time(),
            nominal_motion_pass=nominal['motion_pass'],nominal_failures=nominal['failures'],
            nominal_max_mm=nominal['max_error_mm'])
    for method in ('fixed_q','retarget_ik'):
        subset=[r for r in rows if r['method']==method]
        ep[method+'_pass']=sum(r['motion_pass'] for r in subset)
        ep[method+'_tracked']=sum(r['tracked_frames'] for r in subset)
        ep[method+'_median_rms_mm']=float(np.median([r['rms_error_mm'] for r in subset]))
    print(path.name,ep['fixed_q_pass'],ep['retarget_ik_pass'],round(ep['wall_s'],2),flush=True)
    return ep,rows

def summarize(rows):
    frames=sum(r['frame_count'] for r in rows)
    return dict(draws=len(rows),motion_pass=sum(r['motion_pass'] for r in rows),
                frames=frames,tracked_frames=sum(r['tracked_frames'] for r in rows),
                median_path_rms_mm=float(np.median([r['rms_error_mm'] for r in rows])),
                failures_per_check={k:sum(k in r['failures'].split('|') for r in rows)
                    for k in ('tracking','workspace','speed','limits','geometry')})

def cohorts():
    ids=Path(__file__).with_name('native_primary_ids.txt').read_text().split()
    with (ROOT/'corpus/manifest.csv').open() as f:
        all_eids={r['episode_id'] for r in csv.DictReader(f)}
    assert len(ids)==len(set(ids))==32 and len(all_eids)==135 and set(ids)<=all_eids
    # Keep the same controlled draws on shared episodes, irrespective of render order.
    return ids,ids+sorted(all_eids-set(ids))

def active_time(eps,workers):
    intervals=sorted((v['start_unix_s'],v['end_unix_s']) for v in eps)
    active=0.
    end=0.
    for a,b in intervals:
        active+=max(0.,b-max(end,a))
        end=max(end,b)
    convert=lambda timestamp:datetime.fromtimestamp(timestamp,timezone.utc).isoformat()
    return dict(start_utc=convert(intervals[0][0]),end_utc=convert(end),wall_s=active,
                worker_s=sum(v['wall_s'] for v in eps),span_s=end-intervals[0][0],workers=workers,
                api_usd=0,tokens=0,
                scope='Union of active simulation intervals, excluding idle waits for the next replay.')

def emit(args,label,ids,data):
    eps=[data[eid][0] for eid in ids]
    rows=[r for eid in ids for r in data[eid][1]]
    assert len(rows)==len(ids)*DRAWS*2
    dump_csv(args.results/(label+'.csv'),eps)
    dump_csv(args.results/(label+'_runs.csv'),rows)
    result=dict(episodes=len(eps),draws_per_episode=DRAWS,limits=LIMITS,
        nominal_motion_pass=sum(e['nominal_motion_pass'] for e in eps),
        unit='World XY registration shift, m. One shared shift per path and pair.',
        distribution='Independent U[-0.01,0.01] per axis. PCG64 seed 62000 + row index. Primary IDs first, then remaining IDs in alphabetical order.',
        outcome='All-frame motion feasibility at 20 Hz. Scripted objects. Arm overlap includes self, other arm and table.',
        fixed_q=summarize(rows[::2]),retarget_ik=summarize(rows[1::2]))
    delta=np.array([(r['retarget_ik_pass']-r['fixed_q_pass'])/DRAWS for r in eps])
    rng=np.random.default_rng(31047)
    bootstrap=rng.choice(delta,(10000,len(eps)),replace=True).mean(1)
    result.update(paired_pass_difference=float(delta.mean()),
                  episode_bootstrap_95=np.quantile(bootstrap,[.025,.975]).tolist(),
                  bootstrap='Paired episode resampling, percentile interval, seed 31047, 10,000 samples.')
    runtime=active_time(eps,args.workers)
    result['timings']=runtime
    for name,obj in [(label+'_summary',result),(label+'_runtime',runtime)]:
        dest=args.results/(name+'.json')
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
        tmp.replace(dest)
    print('summary',label,result,flush=True)

def version(path):
    marker=path/'validation.json'
    files=[path/'task_analysis.json',path/'replay.npz',marker]
    if not marker.is_file() or not all(p.is_file() for p in files):return None
    return tuple((p.stat().st_mtime_ns,p.stat().st_size) for p in files)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=Path,default=ROOT/'results/native/episodes')
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--cohort',choices=['primary','all'],default='primary')
    parser.add_argument('--watch',action='store_true',help='Process scenes when validation.json becomes available.')
    args=parser.parse_args()
    primary,extended=cohorts()
    ids=primary if args.cohort=='primary' else extended
    args.results.mkdir(exist_ok=True,parents=True)
    data={}
    versions={}
    outstanding={}
    emitted=False
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            for eid in ids:
                if eid in data and version(args.episodes/eid)!=versions[eid]:
                    del data[eid]
                    if eid in primary:emitted=False
            if not emitted and all(k in data for k in primary):
                emit(args,'native_sensitivity',primary,data)
                emitted=True
            if all(k in data for k in ids):
                if args.cohort=='all':
                    emit(args,'native_sensitivity_all',extended,data)
                break
            for i,eid in enumerate(ids):
                if len(outstanding)>=args.workers:break
                if eid in data or eid in outstanding.values():continue
                path=args.episodes/eid
                stamp=version(path)
                if not stamp:
                    if not args.watch:raise FileNotFoundError(path/'validation.json')
                    continue
                versions[eid]=stamp
                outstanding[pool.submit(run,(path,i))]=eid
            if not outstanding:
                sleep(5)
                continue
            done,_=wait(outstanding,return_when=FIRST_COMPLETED)
            for future in done:
                eid=outstanding.pop(future)
                if versions[eid]==version(args.episodes/eid):
                    data[eid]=future.result()
                    print('completed',len(data),'of',len(ids),flush=True)
if __name__=='__main__':
    main()
