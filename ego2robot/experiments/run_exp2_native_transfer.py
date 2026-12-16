"""Kinematic transfer on the matched 20 stationary, single-arm registrations.

This experiment preserves the target TCP track, scene, camera, object trajectory,
source-frame indices and timing. Parallel jaws can exchange their two opposing
pads by a single constant 180-degree rotation about local Z. Every target runs
fresh IK and FK with the original robot meshes and joint limits.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'native'))
from env8 import CASES, read, write
from verify_exp2_sources import INDEX,source_hashes
from agent.fit import SceneFit, compose_scene, REGISTRY, solve_ik, penetrating
from agent.draw import Renderer
from agent.timeline import velocity, RATE
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

TARGETS = ['panda','iiwa','ur5e','dexterous_allegro']
RESULTS = ROOT / 'results'
STILLS = RESULTS / 'exp2_native_stills'
TRACES = RESULTS / 'exp2_native_runs'
COHORT = read(ROOT/'inputs'/'exp2_native_ids.json')
assert len(COHORT)==len(set(COHORT))==20
assert all(REGISTRY[CASES[k]['robot']].arms==1 and not REGISTRY[CASES[k]['robot']].mobile for k in COHORT)

def setup(src, eid, robot):
    path = src/eid
    g = read(path/'scene_plan.json')
    meta = read(path/'task_analysis.json')
    log = read(path/'motion_correction_log.json')
    mount = log['mount_candidates'][log['choice']]
    assert meta['native_only'] and meta['robot']==g['robot']==CASES[eid]['robot']
    raw = read(RESULTS/'inference'/'max'/(eid+'.json'))
    assert raw['signature']==g['source_signature'] and raw['source_sha256']==meta['sha256']
    assert 'adapter' not in g and 'links' not in g
    with np.load(path/'replay.npz',allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in archive.files}
    x = arrays['source_frame']
    assert np.all(np.diff(x)>0) and np.allclose(arrays['time_s'],np.arange(len(x))/RATE)
    assert not np.any(arrays['base'])
    g['robot'] = robot
    m = dict(width=round(meta['K'][0][2]*2),height=round(meta['K'][1][2]*2),fps=meta['source_fps'])
    f = SceneFit(g,m,x,mount['reach'],mount['lateral'],mount['scale'])
    p,r = f.object()
    assert np.allclose(p,arrays['object_xyz']) and np.allclose(r,arrays['object_rotation'])
    assert np.allclose(f.K,meta['K']) and np.allclose(f.eye,meta['eye'])
    assert np.allclose(f.jaws,arrays['nominal_width'])
    f.goals = f.native = arrays['tcp_target']
    s = compose_scene(robot,f.config())
    assert np.allclose(s.world['base_mounts'],meta['mounts'])
    assert all('adapter' not in s.model.body(i).name for i in range(s.model.nbody))
    assert s.model.nsite and not s.spec.precision and not s.world.get('adapter_pins')
    return s,f,arrays

def evaluate(s,f,axes):
    positions = f.goals
    previous = None
    n = len(positions)
    coordinates = np.empty((n,s.model.nq))
    fk = np.empty_like(positions)
    rotations = np.empty_like(axes)
    overlap = np.zeros(n,bool)
    for i,position in enumerate(positions):
        result = solve_ik(s,position,axes[i],previous=previous,fingers=f.fingers[i],
            max_iter=55 if 'tcp_tolerance_m' in f.g else 45,tol=f.g.get('tcp_tolerance_m',.00035),angle_tol=.003)
        previous = result.qpos
        coordinates[i] = previous
        d = s.data(previous)
        site = d.site(s.sites[0])
        fk[i,0],rotations[i,0] = site.xpos,site.xmat.reshape(3,3)
        overlap[i] = penetrating(s,previous)
    delta = np.linalg.norm(fk-positions,axis=-1).ravel()
    angle = Rotation.from_matrix(rotations[:,0].transpose(0,2,1)@axes[:,0]).magnitude()
    good = (delta<=.001)&(angle<=.01)
    radius = np.linalg.norm(fk-np.asarray(s.world['base_mounts'])[None],axis=-1)
    z = fk[:,:,2]-np.asarray(s.world['base_mounts'])[:,2]
    limited = s.model.jnt_limited.astype(bool)
    limits = s.model.jnt_range[limited]
    bounded = coordinates[:,s.model.jnt_qposadr[limited]]
    violations = np.count_nonzero((bounded<limits[:,0]-1e-8)|(bounded>limits[:,1]+1e-8))
    arm = coordinates[:,s.indices(s.arms[0])]
    speeds = np.asarray(velocity(fk,rotations,arm))
    peak = speeds.max(axis=1)
    checks = dict(ik=good.all(),limits=violations==0,workspace=radius.min()>=.25 and radius.max()<=.80 and z.min()>=.01,
                  velocity=peak[0]<=.60 and peak[1]<=1.50 and peak[2]<=2.175,
                  separation=not overlap.any())
    row = dict(frames=n,ik_ok=int(good.sum()),ik_rate=float(good.mean()),
        ik_error_mm=float(delta.max()*1000),ik_error_rad=float(angle.max()),
        max_linear_m_s=float(peak[0]),max_angular_rad_s=float(peak[1]),max_arm_joint_rad_s=float(peak[2]),
        radius_min_m=float(radius.min()),radius_max_m=float(radius.max()),z_min_m=float(z.min()),
        penetration_frames=int(overlap.sum()),limit_violations=int(violations),
        motion_check=bool(all(checks.values())),failures='|'.join(k for k,v in checks.items() if not v))
    penalty = (not row['motion_check'],int((~good).sum()),int(overlap.sum()),len(row['failures'].split('|')),
               float((peak/[.6,1.5,2.175]).max()))
    traces = dict(qpos=coordinates,fk_xyz=fk,fk_rotation=rotations,tcp_rotation=axes,ik_error=np.c_[delta,angle],
                  arm_speed=speeds,penetration=overlap)
    return penalty,row,traces

def still(src,eid,s,f,coordinates,i):
    from plans import registered as mod
    from preview import clean,frame
    plate = cv2.imread(str(src/eid/'plate.png'))
    idx = int(round(f.X[i]))
    if f.g.get('dynamic'):
        clip = cv2.VideoCapture(str(ROOT/'corpus/clips'/(eid+'.mp4')))
        try:
            plate,_ = clean(mod,f.g,frame(clip,idx),idx)
        finally:
            clip.release()
    if hasattr(mod,'reproject_plate'):
        plate,_ = mod.reproject_plate(eid,f.g,plate,np.zeros(plate.shape[:2],np.uint8),idx)
    assert plate is not None
    state = s.data(coordinates[i])
    for view,bg in [('ego',plate),('wide',None)]:
        w,h = (f.meta['width'],f.meta['height']) if bg is not None else (960,540)
        renderer = Renderer(s,f,mod,2*w,2*h)
        image,_ = renderer.paint(state,i,bg)
        name = f'{eid}__{s.embodiment_id}__{view}.png'
        assert cv2.imwrite(str(STILLS/name),cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA))

def preview_index(eid,f):
    # Compare every robot at the same source-relative instant, retaining occlusions.
    active = np.flatnonzero(f.closures[:,0]>.86)
    return int(active[len(active)//2]) if len(active) else len(f.X)//2

def transfer(args):
    src,eid,robot = args
    start = time.perf_counter()
    source = CASES[eid]['robot']
    s,f,a = setup(src,eid,robot)
    # The precision station in the native track is a Panda with the standard jaws.
    reference = robot==('panda' if source=='precision_panda' else source)
    preferred = 180 if robot!='dexterous_allegro' and ((robot=='iiwa') != (source=='iiwa')) else 0
    candidates = [preferred]
    if robot!='dexterous_allegro':
        candidates.append(180-preferred)
    options = []
    for turn in candidates:
        axes = a['tcp_rotation'] if turn==0 else a['tcp_rotation']@np.diag([-1.,-1.,1.])
        penalty,obs,track = evaluate(s,f,axes)
        options.append((penalty,turn,obs,track))
        if obs['motion_check']:
            break
    _,turn,obs,track = min(options,key=lambda item:item[0])
    wall = time.perf_counter()-start
    i = preview_index(eid,f)
    row = dict(episode_id=eid,task_family=CASES[eid]['family'],source_embodiment=source,
        target_embodiment=robot,reference=reference,pad_exchange_deg=turn,attempts=len(options),
        **obs,solver_wall_s=wall,still_index=i,source_frame=int(round(f.X[i])),
        replay_sha256=hashlib.sha256((src/eid/'replay.npz').read_bytes()).hexdigest())
    np.savez_compressed(TRACES/f'{eid}__{robot}.npz',**track,**{k:a[k] for k in
        ('source_frame','time_s','tcp_target','object_xyz','object_rotation','nominal_width')})
    still(src,eid,s,f,track['qpos'],i)
    row['wall_s'] = time.perf_counter()-start
    print(eid,robot,'reference' if reference else 'transfer',obs['motion_check'],obs['failures'],round(row['wall_s'],3),flush=True)
    return row

def summary(rows):
    total = sum(r['frames'] for r in rows)
    valid = sum(r['ik_ok'] for r in rows)
    return dict(n=len(rows),passed=sum(r['motion_check'] for r in rows),
        perfect_ik=sum(r['ik_ok']==r['frames'] for r in rows),
        frames=total,ik_ok=valid,ik_rate=valid/total,mean_episode_ik=float(np.mean([r['ik_rate'] for r in rows])))

def run(src,workers):
    start = time.perf_counter()
    begin = datetime.now(timezone.utc).isoformat()
    hashes = source_hashes(src,COHORT)
    for p in [TRACES,STILLS]:
        p.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(transfer,[(src,eid,target) for eid in COHORT for target in TARGETS]))
    novel = [r for r in rows if not r['reference']]
    controls = [r for r in rows if r['reference']]
    assert len(novel)==60 and len(controls)==20
    current=source_hashes(src,COHORT)
    changed=[k for k in hashes if hashes[k]!=current[k]]
    assert not changed, 'Changed native transfer inputs '+str(changed)
    assert all(hashes[r['episode_id']+'/replay.npz']==r['replay_sha256'] for r in rows)
    with (RESULTS/'exp2_native_transfer.csv').open('w',newline='') as output:
        table = csv.DictWriter(output,list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    write(INDEX,hashes)
    report = dict(all_pairs=summary(rows),references=summary(controls),transfers=summary(novel),
        targets={k:summary([r for r in novel if r['target_embodiment']==k]) for k in TARGETS},
        cohort=COHORT,source='Twenty matched stationary single-arm scene plans and TCP tracks from the current run',
        invariants='TCP positions, task objects, camera, base, timestamps and reference geometry remain fixed. '
        'Parallel jaws may swap contact pads using one constant half-turn around the approach axis. '
        'Native Allegro uses its finger synergy. The precision reference uses standard Panda jaws.',
        criterion='Every frame must reach 1 mm and 0.01 rad. Joint limits, radius 0.25 to 0.80 m and z >= 0.01 m apply. '
        'FK speed bounds are 0.60 m/s, 1.50 rad/s and 2.175 rad/s per arm joint. '
        'Reject robot self or table penetration over 1 mm. This measures kinematic compatibility. '
        'The 88 controlled trials separately measure object-state outcomes.')
    write(RESULTS/'exp2_native_summary.json',report)
    runtime = dict(wall_s=time.perf_counter()-start,workers=workers,pairs=len(rows),
        start_utc=begin,end_utc=datetime.now(timezone.utc).isoformat(),
        solver_worker_s=sum(r['solver_wall_s'] for r in rows),images=2*len(rows),
        new_api_calls=0,new_api_tokens=0,new_api_usd=0)
    write(RESULTS/'exp2_native_runtime.json',runtime)
    print(report,runtime,flush=True)

if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    opt = cli.parse_args()
    run(RESULTS/'native/episodes',opt.workers)
