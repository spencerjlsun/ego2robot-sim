"""Controlled fixture transfers on the original 24 matched source scenes.

The precision block uses the benchmark's detachable insertion gauge.
The companion run_exp2_native_transfer.py measures native hands separately.
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from paired_evidence import physics_hashes
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
from bench import RESULTS, ROOT, ROWS, EPISODES, compose_scene, dump, pv, source, write
from agent import rendering as render
from agent import scene_compiler as sc

cv2.setNumThreads(1)

A='panda iiwa ur5e dexterous_allegro'.split()
B='dual_panda mobile_panda mobile_bimanual'.split()
SCENES={
 'A':'''hoyer_pick-00156 hoyer_pick-00510 hoyer_pick-00900 hoyer_pick-01620
 v6_open_drawer axon_05-00090 humyn_27c96099-01170
 hoyer_reorient-00180 hoyer_reorient-00900 hoyer_reorient-01620
 humyn_terminal-00150 humyn_terminal-00000 humyn_terminal-00600
 v6_whisk_batter axon_02-00030 axon_04-04591'''.split(),
 'B':'''hoyer_tray-00540 hoyer_tray-03690 hoyer_tray-04080
 humyn_36258d50-01440 humyn_af7435b8-00240
 humyn_36258d50-01260 gridai_01-05756 gridai_05-01290'''.split()}
STILLS={'hoyer_pick-00156':A,'hoyer_reorient-00180':A,'v6_open_drawer':A[:3],
        'humyn_terminal-00150':['precision_panda','panda'],
        'hoyer_tray-00540':[B[0],B[2]],'humyn_36258d50-01440':B[1:]}
PNG=RESULTS/'cross_embodiment_stills'
FIELDS='ik_success_rate max_ik_err_m task_success continuous_contact_rate peak_jerk_m_s3 self_collision_count workspace_violation_count obstacle_clearance_m'.split()
SUPPLEMENT='smartdeer_01-00000'
SUBJECTS=SCENES['A']+SCENES['B']+[SUPPLEMENT]

def provenance():
    assert json.loads((ROOT/'inputs'/'matched.json').read_text())['exp2']==SUBJECTS
    files=['SelectiveWorldSpec.json','motion.json','world_spec.json','commands.json']
    out={}
    for eid in SUBJECTS:
        r=source(eid,'result')
        assert r['embodiment']==ROWS[eid]['primary_embodiment'] and r['effort']=='max'
        assert r['source_sha256']==ROWS[eid]['sha256'] and r['call_ids']
        assert hashlib.sha256((ROOT/'corpus'/ROWS[eid]['local_path']).read_bytes()).hexdigest()==r['source_sha256']
        out[eid]={k:hashlib.sha256((EPISODES/eid/k).read_bytes()).hexdigest() for k in files}
        # Final video accounting adds fields to result.json after simulation.
        fields=('episode_id','task_family','embodiment','effort','call_ids','final','adaptation_strategies','source_sha256','signature')
        out[eid]['result_physics']=hashlib.sha256(json.dumps({k:r[k] for k in fields},sort_keys=True).encode()).hexdigest()
    return out

def adapt(eid,robot):
    spec=source(eid)
    w=source(eid,'world_spec')
    src=ROWS[eid]['primary_embodiment']
    family=w['task_family']
    target=sc.REGISTRY[robot]
    note=[]
    if family in ('precision_insert','collar') and robot!='precision_panda':
        w['adapter_pins']=True
        note.append('Controlled insertion fixture with dual-pin gauge')
    if family=='drawer' and robot!='iiwa':
        w.pop('base_mounts',None)
    if family=='tray_transport' and target.mobile:
        # Translate from the bench mounting centre to the stock chassis mounting centre.
        # The compiler can set *both* fixed-base arms back from the loading edge.
        mounts=np.asarray(w.pop('base_mounts',[[0.,.31,0.],[0.,-.31,0.]]),float)
        origin=mounts.mean(axis=0)
        assert np.allclose(mounts-origin,[[0.,.31,0.],[0.,-.31,0.]])
        station_delta=np.array([0.,0.,.75])-origin
        for o in w['objects']+w['fixtures']+w['obstacles']:
            o['pos']=np.add(o['pos'],station_delta)
        for key in ('pos','target'):
            w['camera_pose'][key]=np.add(w['camera_pose'][key],station_delta)
        for pt in w['camera_pose']['landmarks']:
            pt['world_xyz_m']=np.add(pt['world_xyz_m'],station_delta)
        w['calibration']=sc.calibration(w['camera_pose'],source(eid,'motion')['resolution'])
        w['target']=np.add(w['target'],station_delta)
        w.update(table=True,table_z=.75,table_pos=[.59,0,.72],table_size=[.425,.82,.03],
                 check_stop=True,base_goal=[0.,0.,0.])
        note.append('Station translation in metres '+str(station_delta.tolist())+'; chassis parked')
    if src.startswith('mobile') and not target.mobile:
        w.update(table=False,check_stop=False)
        note.append('Fixed mount; world goals retained, no chassis predicate')
    for obstacle in w['obstacles']:
        obstacle['size']=np.array(obstacle['size'])
    s=compose_scene(robot,w)
    if w.get('closing'):
        s.home[s.indices(['payload_joint'])]=w['objects'][0]['travel']
    if robot in B:
        cmds=source(eid,'commands')
        if family in ('tray_transport','mobile_bimanual'):
            for c in cmds:
                if not target.mobile:
                    c.pop('base',None)
                elif family=='tray_transport':
                    c['base']=[0.,0.,0.]
                    c['positions']=np.add(c['positions'],station_delta)
                if target.arms==1:
                    c['positions']=c['positions'][0]
            if target.arms==1:
                note.append('Single handle only; tilt, support and goal still tested')
        elif target.arms==2:
            note.append('Second arm parked')
            for c in cmds:
                base=c['base'] if target.mobile else np.zeros(3)
                park=sc.rz(np.degrees(base[2]))@[.33,-.46,1.18]+np.r_[base[:2],0]
                c['positions']=[c['positions'],park]
                c['rotations']=[c['rotations'],sc.rz(np.degrees(base[2]))@sc.k.DOWN]
                c['jaw']=[c['jaw'],.079]
                if not target.mobile:
                    c.pop('base')
            if family=='reach':
                s.world['target']=[w['target'],park]
    else:
        cmds=sc.motion_plan(s,spec['plan'])
        if family=='pick_place' and w['objects'][0]['type']=='cup' and target.jaw_width:
            for c in cmds:
                c['positions'][2]+=w['objects'][0]['size'][1]
            note.append('Grasp at hollow cup mid-height')
        if family=='drawer' and target.jaw_width is None:
            cmds=[dict(c) for c in cmds]
            for c in cmds:
                c.pop('jaw')
                c.update(positions=c["positions"]+[-.025,0,.062],fingers=sc.k.synergy('pinch'))
            note.append('Finger pinch at handle')
    q=sc.initial(s,cmds[0])
    sc.check_spawn(s,q)
    return s,cmds,q,'; '.join(note)

def still(eid,s,trace,steps):
    spec=source(eid)
    meta=source(eid,'motion')
    clip=ROOT/'corpus'/ROWS[eid]['local_path']
    i=round(steps*(.88 if s.spec.precision or s.world.get('adapter_pins') else .5))
    t,q=trace[i]
    mobile=s.spec.mobile and ROWS[eid]['primary_embodiment'].startswith('mobile')
    ref=int(spec['observation']['ref'])
    idx=render.frame_indices(trace,spec)[i] if mobile else int(np.clip(ref,0,meta['total_frames']-1))
    part=spec['selective_partition']
    plate,_=render.plate_for(clip,idx,meta,part['foreground_boxes'],mobile=mobile)
    width,height=render.dimensions(meta)
    cam0,ori0=s.model.cam_pos.copy(),s.model.cam_quat.copy()
    if mobile:
        render.mobile_view(s,q,cam0)
    big=render.SelectiveRenderer(s,2*width,2*height,aa=2)
    # Retain all visible meshes in both views, including natural occlusions.
    d=s.data(q)
    try:
        for view in ('ego','wide'):
            image=big.render(d,view,plate)
            assert cv2.imwrite(str(PNG/f'{eid}__{s.embodiment_id}__{view}.png'),image[:,:,::-1])
    finally:
        s.model.cam_pos[:]=cam0
        s.model.cam_quat[:]=ori0
    return dict(time_s=t,ego_hidden_links=[],index=i,source_plate=int(idx),robot=s.embodiment_id,episode_id=eid)

def run(job):
    g,eid,robot=job
    r=source(eid,'result')
    if g=='supplement':
        assert source(eid,'world_spec')['task_family']=='cap'
    started=time.monotonic()
    primitive=source(eid,'world_spec')['task_family']
    gauge=primitive in ('precision_insert','collar') and robot!='precision_panda'
    trace=[]
    trace_dir=RESULTS/'exp2_runs'/eid/robot
    stage='compile'
    note=''
    try:
        s,c,q,note=adapt(eid,robot)
        stage='simulate'
        m=pv.verify(s,c,initial_q=q,trace=trace,settle=1.,ik_options=dict(max_iter=30))
    except (ValueError,RuntimeError) as exc:
        # Reject intersecting spawns and unstable physics without dropping trials.
        m=dict.fromkeys(FIELDS)
        m.update(task_success=False,failure_stage=stage,error=str(exc))
        (trace_dir/'trace.npz').unlink(missing_ok=True)
    else:
        stage='completed'
    elapsed=time.monotonic()-started
    row=dict(episode_id=eid,task_family=r['task_family'],group=g,target_embodiment=robot,
        compiled_ok=stage!='compile',**{k:m[k] for k in FIELDS},sim_wall_s=elapsed,
        adaptation_strategies=';'.join(r['adaptation_strategies']),note=note,
        source_embodiment=ROWS[eid]['primary_embodiment'],
        source_physics_success=r['final']['task_success'],
        fixture='dual_pin' if gauge else 'standard',primitive=primitive,
        simulated=stage=='completed',error=m.get('error',''),source_call_ids=';'.join(r['call_ids']))
    if stage=='completed' and m['obstacle_clearance_m'] is None:
        row['obstacle_clearance_m']=float('inf')
    if g=='supplement':
        row.update(note='Separate cap diagnostic with a fixed bottle fixture.',rotation_deg=m.get('rotation_deg'))
    dump(trace_dir/'verification.json',m)
    frame=None
    if stage=='completed':
        dump(trace_dir/'world_spec.json',s.world)
        dump(trace_dir/'commands.json',c)
        np.savez_compressed(trace_dir/'trace.npz',time_s=[t for t,_ in trace],qpos=[q for _,q in trace])
        if robot in STILLS.get(eid,[]):
            frame=still(eid,s,trace,len(c))
    print(eid,robot,m['task_success'],m.get('error',''),flush=True)
    return row,frame

def jobs():
    return [(g,eid,robot) for g,robots in [('A',A),('B',B)] for eid in SCENES[g] for robot in robots]

def measured_mean(rows,key):
    values=[r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
    return float(np.mean(values)) if values else None

def aggregate(rows):
    out=[]
    for g,robot in sorted({(r['group'],r['target_embodiment']) for r in rows}):
        sample=[r for r in rows if r['target_embodiment']==robot]
        means={k:measured_mean(sample,k) for k in ['compiled_ok','simulated',*FIELDS[:-1],'sim_wall_s']}
        out.append(dict(group=g,target_embodiment=robot,n=len(sample),means=means,
                        mean_clearance_m=measured_mean(sample,'obstacle_clearance_m')))
    return out

def main(workers):
    start=time.perf_counter()
    begin=datetime.now(timezone.utc).isoformat()
    code=physics_hashes()
    hashes=provenance()
    PNG.mkdir(exist_ok=True)
    for eid,robots in STILLS.items():
        for robot in robots:
            for view in ('ego','wide'):
                (PNG/f'{eid}__{robot}__{view}.png').unlink(missing_ok=True)
    main_jobs=jobs()
    assert len(set(main_jobs))==len(main_jobs)==88
    assert len(set(e for _,e,_ in main_jobs))==24
    supp=[('supplement',SUPPLEMENT,r) for r in A]
    reference=('reference','humyn_terminal-00150','precision_panda')
    with ProcessPoolExecutor(workers) as pool:
        pairs=list(pool.map(run,main_jobs+supp+[reference]))
    assert hashes==provenance(), 'Controlled source inputs changed during the transfer run'
    assert code==physics_hashes(), 'Compiler changed during controlled transfer'
    dump(RESULTS/'exp2_input_sha256.json',hashes)
    rows=[r for r,_ in pairs[:88]]
    caps=[r for r,_ in pairs[88:-1]]
    write('exp2_cross_embodiment',rows)
    write('exp2_cap_supplement',caps)
    stills=[f for _,f in pairs if f]
    assert len(stills)==sum(r['simulated'] and r['target_embodiment'] in STILLS.get(r['episode_id'],[]) for r,_ in pairs)
    def counts(sample):
        return dict(n=len(sample),compiled=sum(int(r['compiled_ok']) for r in sample),
                    simulated=sum(int(r['simulated']) for r in sample),
                    passed=sum(int(r['task_success']) for r in sample),
                    frames_ik_mean=measured_mean(sample,'ik_success_rate'))
    counts_by_fixture={k:counts([r for r in rows if r['fixture']==k]) for k in ('standard','dual_pin')}
    source_failures=sorted({r['episode_id'] for r in rows if not r['source_physics_success']})
    dump(RESULTS/'exp2_summary.json',dict(groups=aggregate(rows),stills=stills,overall=counts(rows),
        fixture_blocks=counts_by_fixture,cap_diagnostic=counts(caps),source_failures=source_failures,
        notes='The source cohort is fixed before replay. Group A has 16 scenes and four arms. '
              'Group B has eight scenes and three station configurations. The controlled insertion block '
              'uses a two-pin gauge. Cap trials and the reference image are separate. '
              'Infinite clearance denotes a scene without obstacles. Both views retain all robot links. '
              'Rejected spawns and unstable rollouts count as failures. Tracking means use completed rollouts.'))
    runtime=dict(wall_s=time.perf_counter()-start,workers=workers,scored=88,cap=4,reference=1,
        start_utc=begin,end_utc=datetime.now(timezone.utc).isoformat(),physics_sha256=code,
        simulation_worker_s=sum(r['sim_wall_s'] for r,f in pairs),
        images=2*len(stills),new_api_calls=0,new_api_tokens=0,new_api_usd=0)
    dump(RESULTS/'exp2_runtime.json',runtime)
    print(counts(rows),counts_by_fixture,counts(caps),runtime,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    main(parser.parse_args().workers)
