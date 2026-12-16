"""Controlled fixture transfers on the original 24 matched source scenes.

The precision block uses the benchmark's detachable insertion gauge.
The companion run_exp2_native_transfer.py measures native hands separately.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
from bench import RESULTS, ROOT, ROWS, compose_scene, dump, pv, source, write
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

def adapt(eid,robot):
    spec=source(eid)
    w=source(eid,'world_spec')
    src=ROWS[eid]['primary_embodiment']
    family=w['task_family']
    target=sc.REGISTRY[robot]
    note=[]
    if family=='precision_insert' and robot!='precision_panda':
        w['adapter_pins']=True
        note.append('Controlled insertion fixture with dual-pin gauge')
    if family=='drawer' and robot!='iiwa':
        w.pop('base_mounts',None)
    if family=='tray_transport' and target.mobile:
        # Translate the entire tabletop station from bench to chassis height.
        for o in w['objects']+w['fixtures']+w['obstacles']:
            o['pos'][2]+=.75
        for key in ('pos','target'):
            w['camera_pose'][key][2]+=.75
        w['target'][2]+=.75
        w.update(table=True,table_z=.75,table_pos=[.59,0,.72],table_size=[.425,.82,.03],
                 check_stop=True,base_goal=[0.,0.,0.])
        note.append('Station translated +0.75 m; chassis parked')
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
                    c['positions']=np.add(c['positions'],[0,0,.75])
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
    idx=render.frame_indices(trace,spec)[i] if mobile else meta['distilled_frame_indices'][0]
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
    s,c,q,note=adapt(eid,robot)
    trace=[]
    m=pv.verify(s,c,initial_q=q,trace=trace,settle=1.,ik_options=dict(max_iter=30))
    elapsed=time.monotonic()-started
    row=dict(episode_id=eid,task_family=r['task_family'],group=g,target_embodiment=robot,
        compiled_ok=True,**{k:m[k] for k in FIELDS},sim_wall_s=elapsed,
        adaptation_strategies=';'.join(r['adaptation_strategies']),note=note,
        source_embodiment=ROWS[eid]['primary_embodiment'],
        source_physics_success=r['final']['task_success'],
        fixture='dual_pin' if s.world.get('adapter_pins') else 'standard',
        primitive=s.world['task_family'])
    if m['obstacle_clearance_m'] is None:
        row['obstacle_clearance_m']=float('inf')
    if g=='supplement':
        row.update(note='Separate cap diagnostic with a fixed bottle fixture.',rotation_deg=m['rotation_deg'])
    trace_dir=RESULTS/'exp2_runs'/eid/robot
    dump(trace_dir/'verification.json',m)
    np.savez_compressed(trace_dir/'trace.npz',time_s=[t for t,_ in trace],qpos=[q for _,q in trace])
    frame=still(eid,s,trace,len(c)) if robot in STILLS.get(eid,[]) else None
    print(eid,robot,m['task_success'],flush=True)
    return row,frame

def jobs():
    return [(g,eid,robot) for g,robots in [('A',A),('B',B)] for eid in SCENES[g] for robot in robots]

def aggregate(rows):
    out=[]
    for g,robot in sorted({(r['group'],r['target_embodiment']) for r in rows}):
        sample=[r for r in rows if r['target_embodiment']==robot]
        means={k:np.mean([r[k] for r in sample]) for k in ['compiled_ok',*FIELDS[:-1],'sim_wall_s']}
        clearance=[r['obstacle_clearance_m'] for r in sample if np.isfinite(r['obstacle_clearance_m'])]
        out.append(dict(group=g,target_embodiment=robot,n=len(sample),means=means,
                        mean_clearance_m=np.mean(clearance) if clearance else None))
    return out

def main(workers):
    start=time.perf_counter()
    PNG.mkdir(exist_ok=True)
    main_jobs=jobs()
    assert len(set(main_jobs))==len(main_jobs)==88
    assert len(set(e for _,e,_ in main_jobs))==24
    supp=[('supplement','smartdeer_01-00000',r) for r in A]
    reference=('reference','humyn_terminal-00150','precision_panda')
    with ProcessPoolExecutor(workers) as pool:
        pairs=list(pool.map(run,main_jobs+supp+[reference]))
    rows=[r for r,_ in pairs[:88]]
    caps=[r for r,_ in pairs[88:-1]]
    write('exp2_cross_embodiment',rows)
    write('exp2_cap_supplement',caps)
    stills=[f for _,f in pairs if f]
    assert len(stills)==sum(map(len,STILLS.values()))
    def counts(sample):
        return dict(n=len(sample),compiled=sum(int(r['compiled_ok']) for r in sample),
                    passed=sum(int(r['task_success']) for r in sample),
                    frames_ik_mean=float(np.mean([r['ik_success_rate'] for r in sample])))
    counts_by_fixture={k:counts([r for r in rows if r['fixture']==k]) for k in ('standard','dual_pin')}
    source_failures=sorted({r['episode_id'] for r in rows if not r['source_physics_success']})
    dump(RESULTS/'exp2_summary.json',dict(groups=aggregate(rows),stills=stills,overall=counts(rows),
        fixture_blocks=counts_by_fixture,cap_diagnostic=counts(caps),source_failures=source_failures,
        notes='The source cohort is fixed before replay. Group A has 16 scenes and four arms. '
              'Group B has eight scenes and three station configurations. The controlled insertion block '
              'uses a two-pin gauge. Cap trials and the reference image are separate. '
              'Infinite clearance denotes a scene without obstacles. Both views retain all robot links.'))
    runtime=dict(wall_s=time.perf_counter()-start,workers=workers,scored=88,cap=4,reference=1,
        simulation_worker_s=sum(r['sim_wall_s'] for r,f in pairs),
        images=2*len(stills),new_api_calls=0,new_api_tokens=0,new_api_usd=0)
    dump(RESULTS/'exp2_runtime.json',runtime)
    print(counts(rows),counts_by_fixture,counts(caps),runtime,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    main(parser.parse_args().workers)
