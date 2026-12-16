"""Fresh V8 episode compilation and verifier-driven local repair."""
import os
os.environ.update(VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from concurrent.futures import ProcessPoolExecutor
import csv,hashlib,math,json,sys,time,gzip
from pathlib import Path
from uuid import uuid4
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from agent.astra_client import dump,MODEL
from agent.reflexive_critic import faults,rank,REPROJECTION_PX
from agent.scene_compiler import compile_scene,REGISTRY
from agent.rendering import preservation
cv2.setNumThreads(1)
def costs():
    out={}
    for c in csv.DictReader((ROOT/'ledger/costs.csv').open()):
        for k in ('http_status','uncached_input_tokens','cached_input_tokens','output_tokens','total_tokens','elapsed_s','est_cost_usd','parsed'):
            c[k]=json.loads(c[k].lower()) if c[k] else None
        out[c['call_id']]=c
    return out
RESULTS = ROOT/'results'
EPISODES = RESULTS/'exp1_episodes'
FIELDS = ('episode_id source_dataset license task_family embodiment api_ok initial_task_success '
          'final_task_success repair_rounds ik_success_rate max_ik_err_m continuous_contact_rate '
          'peak_rim_load_N peak_jerk_m_s3 self_collision_count workspace_violation_count '
          'obstacle_clearance_m reprojection_err_px background_preservation_ratio uncached_tokens '
          'cached_tokens output_tokens total_tokens api_wall_s sim_wall_s est_cost_usd '
          'adaptation_strategies failure_mode').split()


def read(path):
    return json.loads(path.read_text())


def manifest():
    with (ROOT/'corpus/manifest.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=135 or len({r['episode_id'] for r in rows})!=135:
        raise ValueError('expected 135 distinct episodes')
    if set(REGISTRY)!={r['primary_embodiment'] for r in rows} or len({r['task_family'] for r in rows})!=8:
        raise ValueError('incomplete strata')
    return rows


def failure(m):
    if not faults(m):
        return ''
    if m['obstacle_clearance_m'] is not None and m['obstacle_clearance_m']<0:
        return 'obstacle_collision'
    if m['self_collision_count']:
        return 'self_collision'
    if m['workspace_violation_count']:
        return 'workspace_violation'
    if m['ik_success_rate']<.98:
        return 'kinematic_reach'
    if m['peak_rim_load_N']>5:
        return 'rim_impact'
    if not m['task_success']:
        if m.get('base_stop_speed',0)>.01 or m.get('base_error',0)>.025:
            return 'base_stop'
        if 'insertion_depth_m' in m:
            return 'insertion_or_bore_contact'
        if 'rotation_deg' in m or 'opening' in m:
            return 'insufficient_joint_travel'
        if 'coverage' in m:
            return 'insufficient_coverage'
        if 'final_tracking_err_m' in m:
            return 'reach_tracking'
        if m.get('supported_fraction',1)<.9:
            return 'contact_slip'
        return 'grasp_miss' if not m['continuous_contact_rate'] else 'transport_target_miss'
    return 'orientation' if 'orientation' in faults(m) else 'reprojection_exceeded'


def row_for(r, result):
    eid = r['episode_id']
    robot = r['primary_embodiment']
    if (result['episode_id']!=eid or result['effort']!='max' or not result['critic_enabled']
        or result['source_sha256']!=r['sha256'] or result['embodiment']!=robot
        or result['baseline_mode']!='astra_corrected' or not 0<=result['repair_rounds']<=2):
        raise ValueError('incompatible episode')
    ledger = costs()
    calls = [c for c in ledger.values() if c['episode_id']==eid and c['stage'] in ('registration','review')]
    rc = read(RESULTS/'inference/review'/(eid+'.json'))
    current = set(result.get('current_call_ids',result['call_ids'])) | set(rc['call_ids'])
    parsed = [c for c in calls if c['parsed'] and c['call_id'] in current]
    expected = {'registration','review'}
    if not expected.issubset({c['stage'] for c in parsed}) or any(
            c['episode_id']!=eid or c['embodiment']!=robot or c['requested_effort']!='max'
            or c['model']!=MODEL or (c['parsed'] and c['call_id'] in current and (c['response_model']!=MODEL or
            c['response_effort']!='max' or c['http_status']!=200 or c['total_tokens'] is None))
            for c in calls):
        raise ValueError('unverified API provenance')
    m = result['final']
    fields = {k:m[k] for k in FIELDS[9:18]}
    if fields['obstacle_clearance_m'] is None:
        # infimum over the empty set. No finite observation is imputed.
        fields['obstacle_clearance_m'] = math.inf
    metered = [c for c in calls if c['total_tokens'] is not None]
    def total(key):
        return sum(c[key] for c in metered)
    row = dict(episode_id=eid,source_dataset=r['source_dataset'],license=r['license'],
        task_family=r['task_family'],embodiment=robot,api_ok=True,
        initial_task_success=not faults(result['initial']),final_task_success=not faults(m),
        repair_rounds=result['repair_rounds'],**fields,
        background_preservation_ratio=result['background_preservation_ratio'],
        uncached_tokens=total('uncached_input_tokens'),cached_tokens=total('cached_input_tokens'),
        output_tokens=total('output_tokens'),total_tokens=total('total_tokens'),
        api_wall_s=round(sum(c['elapsed_s'] for c in calls if c['elapsed_s'] is not None),4),
        sim_wall_s=result['sim_wall_s'],est_cost_usd=round(total('est_cost_usd'),9),
        adaptation_strategies=';'.join(result['adaptation_strategies']),failure_mode=failure(m))
    if any(not math.isfinite(row[k]) for k in FIELDS[8:26] if k!='obstacle_clearance_m'):
        raise ValueError('missing numeric measurement')
    return row


def totals(rows):
    n = len(rows)
    fields = 'api_ok initial_task_success final_task_success repair_rounds uncached_tokens cached_tokens output_tokens total_tokens api_wall_s sim_wall_s est_cost_usd'
    v = {k:sum(r[k] for r in rows) for k in fields.split()}
    v['est_cost_usd'] = round(v['est_cost_usd'],9)
    return dict(v,episodes=n,initial_success_rate=v['initial_task_success']/n,
                final_success_rate=v['final_task_success']/n,
                repair_lift=(v['final_task_success']-v['initial_task_success'])/n,
                prompt_cache_hit_rate=v['cached_tokens']/(v['cached_tokens']+v['uncached_tokens']),
                episodes_with_cache_hits=sum(r['cached_tokens']>0 for r in rows),
                mean_usd_per_episode=v['est_cost_usd']/n,mean_tokens_per_episode=v['total_tokens']/n,
                mean_background_preservation_ratio=np.mean([r['background_preservation_ratio'] for r in rows]))


def consolidate(rows):
    tmp = RESULTS/(uuid4().hex+'.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(RESULTS/'exp1_full_135.csv')
    results = [read(EPISODES/r['episode_id']/'result.json') for r in rows]
    ids = [cid for result in results for cid in result['call_ids']]
    if len(set(ids))!=len(ids):
        raise ValueError('duplicate call linkage')
    dump(RESULTS/'exp1_summary.json',totals(rows))

from copy import deepcopy
from agent.registration import make_spec
from agent import scene_compiler as sc
from scipy.optimize import least_squares
def infer(r,effort):
    eid=r['episode_id']
    raw=read(RESULTS/'inference'/effort/(eid+'.json'))
    meta=read(ROOT/'inputs/frames'/eid/'motion.json')
    assert raw['source_sha256']==r['sha256']==meta['source_sha256'] and raw['image_sha256']==meta['image_sha256']
    assert raw['effort']==effort and raw['episode_id']==eid
    assert hashlib.sha256((ROOT/'corpus'/r['local_path']).read_bytes()).hexdigest()==r['sha256']
    call=read(ROOT/'ledger/raw_calls'/(raw['call_ids'][-1]+'.json'))
    assert call['response_effort']==effort and call['parsed'] and call['total_tokens'] and call['response_model']==MODEL
    meta.update(episode_id=eid,task_family=r['task_family'],task_label=r['task_label'],target_embodiment=r['primary_embodiment'])
    return raw,meta,make_spec(r,raw,meta)
def camera_refit(spec,res):
    cam=spec['selective_partition']['camera_fit']
    initial=np.r_[cam['cam_pos_m'],cam['cam_target_m'],cam['fovy_deg']]
    def error(x):
        c=sc.calibration(dict(pos=x[:3],target=x[3:6],fovy=x[6],landmarks=cam['2D_landmarks']),res)
        pts=np.column_stack([c['landmarks'],np.ones(len(c['landmarks']))])@c['world_to_camera'].T@np.array(c['K']).T
        return np.r_[(pts[:,:2]/np.maximum(pts[:,2:],.02)-c['pixels']).ravel(),(x-initial)*[80,80,80,80,80,80,1.5]]
    radius=np.array([.2,.13,.2,.13,.13,.13,min(initial[6]*.48,12.)])
    x=least_squares(error,initial,bounds=(initial-radius,initial+radius),max_nfev=32).x
    cam.update(cam_pos_m=x[:3],cam_target_m=x[3:6],fovy_deg=x[6])
def repair(spec,run,res,i):
    cand=deepcopy(spec);p=cand['plan'];s,cmd,m,trace=run;family=s.world['task_family']
    issues=faults(m)
    if 'reprojection_err_px'in issues:camera_refit(cand,res)
    if m['task_success'] and set(issues)=={'reprojection_err_px'}:return cand
    p['speed_scale']=.83 if i==1 else .65
    if family=='pick_place':
        p['closure']=1. if i==1 else .86
        p['lift_m']=.145 if i==1 else .185
        if i==2:p['grasp_offset_m']=[-.004,0,.004]
    elif family=='cap':
        p['cycles']=5+i
        if i==2:p['grasp_offset_m']=[0,0,-.004]
    elif family in ('precision_insert','collar'):p['insert_depth_m']=.01 if i==1 else .008
    elif family in ('tray_transport','mobile_bimanual'):
        p['lift_m']=.132
        if i==2:p['grasp_offset_m']=[0,0,-.004]
    elif family=='drawer':p['grasp_offset_m']=[.004*(-1)**i,0,.003]
    return cand
def process(r):
    eid=r['episode_id'];folder=EPISODES/eid;folder.mkdir(parents=True,exist_ok=True)
    raw,meta,spec=infer(r,'max');robot=r['primary_embodiment'];res=meta['resolution']
    dump(folder/'motion.json',meta);dump(folder/'initial_spec.json',spec)
    timings=[];hist=[]
    for i in range(3):
        t=time.monotonic()
        if i and not faults(run[2]):break
        candidate=repair(spec,run,res,i) if i else spec
        if i:dump(folder/f'proposal_{i}.json',candidate)
        entry=dict(round=i,accepted=False)
        if i:entry['patch']=dict(plan=candidate['plan'],camera_fit=candidate['selective_partition']['camera_fit'])
        else:entry['baseline_id']=raw['signature']
        try:
            trial=compile_scene(candidate,robot,resolution=res)
            issues=faults(trial[2]);entry.update(metrics=trial[2],issues=issues)
            if not i or (set(issues)<=set(faults(run[2])) and rank(trial[2],REPROJECTION_PX)<rank(run[2],REPROJECTION_PX)):
                spec,run=candidate,trial;entry['accepted']=True
            else:entry['rejected']='no Pareto improvement'
        except (ValueError,RuntimeError) as e:
            if not i:raise
            entry['rejected']=str(e)
        timings.append(time.monotonic()-t);hist.append(entry)
    scene,commands,metrics,trace=run
    for name,val in [('history',hist),('SelectiveWorldSpec',spec),('world_spec',scene.world),('commands',commands)]:dump(folder/(name+'.json'),val)
    np.savez_compressed(folder/'trace.npz',time_s=[t for t,_ in trace],qpos=[q for _,q in trace])
    result=dict(episode_id=eid,task_family=r['task_family'],embodiment=robot,effort='max',baseline_mode='astra_corrected',critic_enabled=True,critic='trace_constrained_local_search',call_ids=raw['call_ids'],current_call_ids=raw['call_ids'],initial=hist[0]['metrics'],final=metrics,repair_rounds=len(hist)-1,task_success_lift=int(metrics['task_success'])-int(hist[0]['metrics']['task_success']),remaining_issues=faults(metrics),predicate=scene.world['task_family'],limitations=spec['limitations'],omitted_objects=scene.world['unmodeled_objects'],render_verified=False,sim_wall_s=sum(timings),simulation_times_s=timings,background_preservation_ratio=None,source_sha256=r['sha256'],signature=raw['signature'],adaptation_strategies=[k['adaptation_strategy']for k in spec['embodiment_adaptations']])
    dump(folder/'result.json',result)
    print(eid,result['predicate'],metrics['task_success'],result['remaining_issues'],round(sum(timings),2),flush=True)
    return eid
def matched():
    ids=read(ROOT/'inputs/matched.json')['exp4'];rows={r['episode_id']:r for r in manifest()};pairs=[]
    for e in ['medium','high']:
        for eid in ids:
            r=rows[eid];a,m,s=infer(r,e)
            pairs.append(dict(episode_id=eid,effort=e,embodiment=r['primary_embodiment'],resolution=m['resolution'],source_sha256=r['sha256'],call_ids=a['call_ids'],spec=s))
    dump(ROOT/'inputs/exp4_inputs.json',dict(episodes=ids,interpretations=pairs))
def finish():
    rows=manifest();paired=[];full=[]
    for r in rows:
        eid=r['episode_id'];folder=EPISODES/eid;res=read(folder/'result.json')
        v=read(RESULTS/'native/episodes'/eid/'validation.json')
        res.update(background_preservation_ratio=v['unmasked_plate_fraction'],render_verified=True,projected_frames=v['frames'])
        dump(folder/'result.json',res)
        row=row_for(r,res);full.append(row)
        paired.append(dict(episode_id=eid,family=r['task_family'],physics_pre=int(res['initial']['task_success']),physics_post=int(res['final']['task_success']),strict_pre=int(row['initial_task_success']),strict_post=int(row['final_task_success'])))
    with (RESULTS/'paired.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,list(paired[0]));writer.writeheader();writer.writerows(paired)
    consolidate(full)
if __name__=='__main__':
    import argparse,traceback
    p=argparse.ArgumentParser();p.add_argument('ids',nargs='*');p.add_argument('--workers',type=int,default=2);p.add_argument('--watch',action='store_true');p.add_argument('--matched',action='store_true');p.add_argument('--finish',action='store_true')
    args=p.parse_args()
    if args.matched:matched()
    elif args.finish:finish()
    else:
        t=time.time();allrows=manifest()
        waiting={r['episode_id']:r for r in allrows if r['episode_id']in args.ids or (not args.ids and not (EPISODES/r['episode_id']/'result.json').exists())}
        with ProcessPoolExecutor(args.workers)as pool:
            while waiting:
                batch=[eid for eid in waiting if (RESULTS/'inference/max'/(eid+'.json')).exists()]
                if batch:
                    jobs={eid:pool.submit(process,waiting.pop(eid))for eid in batch}
                    for eid,job in jobs.items():
                        try:job.result()
                        except Exception:print('ERROR',eid,flush=True);traceback.print_exc()
                elif not args.watch:break
                else:time.sleep(3)
        dump(RESULTS/('timing-'+str(int(t))+'.json'),dict(start=t,wall_s=time.time()-t))
