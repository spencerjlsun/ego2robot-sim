"""Recompile archived Max interpretations and candidate repairs, then audit every projection."""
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
    calls = [ledger[cid] for cid in result['call_ids']]
    current = set(result.get('current_call_ids',result['call_ids']))
    parsed = [c for c in calls if c['parsed'] and c['call_id'] in current]
    expected = {'perception',*(f'critic_{i+1}' for i in range(result['repair_rounds']))}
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

def replay_episode(item):
    r,raw=item
    eid=r['episode_id']
    assert eid==raw['id']
    folder=EPISODES/eid
    folder.mkdir(parents=True,exist_ok=True)
    for name in ['initial_spec','proposal_1','proposal_2']:
        if name in raw: dump(folder/(name+'.json'),raw[name])
    dump(folder/'motion.json',raw['meta'])
    old_res=raw
    old_hist=[{'baseline_id':raw['baseline']}]+[dict(patch={'abstain':('proposal_'+str(i)) not in raw}) for i in range(1,raw['rounds']+1)]
    robot = r["primary_embodiment"]
    folder = EPISODES / eid
    clip = ROOT / "corpus" / r["local_path"]
    if hashlib.sha256(clip.read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError(f"checksum mismatch: {eid}")

    meta = read(folder / "motion.json")
    meta.update(
        episode_id=eid,
        task_family=r["task_family"],
        task_label=r["task_label"],
        target_embodiment=robot,
    )


    initial_spec = read(folder / "initial_spec.json")
    timings = []

    t0 = time.monotonic()
    spec = initial_spec
    run = compile_scene(spec, robot, "astra_corrected", meta["resolution"])
    timings.append(time.monotonic() - t0)

    new_hist = [
        dict(
            round=0,
            baseline_id=old_hist[0]["baseline_id"],
            metrics=run[2],
            issues=faults(run[2], REPROJECTION_PX),
            accepted=True,
        )
    ]

    for idx_r in range(1, len(old_hist)):
        prev_entry = old_hist[idx_r]
        patch = prev_entry["patch"]
        entry = dict(round=idx_r, patch=patch, accepted=False)
        if patch.get("abstain") is True or not (folder / f"proposal_{idx_r}.json").exists():
            entry["rejected"] = prev_entry.get("rejected", "abstained")
            new_hist.append(entry)
            continue
        proposal = read(folder / f"proposal_{idx_r}.json")
        started = time.monotonic()
        try:
            candidate = compile_scene(proposal, robot, "astra_corrected", meta["resolution"])
        except (ValueError, RuntimeError) as exc:
            entry["rejected"] = str(exc)
        else:
            entry.update(metrics=candidate[2], issues=faults(candidate[2], REPROJECTION_PX))
            prev_issues = set(new_hist[[a for a in new_hist if a["accepted"]][-1]["round"]]["issues"])
            new_faults = set(entry["issues"]) - prev_issues
            if new_faults:
                entry["rejected"] = "new failed checks: " + ", ".join(sorted(new_faults))
            elif rank(candidate[2], REPROJECTION_PX) < rank(run[2], REPROJECTION_PX):
                spec, run = proposal, candidate
                entry["accepted"] = True
            else:
                entry["rejected"] = "no verifier improvement"
        finally:
            timings.append(time.monotonic() - started)
        new_hist.append(entry)

    scene, commands, metrics, trace = run
    dump(folder / "history.json", new_hist)
    dump(folder / "SelectiveWorldSpec.json", spec)
    dump(folder / "world_spec.json", scene.world)
    dump(folder / "commands.json", commands)
    np.savez_compressed(folder / "trace.npz", time_s=[t for t, _ in trace], qpos=[q for _, q in trace])

    initial_m = new_hist[0]["metrics"]
    result = dict(
        episode_id=eid,
        task_family=meta["task_family"],
        embodiment=robot,
        effort="max",
        baseline_mode="astra_corrected",
        critic_enabled=True,
        call_ids=old_res["call_ids"],
        current_call_ids=old_res.get("current_call_ids", old_res["call_ids"]),
        initial=initial_m,
        final=metrics,
        repair_rounds=len(new_hist) - 1,
        task_success_lift=int(metrics["task_success"]) - int(initial_m["task_success"]),
        remaining_issues=faults(metrics, REPROJECTION_PX),
        predicate=scene.world["task_family"],
        limitations=spec["limitations"],
        omitted_objects=scene.world["unmodeled_objects"],
        render_verified=old_res.get("render_verified", False),
        sim_wall_s=sum(timings),
        simulation_times_s=timings,
        background_preservation_ratio=None,
        source_sha256=r["sha256"],
        adaptation_strategies=[a["adaptation_strategy"] for a in spec["embodiment_adaptations"]],
    )
    dump(folder / "result.json", result)

    return eid

def project(r):
    from sim.embodiments import compose_scene
    folder=EPISODES/r['episode_id']
    result=read(folder/'result.json')
    spec=read(folder/'SelectiveWorldSpec.json')
    scene=compose_scene(result['embodiment'],read(folder/'world_spec.json'))
    with np.load(folder/'trace.npz') as t:
        trace=list(zip(t['time_s'],t['qpos']))
    counts,pixels=preservation(scene,trace,ROOT/'corpus'/r['local_path'],spec,read(folder/'motion.json'))
    result['background_preservation_ratio']=sum(counts)/(len(counts)*pixels)
    result['projected_frames']=len(counts)
    dump(folder/'plate_pixels.json',dict(observed=counts,pixels_per_frame=pixels))
    dump(folder/'result.json',result)
    return row_for(r,result)

def main():
    rows=manifest()
    start=time.monotonic()
    timing=RESULTS/'exp1_timing.json'
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','3'))) as pool:
        if '--project' not in sys.argv:
            with gzip.open(ROOT/'inputs/candidates.jsonl.gz','rt') as f:
                for i,eid in enumerate(pool.map(replay_episode, zip(rows,map(json.loads,f)))):
                    print('Simulation',i+1,eid,round(time.monotonic()-start,3),flush=True)
            dump(timing,dict(compile_s=time.monotonic()-start))
        if '--physics' in sys.argv:return
        t=time.monotonic()
        records=[]
        for i,row in enumerate(pool.map(project,rows)):
            print('Projection',i+1,row['episode_id'],round(time.monotonic()-t,3),flush=True)
            records.append(row)
        consolidate(records)
        dump(timing,dict(**{k:v for k,v in read(timing).items() if k=='compile_s'},projection_s=time.monotonic()-t))
if __name__=='__main__':main()
