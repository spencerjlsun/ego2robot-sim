"""Exp 1. One sequential warm-up, six live workers, atomically committed episodes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
from uuid import uuid4

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent.astra_client import ROOT, LEDGER, MODEL, dump, rebuild_ledger_csv
from agent.pipeline import process_episode
from agent.reflexive_critic import faults
from agent.scene_compiler import REGISTRY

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
    calls = [read(LEDGER/'raw_calls'/(cid+'.json')) for cid in result['call_ids']]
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


def completed(r):
    folder = EPISODES/r['episode_id']
    try:
        result = read(folder/'result.json')
        row = row_for(r,result)
        history = read(folder/'history.json')
        if (len(history)!=result['repair_rounds']+1 or result['initial']!=history[0]['metrics'] or
                result['final']!=[a for a in history if a['accepted']][-1]['metrics']):
            return None
        samples = read(folder/'plate_pixels.json')
        with np.load(folder/'trace.npz') as t:
            if len(t['qpos'])!=len(samples['observed']) or not np.isfinite(t['qpos']).all():
                return None
        for name in ('world_spec','commands','initial_spec','SelectiveWorldSpec','motion'):
            if not read(folder/(name+'.json')):
                return None
        return row
    except (OSError,ValueError,TypeError,KeyError,IndexError):
        return None


def execute(r):
    eid = r['episode_id']
    if hashlib.sha256((ROOT/'corpus'/r['local_path']).read_bytes()).hexdigest()!=r['sha256']:
        raise ValueError('clip checksum mismatch')
    row = completed(r)
    if row is None:
        result = process_episode(r,effort='max',enable_critic=True,max_repairs=2,
                                 benchmark=True,out_dir=EPISODES)
        row = row_for(r,result)
    print('Verified',eid,row['final_task_success'],row['failure_mode'],flush=True)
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
    attempts = [read(LEDGER/'raw_calls'/(cid+'.json')) for cid in ids]
    selected = [a for a in attempts if a['parsed'] and a['response_effort']=='max'
                and a['response_model']==MODEL and a['total_tokens'] is not None]
    summary = dict(model=MODEL,effort='max',overall=totals(rows),
        accounting=dict(attempts=len(ids),metered_attempts=sum(c['total_tokens'] is not None for c in attempts),
            unmetered_call_ids=[c['call_id'] for c in attempts if c['total_tokens'] is None],
            verified_responses=len(selected),verified_responses_with_cache_hits=sum(
                c['cached_input_tokens']>0 for c in selected),
            verified_response_cached_tokens=sum(c['cached_input_tokens'] for c in selected),
            cost_scope='All linked metered attempts, including retries. Unreported charges are unknown.'),
        physics_predicate_only={stage:sum(v[stage]['task_success'] for v in results)
                                for stage in ('initial','final')},
        failure_modes=dict(Counter(r['failure_mode'] for r in rows if r['failure_mode'])),
        no_obstacle_episodes=sum(r['obstacle_clearance_m']==math.inf for r in rows),
        success_rule='MuJoCo predicate and all critic checks, including reprojection <=40 px.',
        obstacle_clearance_m='Positive infinity for empty obstacle set. Raw JSON retains null.',
        prompt_cache_hit_rate='Cached input tokens divided by all input tokens.',
        background_preservation_ratio='Mean visible observed plate fraction over every trace frame, excluding inpainting.',
        api_wall_s='Sum of recorded request durations including retries, excluding backoff.',
        sim_wall_s='Wall time compiling and simulating initial and proposed rollouts.')
    for key in ('task_family','embodiment','source_dataset'):
        summary['by_'+key] = {v:totals([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
    dump(RESULTS/'exp1_summary.json',summary)
    print(summary['overall'],flush=True)


def main():
    cv2.setNumThreads(1)
    rows = manifest()
    # Prime a cold batch with the first pending episode. Already committed
    # results can be validated without any API requests.
    done = {}
    pending = []
    for r in rows:
        value = completed(r)
        if value:
            done[r['episode_id']] = value
        else:
            pending.append(r)
    failures = {}
    def progress():
        dump(RESULTS/'exp1_progress.json',dict(completed=list(done),errors=failures))
    progress()
    if pending:
        first = pending.pop(0)
        done[first['episode_id']] = execute(first)
        progress()
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {}
        while pending or jobs:
            while pending and len(jobs)<6 and not (RESULTS/'.pause').exists():
                row = pending.pop(0)
                jobs[pool.submit(execute,row)] = row['episode_id']
            if not jobs:
                raise SystemExit('Paused after draining active requests')
            for job in wait(jobs,return_when=FIRST_COMPLETED).done:
                eid = jobs.pop(job)
                try:
                    done[eid] = job.result()
                except Exception as exc:
                    failures[eid] = type(exc).__name__
                    print('Incomplete',eid,type(exc).__name__,flush=True)
                progress()
    rebuild_ledger_csv()
    if failures:
        raise SystemExit('Incomplete episodes. Resume after correcting errors.')
    ordered = [done[r['episode_id']] for r in rows]
    consolidate(ordered)
    from showcase import showcase
    showcase(ordered)
    from verify_exp1 import verify_all
    verify_all()


if __name__=='__main__':
    EPISODES.mkdir(parents=True,exist_ok=True)
    with (RESULTS/'.exp1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
