"""Six paired policies using frozen responses and a new V8 simulation for every pass.

Run after experiment 1. Use --collect-only and --report-only to schedule the
60 additional passes concurrently with experiment 1.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from agent import scene_compiler as sc
from agent.astra_client import dump
from agent.reflexive_critic import faults
from sim import physics_verifier as pv

RESULTS = ROOT / 'results'
EPISODES = RESULTS / 'exp1_episodes'
RUNS = RESULTS / 'exp4_runs'
INPUTS = Path(__file__).with_name('exp4_inputs.json')

def read(path):
    return json.loads(path.read_text())

def subset():
    with (ROOT / 'corpus' / 'manifest.csv').open(newline='') as f:
        rows = {r['episode_id']: r for r in csv.DictReader(f)}
    inputs = read(INPUTS)
    ids = inputs['episodes']
    assert len(set(ids)) == len(ids) == 30
    assert set(inputs['pilot_matched']) <= set(ids)
    data = [rows[k] for k in ids]
    assert sorted(Counter(r['task_family'] for r in data).values()) == [3,3,4,4,4,4,4,4]
    return data

def ledger_index():
    data = []
    for path in (ROOT / 'ledger' / 'costs.csv', INPUTS.with_name('exp4_costs.csv')):
        with path.open(newline='') as f:
            data.extend(csv.DictReader(f))
    index = {}
    for row in data:
        key = row['call_id']
        assert key not in index
        row = {k: (v or None) for k,v in row.items()}
        row['parsed'] = row['parsed'] == 'True'
        for k in ('total_tokens','cached_input_tokens','uncached_input_tokens','output_tokens','http_status'):
            if row[k] is not None:
                row[k] = int(row[k])
        for k in ('elapsed_s','est_cost_usd'):
            if row[k] is not None:
                row[k] = float(row[k])
        index[key] = row
    return index

def check_calls(calls):
    # Price check uses the ledger's archived tariff per million tokens.
    for c in calls:
        if c['total_tokens'] is not None:
            u,h,o = [c[k] for k in ('uncached_input_tokens','cached_input_tokens','output_tokens')]
            assert u+h+o == c['total_tokens']
            assert math.isclose((8*u+.4*h+40*o)/1e6, c['est_cost_usd'], abs_tol=1e-9)
        if c['parsed']:
            assert c['model'] == c['response_model'] == 'gpt-6.3-astra'
            assert c['http_status'] == 200 and c['total_tokens'] is not None

def replay(item):
    eid,robot = item['episode_id'],item['embodiment']
    out = RUNS / item['effort'] / eid
    spec = item['spec']
    resolution = item['resolution']
    dump(out/'SelectiveWorldSpec.json',spec)
    dump(out/'call_ids.json',item['call_ids'])
    start = time.perf_counter()
    try:
        scene,commands,m,trace = sc.compile_scene(spec,robot,resolution=resolution)
    except (ValueError,RuntimeError) as exc:
        wall = time.perf_counter()-start
        camera = spec['selective_partition']['camera_fit']
        cal = sc.calibration(dict(pos=camera['cam_pos_m'],target=camera['cam_target_m'],
            fovy=camera['fovy_deg'],landmarks=camera['2D_landmarks']),resolution)
        m = dict(task_success=False,compile_error=str(exc),reprojection_err_px=pv.reprojection_error(cal))
        for name in ('world_spec.json','commands.json','trace.npz'):
            (out/name).unlink(missing_ok=True)
    else:
        wall = time.perf_counter()-start
        dump(out/'world_spec.json',scene.world)
        dump(out/'commands.json',commands)
        np.savez_compressed(out/'trace.npz',time_s=[t for t,_ in trace],qpos=[q for _,q in trace])
    detail = {k:v for k,v in item.items() if k!='spec'}
    detail.update(initial=m,final=m,sim_wall_s=wall,simulation_times_s=[wall])
    dump(out/'result.json',detail)
    print(item['effort'],eid,'compile_error' if 'compile_error' in m else 'physics_pass' if m['task_success'] else 'physics_fail',flush=True)
    return wall

def collect(workers):
    start = time.perf_counter()
    inputs = read(INPUTS)['interpretations']
    manifest = {r['episode_id']:r for r in subset()}
    assert [(a['effort'],a['episode_id']) for a in inputs] == [(k,e) for k in ('medium','high') for e in manifest]
    for eid,r in manifest.items():
        clip = ROOT / 'corpus' / r['local_path']
        if clip.exists():
            assert hashlib.sha256(clip.read_bytes()).hexdigest()==r['sha256']
    for a in inputs:
        r = manifest[a['episode_id']]
        assert a['source_sha256']==r['sha256'] and a['embodiment']==r['primary_embodiment']
        assert a['resolution']==[int(r['width']),int(r['height'])]
    with ProcessPoolExecutor(workers) as pool:
        durations = list(pool.map(replay,inputs))
    run = dict(passes=len(durations),workers=workers,wall_s=time.perf_counter()-start,
               simulation_worker_s=sum(durations),new_api_calls=0,new_api_tokens=0,new_api_usd=0,
               inputs_sha256=hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
               scope='Medium and High V8 replay. Max reuses the current experiment 1 run.')
    dump(RESULTS/'exp4_runtime.json',run)

VARIANTS=['Single-Pass Medium (cached)','Single-Pass High (cached)',
          'Single-Pass Max (cached, no critic)',
          'Adaptive Router (Medium -> Max Critic on failure)',
          'Adaptive Router (High -> Max Critic on failure)',
          'Ego2Robot-Agent Full (All-Max + Prompt Cache + Critic)']

def strict(m):
    return 'compile_error' not in m and not faults(m)

def episode(r,index,ledger):
    eid=r['episode_id']
    effort=('medium','high','max')[index%3]
    full=read(EPISODES/eid/'result.json')
    first=full if effort=='max' else read(RUNS/effort/eid/'result.json')
    assert first['source_sha256']==full['source_sha256']==r['sha256']
    assert first['effort']==effort and first['embodiment']==r['primary_embodiment']
    start=first['initial']
    route=index in (3,4) and not strict(start)
    final=full['final'] if route or index==5 else start
    calls=[ledger[k] for k in first['call_ids'] if ledger[k]['stage']=='perception']
    sim=first['simulation_times_s'][0]
    if route or index==5:
        if index==5:
            calls=[]
            sim=0
        calls.extend(ledger[k] for k in full['call_ids'])
        sim+=full['sim_wall_s']
    assert len({c['call_id'] for c in calls})==len(calls)
    assert all(c['episode_id']==eid and c['embodiment']==r['primary_embodiment'] for c in calls)
    assert any(c['parsed'] and c['response_effort']==effort for c in calls)
    def total(k):
        return sum(c[k] for c in calls if c[k] is not None)
    return dict(variant=VARIANTS[index],episode_id=eid,task_family=r['task_family'],
        embodiment=r['primary_embodiment'],source_frames=int(r['frames']),escalated=route,
        initial_strict_pass=int(strict(start)),physics_success=int(final['task_success']),
        strict_pass=int(strict(final)),repair_lift_pp=100*(int(strict(final))-int(strict(start))),
        reprojection_err_px=final['reprojection_err_px'],uncached_tokens=total('uncached_input_tokens'),
        cached_tokens=total('cached_input_tokens'),output_tokens=total('output_tokens'),
        total_tokens=total('total_tokens'),api_wall_s=round(total('elapsed_s'),4),sim_wall_s=sim,
        usd=round(total('est_cost_usd'),9),attempts=len(calls),
        unmetered_attempts=sum(c['total_tokens'] is None for c in calls),
        initial_compile_error=start.get('compile_error',''),call_ids=';'.join(c['call_id'] for c in calls))

def aggregate(rows):
    result=[]
    for v in VARIANTS:
        sample=[r for r in rows if r['variant']==v]
        def total(k):
            return sum(r[k] for r in sample)
        n=len(sample)
        rate=1000*total('usd')/total('source_frames')
        means={'mean_'+k:total(k)/n for k in ('reprojection_err_px','uncached_tokens','cached_tokens',
               'output_tokens','total_tokens','api_wall_s','sim_wall_s')}
        result.append(dict(variant=v,episodes=n,escalations=total('escalated'),
            physics_success_rate=total('physics_success')/n,strict_pass_rate=total('strict_pass')/n,
            repair_lift_pp=total('repair_lift_pp')/n,**means,
            cache_hit_rate=total('cached_tokens')/(total('cached_tokens')+total('uncached_tokens')),
            mean_usd_per_episode=total('usd')/n,usd_per_1k_frames_1x=rate,usd_per_1k_frames_10x=rate/10))
    return result

def report():
    from bench import write
    started = time.perf_counter()
    run = read(RESULTS/'exp4_runtime.json')
    assert run['inputs_sha256'] == hashlib.sha256(INPUTS.read_bytes()).hexdigest()
    ledger = ledger_index()
    cohort = subset()
    rows = [episode(r,i,ledger) for i in range(6) for r in cohort]
    summary = aggregate(rows)
    assert len(rows)==180 and all(r['sim_wall_s']>0 for r in rows)
    write('exp4_per_episode',rows)
    write('exp4_agent_ablation',summary)
    def audit(sample):
        calls = [ledger[k] for k in sorted({k for r in sample for k in r['call_ids'].split(';')})]
        check_calls(calls)
        return dict(attempts=len(calls),parsed=sum(c['parsed'] for c in calls),
            metered_usd=round(sum(c['est_cost_usd'] or 0 for c in calls),9),
            total_tokens=sum(c['total_tokens'] or 0 for c in calls),
            summed_api_s=round(sum(c['elapsed_s'] or 0 for c in calls),4),
            zero_or_unmetered_ids=[c['call_id'] for c in calls if not c['total_tokens']])
    mixed = audit(rows[:60])
    assert mixed['parsed']==60
    unique = audit(rows)
    by_effort = {k:audit(rows[i*30:i*30+30]) for i,k in [(0,'medium'),(1,'high'),(5,'max')]}
    assert sum(r['attempts'] for r in by_effort.values())==unique['attempts']
    failures = []
    for index,variant in enumerate(VARIANTS):
        batch = rows[index*30:index*30+30]
        failures.append(dict(variant=variant,strict_n=sum(r['strict_pass'] for r in batch),
            physics_n=sum(r['physics_success'] for r in batch),
            initial_compile_failures=sum(bool(r['initial_compile_error']) for r in batch),
            escalations=sum(r['escalated'] for r in batch),**audit(batch)))
    dump(RESULTS/'exp4_summary.json',dict(variants=summary,episodes=[r['episode_id'] for r in cohort],
        live_audit=mixed,unique_historical_audit=unique,historical_by_effort=by_effort,
        variant_counts=failures,model='gpt-6.3-astra',pilot_matched=read(INPUTS)['pilot_matched'],
        superseded_unconfirmed_max_attempts=sorted({cid for row in rows for cid in row['call_ids'].split(';')
            if ledger[cid]['requested_effort']=='max' and ledger[cid]['parsed'] and ledger[cid]['response_effort'] is None}),
        accounting='Historical estimates use metered attempts including retries. Elapsed API times include unmetered attempts. '
        'The Medium and High attempts in live_audit are additional to experiment 1. '
        'Max initial uses perception only. Full uses the current experiment 1 replay. Routers add it on strict failure. '
        'The six policies share requests. The unique historical audit deduplicates call IDs. '
        'Cache hit is cached/input tokens. Frame costs use source frame counts. The 10x column models ten reuses. '
        'Lift is strict percentage point change from each initial pass. Compile failures count as failures.'))
    run.update(report_wall_s=time.perf_counter()-started)
    run['total_wall_s'] = run['wall_s']+run['report_wall_s']
    dump(RESULTS/'exp4_runtime.json',run)
    print(json.dumps(dict(historical=unique,replay=run),indent=2))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--collect-only',action='store_true')
    mode.add_argument('--report-only',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    if not args.report_only:
        collect(args.workers)
    if not args.collect_only:
        report()
