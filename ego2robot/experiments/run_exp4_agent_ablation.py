"""Compare six paired policies on the current run's requests and simulations.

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
from datetime import datetime,timezone
from pathlib import Path
from paired_evidence import physics_hashes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from agent import scene_compiler as sc
from agent.astra_client import MODEL, dump
from agent.reflexive_critic import faults
from sim import physics_verifier as pv

RESULTS = ROOT / 'results'
EPISODES = RESULTS / 'exp1_episodes'
RUNS = RESULTS / 'exp4_runs'
INPUTS = ROOT/'inputs'/'exp4_inputs.json'
MATCHED = ROOT/'inputs'/'matched.json'
LEDGER = ROOT/'ledger'/'costs.csv'

def read(path):
    return json.loads(path.read_text())

def subset():
    with (ROOT / 'corpus' / 'manifest.csv').open(newline='') as f:
        rows = {r['episode_id']: r for r in csv.DictReader(f)}
    ids = read(MATCHED)['exp4']
    assert len(set(ids)) == len(ids) == 30
    data = [rows[k] for k in ids]
    assert sorted(Counter(r['task_family'] for r in data).values()) == [3,3,4,4,4,4,4,4]
    return data

def ledger_index():
    with LEDGER.open(newline='') as f:
        data = list(csv.DictReader(f))
    index = {}
    for row in data:
        key = row['call_id']
        assert key not in index
        row = {k: (v or None) for k,v in row.items()}
        row['parsed'] = (row['parsed'] or '').lower() == 'true'
        for k in ('total_tokens','cached_input_tokens','uncached_input_tokens','output_tokens','http_status'):
            if row[k] is not None:
                row[k] = int(row[k])
        for k in ('elapsed_s','est_cost_usd'):
            if row[k] is not None:
                row[k] = float(row[k])
        index[key] = row
    return index

def check_calls(calls):
    # Match the per-million rates in agent.astra_client before aggregating.
    for c in calls:
        if c['total_tokens'] is not None:
            u,h,o = [c[k] for k in ('uncached_input_tokens','cached_input_tokens','output_tokens')]
            assert u+h+o == c['total_tokens']
            assert math.isclose((8*u+.4*h+40*o)/1e6, c['est_cost_usd'], abs_tol=1e-9)
        if c['parsed']:
            assert c['model']==MODEL and (c['response_model']==MODEL or c['response_model'].startswith(MODEL+'-'))
            assert c['requested_effort']==c['response_effort']
            assert c['http_status'] == 200 and c['total_tokens'] is not None

def attempts(row,effort,ledger):
    """Retain every attempt, including a previous interrupted worker's requests."""
    stage = 'registration' if effort=='max' else 'matched'
    calls = [c for c in ledger.values() if c['episode_id']==row['episode_id']
             and c['requested_effort']==effort and c['stage']==stage]
    keys = {c['call_id'] for c in calls}
    assert set(row['call_ids'])<=keys
    assert any(c['parsed'] and c['call_id'] in row['call_ids'] for c in calls)
    assert all(c['embodiment']==row['embodiment'] for c in calls)
    check_calls(calls)
    return calls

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
    started = datetime.now(timezone.utc).isoformat()
    hashes = physics_hashes()
    block = read(INPUTS)
    manifest = {r['episode_id']:r for r in subset()}
    assert len(block['episodes'])==30 and set(block['episodes'])==set(manifest)
    by_id = {(a['effort'],a['episode_id']):a for a in block['interpretations']}
    inputs = [by_id[(k,e)] for k in ('medium','high') for e in manifest]
    assert len(by_id)==len(block['interpretations'])==len(inputs)==60
    calls = [cid for a in inputs for cid in a['call_ids']]
    assert len(calls)==len(set(calls))
    for eid,r in manifest.items():
        clip = ROOT / 'corpus' / r['local_path']
        assert hashlib.sha256(clip.read_bytes()).hexdigest()==r['sha256']
    ledger = ledger_index()
    for a in inputs:
        r = manifest[a['episode_id']]
        assert a['source_sha256']==r['sha256'] and a['embodiment']==r['primary_embodiment']
        assert a['resolution']==[int(r['width']),int(r['height'])]
        attempts(a,a['effort'],ledger)
    with ProcessPoolExecutor(workers) as pool:
        durations = list(pool.map(replay,inputs))
    assert hashes==physics_hashes(), 'Compiler changed during paired simulation'
    run = dict(passes=len(durations),workers=workers,wall_s=time.perf_counter()-start,
               simulation_worker_s=sum(durations),local_api_calls=0,
               start_utc=started,end_utc=datetime.now(timezone.utc).isoformat(),physics_sha256=hashes,
               inputs_sha256=hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
               scope='Local Medium and High simulation. Max uses experiment 1. Request usage is in exp4_summary.json.')
    dump(RESULTS/'exp4_runtime.json',run)

VARIANTS=['Single-Pass Medium','Single-Pass High',
          'Single-Pass Max (no critic)',
          'Adaptive Router (Medium to Max + local repair)',
          'Adaptive Router (High to Max + local repair)',
          'Ego2Robot-Agent Full (Max + local repair)']

def strict(m):
    return 'compile_error' not in m and not faults(m)

def mobile_readback():
    """Compare the compiled mobile work surfaces and commands to the stored rollouts."""
    checked=[]
    for item in read(INPUTS)['interpretations']:
        robot=item['embodiment']
        if robot!='mobile_panda':
            continue
        path=RUNS/item['effort']/item['episode_id']
        if 'compile_error' in read(path/'result.json')['initial']:
            continue
        spec=item['spec']
        world=sc.make_world(spec,robot,item['resolution'])
        scene=sc.compose_scene(robot,world)
        cmds=sc.motion_plan(scene,spec['plan'])
        for name,value in [('world_spec',scene.world),('commands',cmds)]:
            reconstructed=json.loads(json.dumps(value,allow_nan=False,default=lambda t:t.tolist()))
            assert reconstructed==read(path/(name+'.json')), 'Changed mobile setup. Rerun --collect-only.'
        checked.append(item['effort']+'/'+item['episode_id'])
    return checked

def episode(r,index,ledger):
    eid=r['episode_id']
    effort=('medium','high','max')[index%3]
    full=read(EPISODES/eid/'result.json')
    first=full if effort=='max' else read(RUNS/effort/eid/'result.json')
    assert first['source_sha256']==full['source_sha256']==r['sha256']
    assert first['effort']==effort and first['embodiment']==r['primary_embodiment']
    assert full['effort']=='max' and full['episode_id']==first['episode_id']==eid
    start=first['initial']
    route=index in (3,4) and not strict(start)
    final=full['final'] if route or index==5 else start
    calls=attempts(first,effort,ledger)
    sim=first['simulation_times_s'][0]
    if route or index==5:
        if index==5:
            calls=[]
            sim=0
        calls.extend(attempts(full,'max',ledger))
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
    import exp4_pairs
    started = time.perf_counter()
    run = read(RESULTS/'exp4_runtime.json')
    assert run['inputs_sha256'] == hashlib.sha256(INPUTS.read_bytes()).hexdigest()
    run.update(mobile_readback=mobile_readback(),checked_physics_sha256=physics_hashes())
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
        spans=sorted((datetime.fromisoformat(c['start']),datetime.fromisoformat(c['end']))
                     for c in calls if c['start'] and c['end'])
        union=0.
        end=spans[0][0]
        for start,stop in spans:
            union+=max(0,(stop-max(start,end)).total_seconds())
            end=max(stop,end)
        return dict(attempts=len(calls),parsed=sum(c['parsed'] for c in calls),
            api_active_s=round(union,4),api_elapsed_span_s=round((end-spans[0][0]).total_seconds(),4),
            metered_usd=round(sum(c['est_cost_usd'] or 0 for c in calls),9),
            total_tokens=sum(c['total_tokens'] or 0 for c in calls),
            summed_api_s=round(sum(c['elapsed_s'] or 0 for c in calls),4),
            zero_or_unmetered_ids=[c['call_id'] for c in calls if not c['total_tokens']])
    mixed = audit(rows[:60])
    assert mixed['parsed']>=60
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
        live_audit=mixed,unique_audit=unique,by_effort=by_effort,
        variant_counts=failures,model=MODEL,
        accounting='Cost estimates use metered attempts including retries. Elapsed API times include unmetered attempts. '
        'The Medium and High attempts in live_audit are additional to experiment 1. '
        'Max initial and Full use the same Max registration. Visual reviews are independent of the policy comparison. '
        'Full adds experiment 1 local repair. Routers add Full on strict failure. '
        'The six policies share requests. The unique audit deduplicates call IDs. '
        'api_active_s merges overlapping request intervals. api_elapsed_span_s also counts gaps. '
        'Cache hit is cached/input tokens. Frame costs use source frame counts. The 10x column models ten reuses. '
        'Lift is strict percentage point change from each initial pass. Compile failures count as failures.'))
    exp4_pairs.build()
    run.update(report_wall_s=time.perf_counter()-started,new_api_calls=mixed['attempts'],
               new_api_tokens=mixed['total_tokens'],new_api_usd=mixed['metered_usd'],
               summed_api_s=mixed['summed_api_s'])
    run['total_wall_s'] = run['wall_s']+run['report_wall_s']
    dump(RESULTS/'exp4_runtime.json',run)
    print(json.dumps(dict(unique=unique,additional=mixed,replay=run),indent=2))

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
