"""Paired replay of the max pipeline and fresh medium/high single passes."""
from run_exp1_scale import (manifest, EPISODES, RESULTS, read, dump,
                            rebuild_ledger_csv, faults, ThreadPoolExecutor, LEDGER)
from agent.cohort import COHORT
import fcntl, time
import numpy as np
from agent.pipeline import prepare, perceive, compile_scene
from bench import sc, pv, write
from agent.astra_client import records

RUNS = RESULTS/'exp4_runs'
def subset():
    pilot = {t[-1] for t in COHORT}
    rows = manifest()
    selected = []
    for family in sorted({r['task_family'] for r in rows}):
        fam = [r for r in rows if r['task_family']==family]
        chosen = [r for r in fam if r['episode_id'] in pilot]
        for kind in ('lift','hard','easy','repair','any'):
            for r in fam:
                if r in chosen:
                    continue
                d=read(EPISODES/r['episode_id']/'result.json')
                if dict(lift=bool(faults(d['initial']) and not faults(d['final'])),
                        hard=bool(faults(d['final'])),easy=not d['repair_rounds'],
                        repair=d['repair_rounds'],any=True)[kind]:
                    chosen.append(r)
                    break
        selected.extend(chosen[:3 if family in ('internet_wild','mobile_nav_manip') else 4])
    assert len(selected)==30
    return selected

def live(job):
    r,effort=job
    folder=RUNS/effort
    path=folder/r['episode_id']/'result.json'
    if path.exists():
        existing=read(path)
        assert existing['source_sha256']==r['sha256'] and existing['effort']==effort
        return
    robot=r['primary_embodiment']
    meta,out,_=prepare(r,robot,folder)
    previous=out/'call_ids.json'
    ids=read(previous) if previous.exists() else []
    # Recover attempts committed before a crash could flush the episode ID list.
    ids.extend(c['call_id'] for c in records() if c['episode_id']==r['episode_id']
               and c['requested_effort']==effort and c['stage']=='perception')
    try:
        spec=perceive(meta,out/'strip.jpg',effort,ids)
    finally:
        ids=list(dict.fromkeys(ids))
        dump(previous,ids)
        rebuild_ledger_csv()
    dump(out/'SelectiveWorldSpec.json',spec)
    start=time.monotonic()
    try:
        scene,commands,m,trace=compile_scene(spec,robot,resolution=meta['resolution'])
    except (ValueError,RuntimeError) as exc:
        wall=time.monotonic()-start
        camera=spec['selective_partition']['camera_fit']
        cal=sc.calibration(dict(pos=camera['cam_pos_m'],target=camera['cam_target_m'],
             fovy=camera['fovy_deg'],landmarks=camera['2D_landmarks']),meta['resolution'])
        m=dict(task_success=False,compile_error=str(exc),reprojection_err_px=pv.reprojection_error(cal))
    else:
        wall=time.monotonic()-start
        dump(out/'world_spec.json',scene.world)
        dump(out/'commands.json',commands)
        np.savez_compressed(out/'trace.npz',time_s=[t for t,_ in trace],qpos=[q for _,q in trace])
    dump(path,dict(episode_id=r['episode_id'],effort=effort,source_sha256=r['sha256'],
        embodiment=robot,call_ids=ids,initial=m,final=m,sim_wall_s=wall,simulation_times_s=[wall]))

def collect():
    jobs=[(r,e) for e in ('medium','high') for r in subset()]
    live(jobs[0])
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(live,job) for job in jobs[1:]]
        for future in futures:
            future.result()
    rebuild_ledger_csv()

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
    ledger={c['call_id']:c for c in rebuild_ledger_csv()}
    rows=[episode(r,i,ledger) for i in range(6) for r in subset()]
    summary=aggregate(rows)
    write('exp4_per_episode',rows)
    write('exp4_agent_ablation',summary)
    live_ids={k for r in rows[:60] for k in r['call_ids'].split(';')}
    live_calls=[ledger[k] for k in sorted(live_ids)]
    live_audit=dict(attempts=len(live_ids),parsed=sum(c['parsed'] for c in live_calls),
        metered_usd=round(sum(c['est_cost_usd'] or 0 for c in live_calls),9),
        total_tokens=sum(c['total_tokens'] or 0 for c in live_calls),
        zero_or_unmetered_ids=[c['call_id'] for c in live_calls if not c['total_tokens']])
    dump(RESULTS/'exp4_summary.json',dict(variants=summary,episodes=[r['episode_id'] for r in subset()],
        live_audit=live_audit,
        superseded_unconfirmed_max_attempts=sorted({cid for row in rows for cid in row['call_ids'].split(';')
            if ledger[cid]['requested_effort']=='max' and ledger[cid]['parsed'] and ledger[cid]['response_effort'] is None}),
        pilot_matched=[e for _,_,e in COHORT],model='gpt-6.3-astra',
        accounting='Metered attempts including retries, elapsed time includes unmetered attempts. '
        'Max initial uses perception only. Full uses the saved Exp 1 pipeline. Routers add it on strict failure. '
        'Cache hit is cached/input tokens. Frame costs normalize ledger USD by manifest frames at 1x and 10x reuse. '
        'Lift is strict percentage point change vs the first pass of that variant. Compile failures count as failures.'))

if __name__=='__main__':
    RUNS.mkdir(exist_ok=True)
    with (RUNS/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            collect()
        finally:
            rebuild_ledger_csv()
        report()
