"""Read-only audit. Fail on missing trials, unverifiable costs or broken physics data."""
from bench import *
import cv2, math, hashlib, json
from collections import Counter,defaultdict
import run_exp2_cross_embodiment as cross
import run_exp3_correction as correction
import run_exp4_agent_ablation as agent
import run_exp5_robustness_policy as stress
import policy
from agent.astra_client import records,LEDGER,MODEL

def csv_rows(path):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert rows and all(None not in r and None not in r.values() for r in rows),path
    return rows

def table(name,count=None):
    rows=csv_rows(RESULTS/(name+'.csv'))
    assert count is None or len(rows)==count,(name,len(rows))
    for r in rows:
        assert not any(v.lower().strip() in ('nan','-nan','+nan') for v in r.values()),r
    return rows

def finite(obj):
    if isinstance(obj,list):
        for v in obj: finite(v)
    elif isinstance(obj,dict):
        for v in obj.values(): finite(v)
    elif isinstance(obj,float):
        assert math.isfinite(obj)

def summary(n):
    obj=read(RESULTS/f'exp{n}_summary.json')
    finite(obj)
    return obj

def nums(r,keys):
    for k in keys.split():
        assert math.isfinite(float(r[k])),(k,r)

def same(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10),(a,b)

def match(rows,expected):
    assert len(rows)==len(expected)
    for row,ref in zip(rows,expected):
        assert row.keys()==ref.keys()
        for key,value in ref.items():
            if isinstance(value,(float,np.floating)):
                same(row[key],value)
            else:
                assert row[key]==str(value),(key,row[key],value)

def exp2():
    rows=table('exp2_cross_embodiment',88)
    supplement=table('exp2_cap_supplement',4)
    assert [r['target_embodiment'] for r in supplement]==cross.A
    assert [(r['group'],r['episode_id'],r['target_embodiment']) for r in rows]==cross.jobs()
    assert len({r['episode_id'] for r in rows})==24 and len({r['task_family'] for r in rows})==8
    assert {r['task_success'] for r in rows}=={'False','True'}
    for r in rows+supplement:
        eid=r['episode_id']
        if r['group']=='supplement':
            assert source(eid,'world_spec')['task_family']=='cap'
            nums(r,'rotation_deg')
        else:
            assert source(eid,'result')['final']['task_success'] is True
        assert r['task_family']==ROWS[eid]['task_family']
        assert r['compiled_ok']=='True' and r['task_success'] in ('True','False')
        nums(r,'ik_success_rate max_ik_err_m continuous_contact_rate peak_jerk_m_s3 self_collision_count workspace_violation_count sim_wall_s')
        for k in cross.FIELDS+['sim_wall_s','compiled_ok']:
            r[k]=r[k]=='True' if k in ('compiled_ok','task_success') else float(r[k])
        assert r['sim_wall_s']>0 and 0<=r['ik_success_rate']<=1 and 0<=r['continuous_contact_rate']<=1
        assert math.isfinite(r['obstacle_clearance_m'])==bool(source(eid,'world_spec')['obstacles'])
    info=summary(2)
    assert info['groups']==cross.aggregate(rows)
    expected={(e,r) for e,robots in cross.STILLS.items() for r in robots}
    assert {(f['episode_id'],f['robot']) for f in info['stills']}==expected
    names=set()
    for e,r in expected:
        for view in ['ego','wide']:
            p=cross.PNG/f'{e}__{r}__{view}.png'
            img=cv2.imread(str(p))
            assert img is not None and min(img.shape[:2])>=900 and img.std()>8,p
            assert cv2.Laplacian(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()>1,p
            names.add(p)
    assert names==set(cross.PNG.glob('*.png'))
    assert len({hashlib.sha256(p.read_bytes()).digest() for p in names})==len(names)
    print('Exp 2 passed',len(rows),'pairs,',len(names),'stills and 4 supplemental cap trials')

def exp3():
    rows=table('exp3_correction',21)
    required=dict(insertion='insertion_depth_mm engaged_depth_mm final_pin_offset_mm peak_rim_load_N',
        cap='rotation_deg wrist_reset_count continuous_contact_pct',drawer='opening_m peak_off_axis_load_N',
        oven_door='opening_deg peak_off_axis_load_N',board_wipe='surface_coverage_fraction max_normal_tilt_error_deg',
        bore_polish='surface_coverage_fraction max_normal_tilt_error_deg',
        mobile_tray='max_tray_tilt_deg min_obstacle_clearance_m bilateral_support_fraction base_stop_error_m')
    dense=dict(insertion='insertion_depth_mm rim_load_N',cap='rotation_deg',
               mobile_tray='base_speed_m_s tray_tilt_deg obstacle_clearance_m')
    traces=defaultdict(list)
    for t in table('exp3_traces'):
        nums(t,'time_s '+dense[t['mechanism']])
        traces[t['mechanism'],t['variant']].append(t)
    assert len(traces)==9
    assert [(r['mechanism'],r['variant']) for r in rows]==correction.jobs()
    assert {r['task_success'] for r in rows}=={'True','False'}
    for r in rows:
        c,v=r['mechanism'],r['variant']
        assert r['episode_id']==correction.CASES[c][0]
        nums(r,'hz steps ik_success_rate peak_jerk_m_s3 continuous_contact_rate '+required[c])
        hz=float(r['hz'])
        assert (800 if c=='insertion' else 500)<=hz<=960
        if c in dense:
            seq=traces[c,v]
            assert len(seq)==int(r['steps'])
            assert all(t['episode_id']==r['episode_id'] and t['embodiment']==r['embodiment'] for t in seq)
            assert np.allclose([float(t['time_s']) for t in seq],np.arange(len(seq))/hz,atol=1e-10,rtol=0)
            def series(k): return [float(t[k]) for t in seq]
            assert np.ptp(series(dense[c].split()[0]))>1e-6
            if c=='insertion': same(max(series('rim_load_N')),r['peak_rim_load_N'])
            if c=='mobile_tray':
                same(min(series('obstacle_clearance_m')),r['min_obstacle_clearance_m'])
                same(max(series('tray_tilt_deg')),r['max_tray_tilt_deg'])
    print('Exp 3 passed',len(rows),'trials and',sum(map(len,traces.values())),'native-rate samples')

def exp4():
    raw=records()
    ledger=csv_rows(LEDGER/'costs_v7.csv')
    assert len(raw)==len(ledger)
    for call,out in zip(raw,ledger):
        assert out=={k:'' if v is None else str(v) for k,v in call.items()},call['call_id']
    index={c['call_id']:c for c in raw}
    assert len(index)==len(raw)
    cohort=agent.subset()
    assert set(Counter(r['task_family'] for r in cohort).values())=={3,4}
    assert {e for _,_,e in agent.COHORT}<={r['episode_id'] for r in cohort}
    episodes=table('exp4_per_episode',180)
    expected=[agent.episode(r,i,index) for i in range(6) for r in cohort]
    match(episodes,expected)
    # Exp 1 bills historical retries in call_ids but identifies the pass
    # that produced the evaluated output separately in current_call_ids.
    selected=set()
    for r in cohort:
        full=source(r['episode_id'],'result')
        ids=set(full.get('current_call_ids',full['call_ids']))
        assert ids<=set(full['call_ids'])
        stages={index[k]['stage'] for k in ids if index[k]['parsed']}
        assert stages=={'perception',*(f'critic_{i+1}' for i in range(full['repair_rounds']))}
        selected.update(ids)
    used=set()
    for row in episodes:
        calls=[index[cid] for cid in row['call_ids'].split(';')]
        for c in calls:
            used.add(c['call_id'])
            assert c['model']==MODEL and c['episode_id']==row['episode_id']
            if c['parsed']:
                assert c['response_model']==MODEL
                if c['requested_effort']=='max' and c['call_id'] not in selected:
                    assert c['response_effort'] in (None,'max')
                    assert any(index[k]['parsed'] and index[k]['episode_id']==c['episode_id']
                        and index[k]['stage']==c['stage'] and index[k]['response_effort']=='max'
                        and index[k]['start']>c['start'] for k in selected)
                else:
                    assert c['response_effort']==c['requested_effort']
                assert c['http_status']==200 and c['total_tokens'] is not None
            if c['total_tokens'] is not None:
                u,h,o=(c[k] for k in ['uncached_input_tokens','cached_input_tokens','output_tokens'])
                assert u+h+o==c['total_tokens']
                same(c['est_cost_usd'],(8*u+.4*h+40*o)/1e6)
        same(row['usd'],sum(c['est_cost_usd'] or 0 for c in calls))
        same(row['api_wall_s'],sum(c['elapsed_s'] or 0 for c in calls))
        assert float(row['sim_wall_s'])>0
    for effort in ('medium','high'):
        trial=[c for c in raw if c['requested_effort']==effort and c['episode_id'] in {r['episode_id'] for r in cohort}]
        assert all(c['call_id'] in used and c['end'] for c in trial)
        assert {c['episode_id'] for c in trial if c['parsed']}=={r['episode_id'] for r in cohort}
    summaries=agent.aggregate(expected)
    match(table('exp4_agent_ablation',6),summaries)
    audit=summary(4)['live_audit']
    fresh={cid for cid in used if index[cid]['requested_effort'] in ('medium','high')}
    assert len(fresh)==audit['attempts'] and audit['parsed']==60
    same(audit['metered_usd'],sum(index[cid]['est_cost_usd'] or 0 for cid in fresh))
    assert audit['total_tokens']==sum(index[cid]['total_tokens'] or 0 for cid in fresh)
    assert summaries==summary(4)['variants']
    assert len({s['mean_usd_per_episode'] for s in summaries})>=3
    assert len({s['strict_pass_rate'] for s in summaries})>=2
    print('Exp 4 passed',len(used),'unique attempts reconciled against',len(raw),'ledger entries')

def exp5():
    info=summary(5)
    robust=table('exp5_robustness',8)
    match(robust,info['robustness'])
    samples=defaultdict(list)
    for eid in stress.STRESS:
        data=read(stress.CACHE/'stress'/(eid+'.json'))
        finite(data)
        assert len(data)==30 and source(eid,'result')['final']['task_success']
        assert len({r['mass_scale'] for r in data})==30
        for r in data:
            assert .8<=r['mass_scale']<=1.2 and .65<=r['friction_scale']<=1.4
            assert r['offsets_m'] and max(abs(v) for a in r['offsets_m'].values() for v in a)<=.01
        samples[ROWS[eid]['primary_embodiment']].extend(data)
    assert set(samples)==set(sc.REGISTRY)
    for row in robust:
        data=samples[row['embodiment']]
        assert len(data)==int(row['draws'])==90
        same(row['pass_rate_pct'],100*np.mean([r['task_success'] for r in data]))
        same(row['mean_contact_continuity'],np.mean([r['continuous_contact_rate'] for r in data]))
        assert json.loads(row['failure_modes'])==Counter(stress.failure(r) for r in data if not r['task_success'])
    rows=table('exp5_policy',20)
    match(rows,info['policy'])
    assert len({r['mean_success_rate'] for r in rows})>2
    assert {(r['episode_id'],r['regime']) for r in rows}=={(e,r) for e in policy.TASKS for r in policy.REGIMES}
    for eid in policy.TASKS:
        folder=policy.CACHE/eid
        training=read(folder/'training.json')
        finite(training)
        accepted=[d for d in training if d['accepted']]
        assert len(accepted)==27 and all(d['metrics']['task_success'] for d in accepted[1:])
        assert len({d['seed'] for d in accepted[2:]})==25
        assert all(d['seed']<50000 for d in accepted[2:])
        with np.load(folder/'demonstrations.npz') as demos:
            assert all(a.shape[0]==27 and np.isfinite(a).all() for a in demos.values())
        data=[]
        for i in range(50):
            batch=read(folder/f'test_{i:02}.json')
            finite(batch)
            assert all(m['test_seed']==50000+i and m['steps']>0 for m in batch)
            assert len(batch)==12 and {(m['regime'],m['seed']) for m in batch}=={(k,s) for k in range(4) for s in policy.SEEDS}
            data.extend(batch)
        for row in [r for r in rows if r['episode_id']==eid]:
            k=policy.REGIMES.index(row['regime'])
            subset=[m for m in data if m['regime']==k]
            assert int(row['training_episodes_count'])==policy.COUNTS[k]
            assert int(row['rollouts'])==len(subset)==150
            rates=[]
            for j,seed in enumerate(policy.SEEDS):
                with np.load(folder/f'model_{k}_{j}.npz') as model:
                    assert len(model.files)==10 and all(np.isfinite(a).all() for a in model.values())
                rates.append(np.mean([m['task_success'] for m in subset if m['seed']==seed]))
            same(row['mean_success_rate'],np.mean(rates))
            same(row['std_across_seeds'],np.std(rates))
            same(row['ik_feasibility'],np.mean([m['ik_success_rate'] for m in subset]))
            same(row['mean_final_error'],np.mean([m['final_error_m'] for m in subset]))
    print('Exp 5 passed 720 perturbations, 60 models and 3000 closed-loop rollouts')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable audit assertions')
    exp2()
    exp3()
    exp4()
    exp5()
