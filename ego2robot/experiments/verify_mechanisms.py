"""Recompute Exp 3 and 5 aggregates, paired controls and raw-file integrity."""
from bench import *
import argparse
import hashlib
import json
import math
from collections import Counter,defaultdict
import run_exp3_correction as correction
import run_exp5_robustness_policy as stress
import policy
import run_native_sensitivity as native
from trial_io import digest,motion_valid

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

def exp3():
    rows=table('exp3_correction',21)
    required=dict(insertion='insertion_depth_mm engaged_depth_mm final_pin_offset_mm peak_rim_load_N',
        cap='rotation_deg wrist_reset_count continuous_contact_pct',drawer='opening_m peak_off_axis_load_N',
        oven_door='opening_deg peak_off_axis_load_N',board_wipe='surface_coverage_fraction max_normal_tilt_error_deg',
        bore_polish='surface_coverage_fraction max_normal_tilt_error_deg',
        mobile_tray='max_tray_tilt_deg bilateral_support_fraction base_stop_error_m')
    dense=dict(insertion='insertion_depth_mm rim_load_N',cap='rotation_deg',
               mobile_tray='base_speed_m_s tray_tilt_deg')
    traces=defaultdict(list)
    for t in table('exp3_traces'):
        nums(t,'time_s '+dense[t['mechanism']])
        traces[t['mechanism'],t['variant']].append(t)
    assert len(traces)==9
    assert [(r['mechanism'],r['variant']) for r in rows]==correction.jobs()
    assert {r['task_success'] for r in rows}<={'True','False'}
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
            if c=='insertion': same(max(series('rim_load_N')),r['peak_rim_load_N'])
            if c=='mobile_tray':
                if int(r['registered_obstacles']):
                    same(min(series('obstacle_clearance_m')),r['min_obstacle_clearance_m'])
                else:
                    assert r['min_obstacle_clearance_m']=='' and all(t['obstacle_clearance_m']=='' for t in seq)
                same(max(series('tray_tilt_deg')),r['max_tray_tilt_deg'])
    print('Exp 3 passed',len(rows),'trials and',sum(map(len,traces.values())),'native-rate samples')

def exp5():
    info=summary(5)
    robust=table('exp5_robustness',8)
    match(robust,info['robustness'])
    samples=defaultdict(list)
    for eid in stress.STRESS:
        data=read(stress.CACHE/'stress'/(eid+'.json'))
        finite(data)
        assert len(data)==30
        gate=read(stress.CACHE/'parity'/(eid+'.json'))
        assert gate['input_sha256']==digest(eid)
        if gate['backend']=='native':
            assert gate['exact_trace'] and gate['metric_parity'] and gate['first_perturbation_matched']
        assert all(x['nominal_pass']==bool(source(eid,'result')['final']['task_success']) for x in data)
        assert all(x['motion_valid_success']==motion_valid(x) for x in data)
        assert len({r['mass_scale'] for r in data})==30
        for r in data:
            assert .8<=r['mass_scale']<=1.2 and .65<=r['friction_scale']<=1.4
            assert r['offsets_m'] and max(abs(v) for a in r['offsets_m'].values() for v in a)<=.01
        samples[ROWS[eid]['primary_embodiment']].extend(data)
    assert set(samples)==set(sc.REGISTRY)
    for row in robust:
        data=samples[row['embodiment']]
        assert len(data)==int(row['draws'])==90
        same(row['motion_valid_rate_pct'],100*np.mean([motion_valid(r) for r in data]))
        same(row['pass_rate_pct'],100*np.mean([r['task_success'] for r in data]))
        same(row['mean_contact_continuity'],np.mean([r['continuous_contact_rate'] for r in data]))
        assert json.loads(row['failure_modes'])==Counter(stress.failure(r) for r in data if not r['task_success'])
    rows=table('exp5_policy',20)
    match(rows,info['policy'])
    assert {(r['episode_id'],r['regime']) for r in rows}=={(e,r) for e in policy.TASKS for r in policy.REGIMES}
    for eid in policy.TASKS:
        folder=policy.CACHE/eid
        gate=read(folder/'backend.json')
        assert gate['input_sha256']==digest(eid)
        if gate['backend']=='native':
            assert gate['metric_parity'] and gate['exact_trace']
            paired=read(folder/'held_out_parity.json')
            assert paired['metric_parity'] and paired['max_qpos_delta']<=1.e-10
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
            assert all(m['motion_valid_success']==motion_valid(m) for m in subset)
            same(row['motion_valid_rate'],np.mean([motion_valid(m) for m in subset]))
            same(row['mean_success_rate'],np.mean(rates))
            same(row['std_across_seeds'],np.std(rates))
            same(row['ik_feasibility'],np.mean([m['ik_success_rate'] for m in subset]))
            same(row['mean_final_error'],np.mean([m['final_error_m'] for m in subset]))
    print('Exp 5 passed 720 perturbations, 60 models and 3000 closed-loop rollouts')


def correction_evidence():
    """Check every physics-sample trace and source reset against its row."""
    metadata=summary(3)
    rows=table('exp3_correction',21)
    match([{k:v for k,v in r.items() if v!=''} for r in rows],[{k:v for k,v in r.items() if v is not None} for r in metadata['rows']])
    traces=defaultdict(list)
    for name,key in [('exp3_traces','trace_samples'),('exp3_aux_traces','aux_samples')]:
        for r in table(name,metadata[key]):
            traces[r['mechanism'],r['variant']].append(r)
    assert set(traces)==set(correction.jobs())
    resets={}
    for r,trial in zip(rows,metadata['trials']):
        case,variant=r['mechanism'],r['variant']
        assert trial['mechanism']==case and trial['variant']==variant
        assert trial['input_sha256']==digest(r['episode_id'])
        assert (r['motion_valid_success']=='True')==motion_valid(trial['metrics'])
        key=(case,r['embodiment'])
        reset=(trial['initial_q_sha256'],trial['commands'])
        assert resets.setdefault(key,reset)==reset
        assert trial['pin_fixture']==(case in {'insertion','bore_polish'})
        seq=traces[case,variant]
        assert len(seq)==int(r['steps'])==trial['steps']
        assert np.allclose([float(t['time_s']) for t in seq],np.arange(len(seq))/float(r['hz']),atol=1e-10,rtol=0)
        same(np.mean([t['contact']=='True' for t in seq]),r['continuous_contact_rate'])
        if case in ('drawer','oven_door'):
            same(max(float(t['off_axis_load_N']) for t in seq),r['peak_off_axis_load_N'])
        if case in ('board_wipe','bore_polish'):
            same(max(float(t['normal_tilt_error_deg']) for t in seq),r['max_normal_tilt_error_deg'])
        if case=='mobile_tray':
            same(np.mean([int(t['arms_in_contact'])==2 for t in seq]),r['bilateral_support_fraction'])
    return dict(comparisons=len(rows),traces=len(traces),physics_samples=sum(map(len,traces.values())),
                paired_groups=len(resets))

def learning_evidence():
    stress_trials=[]
    for index,eid in enumerate(stress.STRESS):
        rng=np.random.default_rng(5000+index)
        for i,r in enumerate(read(stress.CACHE/'stress'/(eid+'.json'))):
            assert (r['draw_index'],r['seed'])==(i,5000+index)
            for v in r['offsets_m'].values():
                assert np.array_equal(v,rng.uniform(-.01,.01,2))
            assert r['mass_scale']==rng.uniform(.8,1.2) and r['friction_scale']==rng.uniform(.65,1.4)
            stress_trials.append(dict(episode_id=eid,embodiment=ROWS[eid]['primary_embodiment'],
                                      failure_mode=stress.failure(r) if not r['task_success'] else '',
                                      **{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()}))
    write('exp5_stress_trials',stress_trials)
    rollouts=[]
    model_rows=[]
    training=[]
    for eid in policy.TASKS:
        folder=policy.CACHE/eid
        demos=read(folder/'training.json')
        for record in demos:
            seed=record['seed']
            if seed is not None:
                assert seed==10000+record['draw'] and seed<50000
            m=record.get('metrics',{})
            passed=bool(m.get('task_success') and m['ik_success_rate']>=.98 and not m['self_collision_count'])
            assert bool(record['accepted'])==(record['draw']<0 or passed)
            training.append(dict(episode_id=eid,draw=record['draw'],seed=seed,accepted=record['accepted'],
                                 kind='direct' if record['draw']<0 else ('nominal' if record['draw']==0 else 'randomized'),
                                 error=record.get('error',''),**m))
        for i in range(50):
            batch=read(folder/f'test_{i:02}.json')
            for r in batch:
                assert r['wall_s']>0
                rollouts.append(dict(episode_id=eid,embodiment=ROWS[eid]['primary_embodiment'],
                                     training_regime=policy.REGIMES[r['regime']],**r))
        for regime,label in enumerate(policy.REGIMES):
            for j,seed in enumerate(policy.SEEDS):
                path=folder/f'model_{regime}_{j}.npz'
                batch=[r for r in rollouts if r['episode_id']==eid and r['regime']==regime and r['seed']==seed]
                assert sorted(r['test_seed'] for r in batch)==list(range(50000,50050))
                checksum=hashlib.sha256()
                with np.load(path) as model:
                    for w in model.values():
                        checksum.update(w.astype('<f8').tobytes())
                model_rows.append(dict(episode_id=eid,training_regime=label,training_seed=seed,
                                       training_episodes=policy.COUNTS[regime],weights_sha256=checksum.hexdigest(),
                                       n=len(batch),passed=sum(r['task_success'] for r in batch),
                                       final_error_m=np.mean([r['final_error_m'] for r in batch])))
    write('exp5_closed_loop',rollouts)
    write('exp5_models',model_rows)
    write('exp5_demonstrations',training)
    assert len(set(r['weights_sha256'] for r in model_rows))==60
    assert len(stress_trials)==720 and len(rollouts)==3000
    return dict(stress_trials=len(stress_trials),stress_pass=sum(r['task_success'] for r in stress_trials),
                models=len(model_rows),rollouts=len(rollouts),demonstration_candidates=len(training),
                demonstrations_accepted=sum(r['accepted'] for r in training),
                policy_pass={name:sum(r['task_success'] for r in rollouts if r['training_regime']==name)
                    for name in policy.REGIMES})

def numerical_evidence():
    rows=table('exp5_numerical_checks',60)
    audit=read(RESULTS/'exp5_numerical_checks.json')
    finite(audit)
    assert audit['models']==audit['identical_models']==60
    assert audit['updates']==108000 and audit['gradient_tensors']==648000
    assert audit['nonfinite_tensors']==0 and audit['max_reference_discrepancy']<1.e-10
    assert {(r['episode_id'],int(r['regime']),int(r['training_seed'])) for r in rows}=={
        (e,k,seed) for e in policy.TASKS for k in range(4) for seed in policy.SEEDS}
    for k in ('updates','gradient_tensors','training_products','inference_products','independent_checks',
              'reported_blas_flags','nonfinite_tensors'):
        assert sum(int(r[k]) for r in rows)==audit[k]
    for k in ('max_abs_gradient','max_abs_product','max_abs_weight','max_reference_discrepancy'):
        same(max(float(r[k]) for r in rows),audit[k])
    # The all-ones control separates numerical tensor values from status flags.
    controls=[]
    for m,n,p in [(128,43,64),(128,64,64),(64,64,64),(1,43,64),(1,64,5)]:
        left=np.ones((m,n)) if m>1 else np.ones(n)
        right=np.ones((n,p))
        flags=[]
        old=np.seterrcall(lambda message,flag:flags.append(message))
        try:
            with np.errstate(over='call',divide='call',invalid='call'):
                out=np.matmul(left,right)
        finally:
            np.seterrcall(old)
        assert (out==n).all()
        controls.append(dict(m=m,n=n,p=p,flags=flags,unique_values=np.unique(out).tolist()))
    dump(RESULTS/'exp5_matmul_control.json',controls)
    return dict(models=audit['models'],updates=audit['updates'],gradient_tensors=audit['gradient_tensors'],
                independent_checks=audit['independent_checks'],nonfinite_tensors=audit['nonfinite_tensors'],
                exact_all_ones_controls=len(controls),max_reference_discrepancy=audit['max_reference_discrepancy'])

def native_evidence(episodes,extended=False):
    label='native_sensitivity_all' if extended else 'native_sensitivity'
    ids=native.cohorts()[int(extended)]
    eps=table(label,len(ids))
    assert [x['episode_id'] for x in eps]==ids
    runs=table(label+'_runs',len(ids)*60)
    info=read(RESULTS/(label+'_summary.json'))
    assert info['episodes']==len(ids)
    assert info['nominal_motion_pass']==sum(r['nominal_motion_pass']=='True' for r in eps)
    if extended:
        assert eps[:32]==table('native_sensitivity',32)
        assert runs[:1920]==table('native_sensitivity_runs',1920)
    finite(info)
    for i,ep in enumerate(eps):
        eid=ep['episode_id']
        meta,arrays,digest=native.load(episodes/eid)
        assert ep['input_sha256']==digest,(eid,'V8 data changed. Recompute native sensitivity.')
        rng=np.random.default_rng(native.SEED+i)
        batch=[r for r in runs if r['episode_id']==eid]
        assert len(batch)==60
        for j in range(30):
            pair=batch[2*j:2*j+2]
            assert [r['method'] for r in pair]==['fixed_q','retarget_ik']
            shift=rng.uniform(-.01,.01,2)
            for r in pair:
                assert np.array_equal(shift,[float(r['dx_m']),float(r['dy_m'])])
                assert int(r['seed'])==native.SEED+i and int(r['draw'])==j
                assert int(r['frame_count'])==len(arrays['qpos'])
                assert (r['motion_pass']=='True')==(r['failures']=='')
                assert ('tracking' in r['failures'])==(int(r['tracked_frames'])<int(r['frame_count']))
        for method in ('fixed_q','retarget_ik'):
            sample=[r for r in batch if r['method']==method]
            assert int(ep[method+'_pass'])==sum(r['motion_pass']=='True' for r in sample)
    for method in ('fixed_q','retarget_ik'):
        all_rows=[r for r in runs if r['method']==method]
        assert sum(r['motion_pass']=='True' for r in all_rows)==info[method]['motion_pass']
        assert sum(int(r['tracked_frames']) for r in all_rows)==info[method]['tracked_frames']
        same(np.median([float(r['rms_error_mm']) for r in all_rows]),info[method]['median_path_rms_mm'])
    return dict(matched_episode_hashes=len(eps),paired_draws=len(runs)//2)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run verification without Python optimization.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studies',nargs='+',choices=['3','5','native'],default=['3','5','native'])
    p.add_argument('--episodes',type=type(ROOT),default=ROOT/'results/native/episodes')
    args=p.parse_args()
    checks={}
    if '3' in args.studies:
        exp3()
        checks['exp3']=correction_evidence()
    if '5' in args.studies:
        exp5()
        checks['exp5']=learning_evidence()
        if (RESULTS/'exp5_numerical_checks.json').is_file():
            checks['numerical_replication']=numerical_evidence()
    if 'native' in args.studies:
        checks['native_sensitivity']=native_evidence(args.episodes)
        if (RESULTS/'native_sensitivity_all_summary.json').is_file():
            checks['native_sensitivity_all']=native_evidence(args.episodes,True)
    if set(args.studies)=={'3','5','native'}:
        dump(RESULTS/'mechanism_checks.json',checks)
    print(json.dumps(checks,indent=2))
