"""Perturbation stress and closed-loop imitation on held-out parameter draws."""
import os
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from bench import *
from datetime import datetime, timezone
from time import perf_counter
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from run_exp1_scale import failure
import argparse
import fast_rollout as fast
from trial_io import digest,original_trial,motion_valid
from policy import policies,SEEDS,TASKS

CACHE=RESULTS/'exp5_runs'
STRESS='''hoyer_pick-00156 hoyer_pick-00510 hoyer_pick-00900
v6_open_drawer axon_05-00090 humyn_27c96099-01170
v6_whisk_batter axon_02-00030 axon_04-04591
hoyer_tray-00540 hoyer_tray-03690 hoyer_tray-04080
hoyer_reorient-00180 hoyer_reorient-00900 hoyer_reorient-01620
humyn_36258d50-01440 humyn_af7435b8-00240 gridai_06-02220
gridai_01-05756 gridai_01-06506 gridai_05-01290
humyn_terminal-00150 humyn_terminal-00000 humyn_terminal-00600'''.split()

def stress(i):
    eid=STRESS[i]
    path=CACHE/'stress'/(eid+'.json')
    t=perf_counter()
    scene,commands,q=original_trial(eid)
    parity=fast.parity(scene,commands,q)
    parity.update(episode_id=eid,input_sha256=digest(eid))
    nominal=bool(source(eid,'result')['final']['task_success'])
    parity.update(nominal_pass=nominal)
    dump(CACHE/'parity'/(eid+'.json'),parity)
    if parity['backend']=='native':
        runs=fast.evaluate_perturbed(fast.verify,scene,commands,30,5000+i,initial_q=q,settle=1.)
        oracle=pv.evaluate_perturbed(scene,commands,1,5000+i,initial_q=q,settle=1.)[0]
        first=(runs[0]['offsets_m']==oracle['offsets_m'] and
               fast.same_scores(*[{k:v for k,v in r.items() if k!='offsets_m'} for r in (runs[0],oracle)]))
        parity.update(first_perturbation_matched=first)
        if not first:
            parity.update(backend='python',reason='first perturbation discrepancy')
            runs=pv.evaluate_perturbed(scene,commands,30,5000+i,initial_q=q,settle=1.)
        dump(CACHE/'parity'/(eid+'.json'),parity)
    else:
        runs=pv.evaluate_perturbed(scene,commands,30,5000+i,initial_q=q,settle=1.)
    for j,r in enumerate(runs):
        r.update(draw_index=j,seed=5000+i,nominal_pass=nominal,motion_valid_success=motion_valid(r))
    dump(path,runs)
    print('stress',eid,sum(int(r['task_success']) for r in runs),round(perf_counter()-t,3),flush=True)
    return runs

def robustness(pool):
    data={}
    for eid,runs in zip(STRESS,pool.map(stress,range(len(STRESS)))):
        data.setdefault(ROWS[eid]['primary_embodiment'],[]).extend(runs)
    rows=[]
    for robot,runs in data.items():
        modes=Counter(failure(r) for r in runs if not r['task_success'])
        rows.append(dict(embodiment=robot,episodes=len(runs)//30,draws=len(runs),
            pass_rate_pct=100*np.mean([r['task_success'] for r in runs]),
            nominal_pass_count=sum(int(r['nominal_pass']) for r in runs)//30,
            motion_valid_rate_pct=100*np.mean([r['motion_valid_success'] for r in runs]),
            mean_contact_continuity=np.mean([r['continuous_contact_rate'] for r in runs]),
            failure_modes=json.dumps(modes,sort_keys=True)))
    write('exp5_robustness',rows)
    return rows

def stage(name):
    ids=TASKS if name=='policy' else STRESS
    missing=[key for key in ids if not (EPISODES/key/'result.json').is_file()]
    if missing:raise ValueError(('Exp 1 inputs pending',missing))
    start=perf_counter()
    timing=dict(start_utc=datetime.now(timezone.utc).isoformat(),workers=int(os.environ.get('EXP5_WORKERS',4)),
                tokens=0,api_usd=0)
    hashes={eid:digest(eid) for eid in ids}
    with ProcessPoolExecutor(timing['workers']) as pool:
        if name=='policy':
            rows=policies(pool,timing)
        else:
            rows=robustness(pool)
            timing['stress_s']=perf_counter()-start
    assert hashes=={eid:digest(eid) for eid in ids}
    timing.update(end_utc=datetime.now(timezone.utc).isoformat(),wall_s=perf_counter()-start)
    dump(CACHE/(name+'_stage.json'),dict(rows=rows,timing=timing,inputs=hashes))
    print(name,timing,flush=True)

def merge():
    stages={name:read(CACHE/(name+'_stage.json')) for name in ('policy','stress')}
    for name,stage_data in stages.items():
        assert stage_data['inputs']=={eid:digest(eid) for eid in (TASKS if name=='policy' else STRESS)}
    p=stages['policy']['timing']
    r=stages['stress']['timing']
    intervals=[(datetime.fromisoformat(t['start_utc']).timestamp(),datetime.fromisoformat(t['end_utc']).timestamp())
               for t in (p,r)]
    overlap=max(0.,min(b for _,b in intervals)-max(a for a,_ in intervals))
    timings=dict(p,stress_s=r['stress_s'],stress_workers=r['workers'],overlap_s=overlap,
                 wall_s=p['wall_s']+r['wall_s']-overlap,
                 start_utc=min(p['start_utc'],r['start_utc']),end_utc=max(p['end_utc'],r['end_utc']))
    dump(RESULTS/'exp5_runtime.json',timings)
    dump(RESULTS/'exp5_summary.json',dict(robustness=stages['stress']['rows'],policy=stages['policy']['rows'],
        timings=timings,seeds=SEEDS,held_out_seeds=[50000,50049],error_units='m',control_hz=25,
        success='MuJoCo task predicate, seed population standard deviation',
        motion_valid='Task predicate, at least 98% IK, no self-collision or workspace violations, nonnegative clearance.',
        notes='Fixed episode selection with all 30 perturbations retained. Paired test resets. State includes servo phase. '
        'Randomized demonstrations gated on task, IK >= .98 and no self-collision. Fixed fixtures receive pose shifts.'))
    print('merged',timings,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','stress','policy','merge'],default='all')
    args=parser.parse_args()
    if args.stage in ('all','policy'):stage('policy')
    if args.stage in ('all','stress'):stage('stress')
    if args.stage in ('all','merge'):merge()
