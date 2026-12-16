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
    scene,commands,q=original(eid)
    runs=pv.evaluate_perturbed(scene,commands,30,5000+i,initial_q=q,settle=1.)
    for j,r in enumerate(runs):
        r.update(draw_index=j,seed=5000+i)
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
            mean_contact_continuity=np.mean([r['continuous_contact_rate'] for r in runs]),
            failure_modes=json.dumps(modes,sort_keys=True)))
    write('exp5_robustness',rows)
    return rows

if __name__=='__main__':
    from policy import policies,SEEDS
    start=perf_counter()
    timings=dict(start_utc=datetime.now(timezone.utc).isoformat(),workers=int(os.environ.get('EXP5_WORKERS',4)),tokens=0,api_usd=0)
    with ProcessPoolExecutor(timings['workers']) as pool:
        stress_rows=robustness(pool)
        timings['stress_s']=perf_counter()-start
        policy_rows=policies(pool,timings)
    timings.update(end_utc=datetime.now(timezone.utc).isoformat(),wall_s=perf_counter()-start)
    dump(RESULTS/'exp5_runtime.json',timings)
    print(timings,flush=True)
    dump(RESULTS/'exp5_summary.json',dict(robustness=stress_rows,policy=policy_rows,
        timings=timings,seeds=SEEDS,held_out_seeds=[50000,50049],error_units='m',control_hz=25,
        success='MuJoCo task predicate, seed population standard deviation',
        notes='Paired resets. State includes servo phase. Direct demonstrations may fail. '
        'Cousins gated on task, IK >= .98 and no self-collision. Fixed workpieces use pose perturbations; inertia has no dynamic effect on fixed bodies.'))
