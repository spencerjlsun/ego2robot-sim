"""Perturbation stress and closed-loop imitation on held-out parameter draws."""
from bench import *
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
    if not path.exists():
        scene,commands,q=original(eid)
        runs=pv.evaluate_perturbed(scene,commands,30,5000+i,initial_q=q,settle=1.)
        dump(path,runs)
    return read(path)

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
    with ProcessPoolExecutor(7) as pool:
        stress_rows=robustness(pool)
        policy_rows=policies(pool)
    dump(RESULTS/'exp5_summary.json',dict(robustness=stress_rows,policy=policy_rows,
        seeds=SEEDS,held_out_seeds=[50000,50049],error_units='m',control_hz=25,
        success='MuJoCo task predicate, seed population standard deviation',
        notes='Paired resets. State includes servo phase. Direct demonstrations may fail. '
        'Cousins gated on task, IK >= .98 and no self-collision. Fixed workpieces use pose perturbations; inertia has no dynamic effect on fixed bodies.'))
