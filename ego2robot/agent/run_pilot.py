"""Run the fixed five strata, then reconcile local responses with the live ledger."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    __package__ = 'agent'
from .astra_client import LEDGER, MODEL, dump, rebuild_ledger_csv
from .cohort import PILOT, episodes
from .consult_astra import reviewed_design
from .pipeline import prepare, process_episode


def reconcile():
    rows = rebuild_ledger_csv()
    with (LEDGER/'costs_v7.csv').open() as f:
        csv_rows = list(csv.DictReader(f))
    if [r['call_id'] for r in rows] != [r['call_id'] for r in csv_rows]:
        raise IOError('ledger mismatch')
    for row in rows:
        if row['est_cost_usd'] is None:
            continue
        cost = (8*row['uncached_input_tokens']+.4*row['cached_input_tokens']+
                40*row['output_tokens'])/1e6
        if abs(row['est_cost_usd']-cost)>1e-9:
            raise IOError('cost mismatch')
    return rows


def main():
    PILOT.mkdir(parents=True,exist_ok=True)
    results,errors = [],[]
    consultation_id = None
    try:
        consultation_id = reviewed_design()
    except RuntimeError as exc:
        errors.append(dict(stage='consultation',error=str(exc)))
        for row,robot in episodes():
            prepare(row,robot,PILOT)
    else:
        def execute(item):
            row,robot = item
            try:
                return process_episode(row,robot,render_video=True)
            except Exception as exc:
                print('Episode failed',row['episode_id'],type(exc).__name__,flush=True)
                return dict(episode_id=row['episode_id'],error_type=type(exc).__name__)
        # The review has already populated the common prefix. Preserve manifest order.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(execute, episodes()):
                (errors if 'error_type' in result else results).append(result)
    rows = reconcile()
    completed = {r['call_id'] for r in rows if r['parsed'] and r['model']==MODEL
                 and r['requested_effort']=='max' and r['http_status']==200
                 and r['response_model']==MODEL and r['response_effort']=='max'}
    by_id = {r['call_id']:r for r in rows}
    used = set()
    if consultation_id:
        if consultation_id not in completed or by_id[consultation_id]['stage']!='consultation':
            raise RuntimeError('missing consultation record')
        used.add(consultation_id)
    for result in results:
        ids = set(result['call_ids']) & completed
        linked = [by_id[c] for c in ids]
        stages = {'perception',*(f'critic_{i+1}' for i in range(result['repair_rounds']))}
        if {r['stage'] for r in linked}!=stages or any(
                r['episode_id']!=result['episode_id'] or r['embodiment']!=result['embodiment']
                for r in linked):
            raise RuntimeError('missing or inconsistent live response record')
        result['live_calls'] = [{k:r[k] for k in ('call_id','stage','response_model',
                                'response_effort','cached_input_tokens','total_tokens','elapsed_s',
                                'est_cost_usd')} for r in sorted(linked,key=lambda v:v['start'])]
        used.update(ids)
    summary = dict(model=MODEL,effort='max',episodes=results,errors=errors,
                   status='completed' if len(results)==5 else 'incomplete')
    if results:
        summary['consultation_call_id'] = consultation_id
        summary['cached_input_tokens'] = sum(by_id[c]['cached_input_tokens'] or 0 for c in used)
        summary['server_cache_observed'] = any((by_id[c]['cached_input_tokens'] or 0)>0
                                               for c in used if c!=consultation_id)
        summary['linked_cost_usd'] = round(sum(by_id[c]['est_cost_usd'] or 0 for c in used),9)
        summary['task_successes'] = sum(r['final']['task_success'] for r in results)
        summary['all_checks_passed'] = len(results)==5 and all(
            r['render_verified'] and not r['remaining_issues'] for r in results)
        summary['missing_usage_call_ids'] = sorted(c for c in used if by_id[c]['est_cost_usd'] is None)
        if not summary['server_cache_observed'] or summary['missing_usage_call_ids']:
            summary['status'] = 'accounting_unverified'
        metered = [r for r in rows if r['est_cost_usd'] is not None and r['model']==MODEL]
        summary['ledger_all_attempts_for_model'] = dict(
            metered_usd=round(sum(r['est_cost_usd'] for r in metered),9),
            cached_input_tokens=sum(r['cached_input_tokens'] for r in metered),
            unmetered_attempts=sum(r['est_cost_usd'] is None and r['model']==MODEL for r in rows))
        summary['task_success_lift'] = sum(r['task_success_lift'] for r in results)/len(results)
    dump(PILOT/'pilot_summary.json',summary)
    print(json.dumps(summary,indent=2,allow_nan=False))
    if errors or summary['status']!='completed':
        raise SystemExit(1)


if __name__=='__main__':
    main()
