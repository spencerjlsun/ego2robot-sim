"""Verify frozen model inputs, request linkage, source metadata and robot assets."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def require(value, message):
    if not value:
        raise ValueError(message)

def load_csv(name):
    with (ROOT/name).open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

def inputs():
    with gzip.open(ROOT/'inputs/candidates.jsonl.gz','rt',encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]

def integrity():
    records = (ROOT/'inputs/SHA256SUMS').read_text().splitlines()
    for row in records:
        expected,name = row.split('  ',1)
        path = (ROOT/name).resolve()
        require(ROOT in path.parents and path.is_file(),name)
        require(hashlib.sha256(path.read_bytes()).hexdigest()==expected,'Digest mismatch in '+name)
    return len(records)

def cost_index():
    index = {}
    for name in ('ledger/costs.csv','experiments/exp4_costs.csv'):
        for c in load_csv(name):
            key = c['call_id']
            require(key not in index,'Duplicate attempt '+key)
            index[key] = c
            if c['total_tokens']:
                u,h,o = [int(c[k]) for k in ('uncached_input_tokens','cached_input_tokens','output_tokens')]
                require(u+h+o==int(c['total_tokens']),'Token mismatch '+key)
                price = (u*8+h*Decimal('0.40')+o*40)/1_000_000
                require(abs(price-Decimal(c['est_cost_usd']))<Decimal('0.000000001'),'Price mismatch '+key)
    return index

def earlier_usage():
    rows = load_csv('inputs/earlier_calls.csv')
    billed = [r for r in rows if r['total_tokens']]
    for r in billed:
        u,h,o = [int(r[k]) for k in ('uncached_input','cached_input','output_tokens')]
        require(u+h+o==int(r['total_tokens']),'Earlier token mismatch')
        cost = (u*8+h*Decimal('0.40')+o*40)/1_000_000
        require(abs(cost-Decimal(r['estimated_usd']))<Decimal('0.000000001'),'Earlier tariff mismatch')
    return dict(attempts=len(rows),missing_usage=len(rows)-len(billed),
                tokens=sum(int(r['total_tokens']) for r in billed),
                estimated_usd=str(sum(Decimal(r['estimated_usd']) for r in billed)))

def check():
    checked = integrity()
    manifest = {r['episode_id']:r for r in load_csv('corpus/manifest.csv')}
    plans = inputs()
    require(len(manifest)==135 and [r['id'] for r in plans]==list(manifest),'Cohort changed')
    paired = json.loads((ROOT/'experiments/exp4_inputs.json').read_text())
    pairs = [(k,e) for k in ('medium','high') for e in paired['episodes']]
    require(len(set(pairs))==60 and pairs==[(r['effort'],r['episode_id']) for r in paired['interpretations']],
            'Unpaired ablation records')
    index = cost_index()
    seen = set()
    def link(eid,r,effort):
        keys = r['call_ids']
        current = set(r.get('current_call_ids',keys))
        require(current<=set(keys),eid)
        for key in keys:
            c = index[key]
            require(key not in seen and c['episode_id']==eid and
                    c['embodiment']==manifest[eid]['primary_embodiment'] and
                    c['requested_effort']==effort,'Bad request linkage '+eid)
            seen.add(key)
        valid = [index[k] for k in current if index[k]['parsed']=='True']
        stages = {'perception'}|{f'critic_{i+1}' for i in range(r.get('rounds',0))}
        require(stages=={c['stage'] for c in valid} and all(
            c['response_effort']==effort and c['response_model']=='gpt-6.3-astra' for c in valid),
            'Unexpected interpretation or repair rounds '+eid)
    for r in plans:
        eid = r['id']
        meta = r['meta']
        m = manifest[eid]
        require(meta['resolution']==[int(m['width']),int(m['height'])] and
                meta['total_frames']==int(m['frames']),eid)
        require(len(meta['distilled_frame_indices'])==5 and 'initial_spec' in r,eid)
        link(eid,r,'max')
    for r in paired['interpretations']:
        eid = r['episode_id']
        require(manifest[eid]['sha256']==r['source_sha256'],eid)
        link(eid,r,r['effort'])
    require(seen==set(index),'Unreferenced request')
    cases = json.loads((ROOT/'native/cases.json').read_text())
    require(len({r['id'] for r in cases})==32 and sorted(Counter(r['family'] for r in cases).values())==[4]*8,
            'Native registrations changed')
    for case in cases:
        m = manifest[case['id']]
        require(m['primary_embodiment']==case['robot'] and m['task_family']==case['family'],case['id'])
    totals = {}
    for effort in ('max','medium','high'):
        c = [r for r in index.values() if r['requested_effort']==effort]
        totals[effort] = dict(attempts=len(c),tokens=sum(int(r['total_tokens'] or 0) for r in c),
            zero_or_missing=sum(not int(r['total_tokens'] or 0) for r in c),
            estimated_usd=str(sum(Decimal(r['est_cost_usd'] or 0) for r in c)))
    return dict(verified_files=checked,source_episodes=len(plans),native_episodes=len(cases),
                paired_episodes=len(paired['episodes']),historical_requests=totals,earlier_requests=earlier_usage())

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate',action='store_true',help='Compile and run the first stored perception with MuJoCo')
    args = parser.parse_args()
    result = check()
    if args.simulate:
        from agent.scene_compiler import compile_scene
        plan = inputs()[0]
        robot = load_csv('corpus/manifest.csv')[0]['primary_embodiment']
        s,commands,metrics,trace = compile_scene(plan['initial_spec'],robot,resolution=plan['meta']['resolution'])
        result['simulation'] = dict(episode=plan['id'],robot=robot,commands=len(commands),
            states=len(trace),physics_success=bool(metrics['task_success']),ik_rate=float(metrics['ik_success_rate']))
    print(json.dumps(result,indent=2))
