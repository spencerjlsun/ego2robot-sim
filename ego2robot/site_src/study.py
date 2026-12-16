"""Aggregate one run's result files into the paper and website data record.

No prior study outputs or credentials are read. Run from the project root with
python site_src/study.py --root . --docs release/docs
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean,median

EXPERIMENT_TABLES = (
    'paired','holdout','exp1_full_135','exp2_cross_embodiment','exp2_cap_supplement',
    'exp2_native_transfer','exp3_correction','exp3_traces','exp4_agent_ablation',
    'exp5_policy','exp5_robustness','policy_trials','policy_contrasts','native_sensitivity','native_scale',
    'legacy_mobile_cases','legacy_mobile_views','legacy_mobile_native',
    'legacy_mobile_landmarks','legacy_mobile_pickup','legacy_mobile_route',
    'legacy_controls_cap','legacy_controls_terminal','legacy_transfer',
    'exp4_per_episode','native_sensitivity_all','selection','usage_by_stage','times','action_to_test','action_groups','lineage')
PUBLIC_ACCOUNT = (
    'usd','tokens','attempts','metered','total_tokens','total_usd','total_attempts','total_metered',
    't1','t2','t3','t4','t5','elapsed_s','stage_sum_s','model','effort','cached','uncached','generated',
    'total_cached','total_uncached','total_generated','api_s','total_api_s','conversion_price_usd_per_million',
    'review_tokens','review_usd','review_calls','stage_times_s','extra_usd','extra_tokens','start_utc','end_utc',
    'stage_costs','timing_scope','success','total_success')


def save(path,value):
    data=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    check_public(data)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(data)
    tmp.replace(path)


def check_public(text):
    for forbidden in ('file://','/Users/','/home/','Authorization:','api_key','Bearer '):
        if forbidden in text: raise ValueError('private content in public data')


def load(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows: return
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    check_public(tmp.read_text())
    tmp.replace(path)


def typed(value):
    if value is None:return None
    if value in ('True','False','true','false'):return value.lower()=='true'
    if value=='':return None
    try:n=float(value)
    except ValueError:return value
    if not math.isfinite(n):return None
    return int(n) if n.is_integer() else n


def table(r,name):
    path=r/(name+'.csv')
    if not path.exists():return []
    return [{k:typed(v)for k,v in row.items()}for row in read_csv(path)]


def binary(x):
    if x not in (True,False,0,1):raise ValueError('Expected a binary test result')
    return int(x)


def summarize_pairs(paired,groups):
    def count(part):
        d={'n':len(part)}
        for name in ('strict','physics'):
            a,b=name+'_pre',name+'_post'
            d[a]=sum(binary(x[a])for x in part)
            d[b]=sum(binary(x[b])for x in part)
            d[name+'_paired']=[sum(x[a]==i and x[b]==j for x in part) for i,j in ((0,0),(0,1),(1,0),(1,1))]
        return d
    grouped=defaultdict(list)
    for x in paired:grouped[groups[x['episode_id']]].append(x)
    return {**count(paired),'family':[dict(family=k,**count(v))for k,v in grouped.items()]}


def motion_stats(results,ids):
    records=table(results/'native','validation')
    v=load(results/'native/verification.json')
    by_id={x['episode']:x for x in records}
    if len(records)!=len(by_id) or set(by_id)!=set(ids):
        raise ValueError('Each manifest episode needs one native validation row.')
    frames=sum(x['frames']for x in records)
    arms=sum(x['frames']*x['arms']for x in records)
    passed=sum(binary(x['motion_check'])for x in records)
    assert (len(records),frames,arms,passed)==(v['episodes'],v['frames'],v['arm_samples'],v['passed'])
    stats=dict(motion_n=len(records),motion_frames=frames,arm_samples=arms,motion_pass=passed,
        motion_ik=sum(x['frames']*x['ik_rate']for x in records)/frames,
        speed=v['max_linear_m_s'],angular=v['max_angular_rad_s'],joint=v['max_arm_joint_rad_s'],
        ik_mm=v['ik_error_mm'],radius_min=v['radius_min_m'],radius_max=v['radius_max_m'],min_z=v['z_min_m'],
        fps=v.get('fps',records[0].get('fps')),motion_seconds=sum(x['frames']/x['fps']for x in records))
    return stats,by_id


def cross_groups(rows):
    groups=defaultdict(list)
    for x in rows:groups[x['group'],x['target_embodiment']].append(x)
    keys=('compiled_ok','task_success','ik_success_rate','continuous_contact_rate')
    return [dict(group=g,target_embodiment=t,n=len(rs),
        means={k:mean(float(x[k]or 0)for x in rs)for k in keys})for (g,t),rs in groups.items()]


def aggregate(root):
    r=root/'results'
    manifest=read_csv(root/'corpus/manifest.csv')
    ids=[x['episode_id']for x in manifest]
    assert len(ids)==len(set(ids))
    paired=table(r,'paired')
    exp1=table(r,'exp1_full_135')
    for rows in (paired,exp1):
        assert sorted(x['episode_id']for x in rows)==sorted(ids),'Mismatched source cohort'
    groups={x['episode_id']:x['task_family']for x in manifest}
    study=summarize_pairs(paired,groups)
    motion,checks=motion_stats(r,ids)
    study.update(motion)
    for row in study['family']:
        group=[checks[k]for k in ids if groups[k]==row['family']]
        row['motion_pass']=sum(binary(x['motion_check'])for x in group)
        row['motion_frames']=sum(x['frames']for x in group)
    study.update(robots=len({x['primary_embodiment']for x in manifest}),
        source_seconds=sum(float(x['duration_s'])for x in manifest),
        source_frames=sum(int(x['frames'])for x in manifest),
        license_counts=dict(Counter(x['license']for x in manifest)),
        failure_modes=dict(Counter(r['failure_mode']for r in exp1 if r.get('failure_mode'))))
    photographed=[x.get('background_preservation_ratio')for x in exp1 if x.get('background_preservation_ratio') is not None]
    if 'mean_unmasked_plate_fraction' in next(iter(checks.values())):
        for x in exp1:
            current=checks[x['episode_id']]['mean_unmasked_plate_fraction']
            if not math.isclose(current,x['background_preservation_ratio'],abs_tol=1e-7):
                raise ValueError('Background measurement predates final validation for '+x['episode_id'])
    study['photo_percent']=100*mean(photographed) if photographed else None
    study['photo_count']=len(photographed)
    for key,name in [('native_scale','native_scale'),('native_sensitivity','native_sensitivity_summary'),('exp2_native','exp2_native_summary')]:
        p=r/(name+'.json')
        if p.is_file():study[key]=load(p)
    if (r/'native_sensitivity_all_summary.json').is_file():
        study['native_sensitivity_all']=load(r/'native_sensitivity_all_summary.json')
        assert study['native_sensitivity_all']['episodes']==len(ids)
    if (r/'holdout.json').exists():
        holdout=load(r/'holdout.json')
        check_public(json.dumps(holdout,allow_nan=False))
        study['holdout']=holdout
    exp2=load(r/'exp2_summary.json')if(r/'exp2_summary.json').is_file()else{}
    study['exp2']=exp2.get('groups') or cross_groups(table(r,'exp2_cross_embodiment'))
    study.update(exp2_totals=exp2.get('overall'),exp2_cap=exp2.get('cap_diagnostic'),
        exp3=table(r,'exp3_correction'),exp4=table(r,'exp4_agent_ablation'),
        exp5_robustness=table(r,'exp5_robustness'),exp5_policy=table(r,'exp5_policy'))
    for name in ('exp2','exp3','exp4','exp5_robustness','exp5_policy'):
        if not study[name]:raise ValueError(f'Missing experiment data {name}')
    study['stress_total']=sum(x['draws']for x in study['exp5_robustness'])
    study['stress_passed']=sum(round(x['draws']*x['pass_rate_pct']/100)for x in study['exp5_robustness'])
    study['policy_rollouts']=sum(x['rollouts']for x in study['exp5_policy'])
    study['policy_contrasts']=table(r,'policy_contrasts')
    if study['policy_contrasts']:
        for contrast in study['policy_contrasts']:
            assert abs(contrast['delta_pp']-100*(contrast['gained']-contrast['lost'])/contrast['n'])<.0001
        assert len(table(r,'policy_trials'))==study['policy_rollouts']
    study['trace_samples']=len(table(r,'exp3_traces'))
    study['aux_trace_samples']=len(table(r,'exp3_aux_traces'))
    ledger=load(r/'accounting.json')
    study.update({k:ledger[k]for k in PUBLIC_ACCOUNT if k in ledger})
    for key in ('tokens','usd','attempts','metered'):
        study.setdefault('total_'+key,study[key])
    if 'stage_costs'in study:
        attempts=table(r,'selection')
        measured={row['stage']:row for row in table(r,'usage_by_stage')}
        assert set(measured)==set(study['stage_costs'])
        assert len(attempts)==study['total_attempts']
        assert len({a['call_id']for a in attempts})==len(attempts)
        for stage,total in study['stage_costs'].items():
            assert all(measured[stage][k]==total[k] for k in ('attempts','success','metered','selected','usd','tokens'))
            rows=[a for a in attempts if (a['effort'] if a['effort'] in ('medium','high')else a['stage'])==stage]
            assert total['attempts']==len(rows)and total['tokens']==sum(x['tokens']or 0 for x in rows)
            assert total['selected']==sum(binary(x['selected'])for x in rows)
            assert total['success']==sum(binary(x['parsed'])for x in rows)
            assert total['selected']<=total['success']<=total['attempts']
        assert study['stage_costs']['registration']['selected']==study['stage_costs']['review']['selected']==len(ids)
    if all(k in checks[ids[0]] for k in ('api_tokens','api_usd')):
        assert sum(row['api_tokens']for row in checks.values())==study['tokens'],'Native and primary API tokens disagree'
        assert math.isclose(sum(row['api_usd']for row in checks.values()),study['usd'],abs_tol=1e-5),'Native and primary API costs disagree'
    for i in range(1,6):
        assert study['t'+str(i)]>=0
    study.setdefault('stage_sum_s',sum(study['t'+str(i)]for i in range(1,6)))
    assert study['elapsed_s']>=0
    legacy={}
    for key in ('mobile','controls','transfer','usage'):
        p=r/('legacy_'+key+'.json')
        if p.is_file():legacy[key]=load(p)
    if 'mobile'in legacy:
        study['legacy']=legacy
        study['legacy_stage_s']=sum(float(x.get('wall_s',0))for x in legacy.values())
    study['episodes']={row['episode_id']:{k:binary(row[k])for k in ('physics_pre','physics_post','strict_pre','strict_post')} for row in paired}
    for k in ids:
        study['episodes'][k].update(motion_check=bool(checks[k]['motion_check']),
            ik_error_mm=checks[k]['ik_error_mm'],ik_rate=checks[k]['ik_rate'],
            preserved=checks[k].get('mean_unmasked_plate_fraction'),
            api_tokens=checks[k].get('api_tokens'),api_usd=checks[k].get('api_usd'))
        validation=r/'native/validation_records'/(k+'.json')
        if validation.exists():
            study['episodes'][k]['validation_sha256']=load(validation)['version']
    if (r/'action_to_test.csv').is_file():
        scope=table(r,'action_to_test')
        assert sorted(x['episode_id']for x in scope)==sorted(ids)
        for item in scope:
            clip=study['episodes'][item['episode_id']]
            assert all(clip[k]==binary(item[k]) for k in ('strict_pre','strict_post','physics_pre','physics_post'))
            clip.update(video_action=item['video_action'],dynamics_test=item['dynamics_test'])
    if (r/'cluster.json').is_file():
        study['cluster']=load(r/'cluster.json')
        assert study['cluster']['joint_pass']==sum(row['motion_check']and row['strict_post'] for row in study['episodes'].values())
    if (r/'exp4_paired.json').is_file():
        paired_agent=load(r/'exp4_paired.json')
        assert hashlib.sha256((r/'exp4_per_episode.csv').read_bytes()).hexdigest()==paired_agent['rows_sha256']
        assert paired_agent['episodes']==study['exp4'][0]['episodes']
        compact_agent=dict(sources=paired_agent['sources'],rows=[])
        for agent in paired_agent['variants']:
            if agent=='full':continue
            pair=paired_agent[agent+'_vs_full']
            row=dict(agent=agent)
            for field,kind in (('physics_success','task'),('strict_pass','strict')):
                row[kind+'_delta_pp']=pair[field]['difference_pp']
                row[kind+'_p']=pair[field]['source_signflip_p']
            compact_agent['rows'].append(row)
        study['exp4_paired']=compact_agent
    if 'holdout'in study and (r/'holdout.csv').is_file():
        observations=defaultdict(list)
        for record in table(r,'holdout'):
            observations[record['episode_id']].append(record)
        assert set(observations)==set(ids)
        for k,items in observations.items():
            errors=[float(x['error_pct'])for x in items if x['compared']]
            study['episodes'][k].update(holdout_n=len(items),comparable=len(errors),
                median_pct=median(errors)if errors else None)
        assert study['holdout']['comparable']==sum(x['comparable']for x in study['episodes'].values())
    return study


def distribute(root,docs,s):
    r=root/'results'
    data=docs/'data'
    data.mkdir(exist_ok=True,parents=True)
    sources=read_csv(root/'corpus/manifest.csv')
    for row in sources:
        if not row['source_url'].startswith('https://'):row['source_url']=''
        row.pop('local_path',None)
    write_csv(data/'manifest.csv',sources)
    for name in EXPERIMENT_TABLES:
        path=r/(name+'.csv')
        if path.is_file():
            check_public(path.read_text())
            (data/path.name).write_bytes(path.read_bytes())
    for name,p in [('validation',r/'native/validation.csv')]:
        check_public(p.read_text())
        (data/p.name).write_bytes(p.read_bytes())
    for key,obj in s.get('legacy',{}).items():
        save(data/('legacy_'+key+'.json'),obj)
    if 'holdout'in s:save(data/'holdout.json',s['holdout'])
    if 'cluster'in s:save(data/'cluster.json',s['cluster'])
    if 'exp4_paired'in s:
        check_public((r/'exp4_paired.json').read_text())
        (data/'exp4_paired.json').write_bytes((r/'exp4_paired.json').read_bytes())
    save(data/'verification.json',load(r/'native/verification.json'))
    if not (r/'times.csv').is_file():
        write_csv(data/'times.csv',[dict(experiment=i,wall_s=s['t'+str(i)])for i in range(1,6)])
    costs=[dict(scope=scope,usd=s[p+'usd'],tokens=s[p+'tokens'],attempts=s[p+'attempts'],metered=s[p+'metered'])
           for scope,p in [('primary',''),('all_including_primary','total_')]]
    if 'review_usd'in s:
        costs.append(dict(scope='independent_review_included_in_primary',usd=s['review_usd'],tokens=s['review_tokens'],
            attempts=s['review_calls'],metered=''))
    write_csv(data/'usage.csv',costs)
    save(r/'study.json',s)
    save(data/'study.json',s)
    assert (r/'study.json').read_bytes()==(data/'study.json').read_bytes()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--docs',type=Path)
    args=ap.parse_args()
    study=aggregate(args.root)
    distribute(args.root,args.docs or args.root/'release/docs',study)
    print('Episodes',study['n'],'frames',study['motion_frames'],'study SHA-256',hashlib.sha256((args.root/'results/study.json').read_bytes()).hexdigest())
