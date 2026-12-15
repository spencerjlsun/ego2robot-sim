"""Offline independent CSV, provider metering, MuJoCo replay and media checks."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sim.embodiments import compose_scene
from sim.physics_verifier import verify

RESULTS = ROOT/'results'
SHOW = ROOT/'showcase_renders'
COLUMNS = ('episode_id,source_dataset,license,task_family,embodiment,api_ok,initial_task_success,'
           'final_task_success,repair_rounds,ik_success_rate,max_ik_err_m,continuous_contact_rate,'
           'peak_rim_load_N,peak_jerk_m_s3,self_collision_count,workspace_violation_count,'
           'obstacle_clearance_m,reprojection_err_px,background_preservation_ratio,uncached_tokens,'
           'cached_tokens,output_tokens,total_tokens,api_wall_s,sim_wall_s,est_cost_usd,'
           'adaptation_strategies,failure_mode').split(',')


def read(p):
    return json.loads(p.read_text())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check(ok,reason):
    if not ok:
        raise AssertionError(reason)


def passed(m):
    return (m['task_success'] and m['ik_success_rate']>=.98 and not m['self_collision_count']
            and not m['workspace_violation_count'] and m['peak_rim_load_N']<=5
            and m['reprojection_err_px']<=40 and m.get('yaw_error_deg',0)<=15 and m.get('tilt_deg',0)<=10)


def check_video(path,n,w,h):
    cap = cv2.VideoCapture(str(path))
    try:
        check(cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n,path)
        for _ in range(n):
            ok,img = cap.read()
            check(ok and img.shape==(h,w,3) and img[::16,::16].std()>3,path)
        check(not cap.read()[0],path)
    finally:
        cap.release()


def verify_all():
    sources = rows(ROOT/'corpus/manifest.csv')
    data = rows(RESULTS/'exp1_full_135.csv')
    check(len(data)==len(sources)==135 and list(data[0])==COLUMNS,'CSV layout')
    check(len({r['episode_id'] for r in data})==135,'duplicate episode')
    ledger = rows(ROOT/'ledger/costs_v7.csv')
    by_id = {c['call_id']:c for c in ledger}
    check(len(ledger)==len(by_id),'duplicate call')
    cache = {v['call_id']:v['result'] for v in (read(p) for p in (ROOT/'api_cache').glob('*.json'))}
    used = set()
    selected = read(SHOW/'selection.json')
    check(len(set(selected))==len(selected)==32,'showcase count')
    chosen = [r for r in data if r['episode_id'] in selected]
    check(len(chosen)==32 and set(Counter(r['task_family'] for r in chosen).values())=={4}
          and len({r['embodiment'] for r in chosen})==8 and len({r['source_dataset'] for r in chosen})>1,
          'showcase diversity')
    for source,r in zip(sources,data):
        eid = r['episode_id']
        folder = RESULTS/'exp1_episodes'/eid
        check(all(source[k]==r[k] for k in COLUMNS[:4]) and r['embodiment']==source['primary_embodiment'],eid)
        check(hashlib.sha256((ROOT/'corpus'/source['local_path']).read_bytes()).hexdigest()==source['sha256'],eid)
        result = read(folder/'result.json')
        world = read(folder/'world_spec.json')
        history = read(folder/'history.json')
        spec = read(folder/'SelectiveWorldSpec.json')
        selected_pass = [a for a in history if a['accepted']][-1]['round']
        original = read(folder/'initial_spec.json')
        check(spec==(read(folder/f'proposal_{selected_pass}.json') if selected_pass else original),eid+' spec')
        check(r['adaptation_strategies']==';'.join(a['adaptation_strategy']
              for a in spec['embodiment_adaptations']),eid+' strategies')
        check(r['api_ok']=='True' and result['critic_enabled'] and result['effort']=='max',eid)
        check(0<=int(r['repair_rounds'])==result['repair_rounds']==len(history)-1<=2,eid)
        check(result['initial']==history[0]['metrics'] and
              result['final']==[a for a in history if a['accepted']][-1]['metrics'],eid)
        for key in ('initial','final'):
            check(str(bool(passed(result[key])))==r[key+'_task_success'],eid+' verdict')
        check(bool(r['failure_mode'])==(r['final_task_success']=='False'),eid+' category')
        for key in COLUMNS[8:26]:
            val = float(r[key])
            if key=='obstacle_clearance_m' and not world['obstacles']:
                check(val==math.inf and result['final'][key] is None,eid+' empty clearance')
            else:
                check(math.isfinite(val),eid+' '+key)
                if key in COLUMNS[9:18]:
                    check(val==result['final'][key],eid+' '+key)
        ids = result['call_ids']
        check(ids==read(folder/'call_ids.json') and len(ids)==len(set(ids)) and used.isdisjoint(ids),eid)
        used.update(ids)
        calls = [by_id[c] for c in ids]
        stages = set()
        for c in calls:
            cid = c['call_id']
            raw = read(ROOT/'ledger/raw_calls'/(cid+'.json'))
            for k,v in raw.items():
                check(c[k]==('' if v is None else str(v)),cid+' '+k)
            check(c['episode_id']==eid and c['embodiment']==r['embodiment'] and
                  c['model']=='gpt-6.3-astra' and c['requested_effort']=='max',cid)
            if c['parsed']=='True' and cid in result.get('current_call_ids',ids):
                check(c['http_status']=='200' and c['response_effort']=='max' and
                      c['response_model']==c['model'] and c['total_tokens'],cid)
                stage = c['stage']
                expected = read(folder/'initial_spec.json') if stage=='perception' else history[int(stage[-1])]['patch']
                if cache[cid]==expected:
                    stages.add(stage)
            if c['total_tokens']:
                u,b,o = (int(c[k]) for k in ('uncached_input_tokens','cached_input_tokens','output_tokens'))
                check(u+b+o==int(c['total_tokens']) and math.isclose((8*u+.4*b+40*o)/1e6,
                      float(c['est_cost_usd']),abs_tol=1e-9),cid)
        check(stages=={'perception',*(f'critic_{i}' for i in range(1,len(history)))},eid+' stages')
        for key,col in zip(COLUMNS[19:24]+['est_cost_usd'],['uncached_input_tokens','cached_input_tokens',
                                  'output_tokens','total_tokens','elapsed_s','est_cost_usd']):
            check(math.isclose(float(r[key]),sum(float(c[col]) for c in calls if c[col]),abs_tol=1e-9),eid+' '+key)
        check(float(r['sim_wall_s'])==sum(result['simulation_times_s'])>0,eid+' timing')
        samples = read(folder/'plate_pixels.json')
        counts = samples['observed']
        denom = samples['pixels_per_frame']
        check(all(0<=v<=denom for v in counts) and
              float(r['background_preservation_ratio'])==sum(counts)/(len(counts)*denom),eid+' plate')
        scene = compose_scene(r['embodiment'],world)
        trace = []
        with np.load(folder/'trace.npz') as t:
            replay = verify(scene,read(folder/'commands.json'),initial_q=t['qpos'][0],trace=trace,settle=1.)
            check(len(trace)==len(counts),eid+' frame count')
            np.testing.assert_allclose(t['qpos'],[q for _,q in trace],atol=1e-8,rtol=0)
            np.testing.assert_allclose(t['time_s'],[v for v,_ in trace],atol=1e-9,rtol=0)
        if world['task_family']=='pick_place':
            R = scene.data(trace[-1][1]).body('payload').xmat.reshape(3,3)
            yaw = np.rad2deg(np.arctan2(R[1,0],R[0,0]))
            goal = np.clip(spec['plan']['yaw_deg'],-65,65)
            replay.update(achieved_yaw_deg=yaw,yaw_error_deg=abs((yaw-goal+180)%360-180),
                          tilt_deg=np.rad2deg(np.arccos(np.clip(R[2,2],-1,1))))
        check(set(replay)==set(result['final']),eid+' metrics')
        for k,v in replay.items():
            saved = result['final'][k]
            check(v==saved or (v is not None and math.isclose(v,saved,abs_tol=1e-8,rel_tol=1e-7)),eid+' '+k)
        if eid in selected:
            out = SHOW/eid
            w,h = read(folder/'motion.json')['resolution']
            for name in ('robot_reconstructed','wide','comparison'):
                check_video(out/(name+'.mp4'),len(trace),w*(2 if name=='comparison' else 1),h)
            for name in ('ego','wide'):
                for i in (0,len(trace)//2,len(trace)-1):
                    img = cv2.imread(str(out/f'{name}_{i:05}.png'))
                    check(img is not None and img.shape==(2*h,2*w,3) and img.std()>3,eid+' still')
        print('Replayed',eid,flush=True)
    cached = sum(int(r['cached_tokens']) for r in data)
    check(cached>0,'server cache reuse not observed')
    summary = read(RESULTS/'exp1_summary.json')
    accounting = summary['accounting']
    check(len(used)==accounting['attempts'],'attempts')
    check({cid for cid in used if not by_id[cid]['total_tokens']}==
          set(accounting['unmetered_call_ids']),'unmetered attempts')
    check(accounting['verified_response_cached_tokens']>0,'no cache hits on verified responses')
    for key in ('task_family','embodiment','source_dataset',None):
        groups = summary['by_'+key] if key else {'overall':summary['overall']}
        for label,s in groups.items():
            group = [r for r in data if not key or r[key]==label]
            check(len(group)==s['episodes'],label)
            check(math.isclose(s['repair_lift'],(s['final_task_success']-s['initial_task_success'])/len(group)),label)
            check(math.isclose(s['mean_usd_per_episode'],s['est_cost_usd']/len(group)),label)
            check(math.isclose(s['mean_tokens_per_episode'],s['total_tokens']/len(group)),label)
            check(math.isclose(s['prompt_cache_hit_rate'],s['cached_tokens']/
                               (s['cached_tokens']+s['uncached_tokens'])),label)
            for col in ('initial_task_success','final_task_success'):
                check(sum(r[col]=='True' for r in group)==s[col],label)
            for col in ('total_tokens','output_tokens','uncached_tokens','cached_tokens','est_cost_usd'):
                check(math.isclose(sum(float(r[col]) for r in group),s[col],abs_tol=1e-9),label)
    check(cv2.imread(str(SHOW/'showcase_grid.jpg')).std()>5,'grid')
    report = dict(episodes=len(data),linked_calls=len(used),cached_tokens=cached,
                  replayed=len(data),verified_videos=len(selected)*3,verified_stills=len(selected)*6)
    (RESULTS/'exp1_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    verify_all()
