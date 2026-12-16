"""Independent readback of experiments 2 and 4 after the V8 rerun."""
from collections import Counter
import csv
import hashlib
import math
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from bench import ROOT, RESULTS, ROWS, compose_scene, dump, read, source
import run_exp2_cross_embodiment as cross
import run_exp4_agent_ablation as policy

def table(stem):
    with (RESULTS/(stem+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))

def check_images(path,names):
    expected = {f'{e}__{robot}__{view}.png' for e,robot in names for view in ('ego','wide')}
    assert {p.name for p in path.glob('*.png')} == expected
    for name in sorted(expected):
        image = cv2.imread(str(path/name))
        assert image is not None and min(image.shape[:2])>=320 and image.std()>1,name
    return len(expected)

def fixtures():
    rows = table('exp2_cross_embodiment')
    extra = table('exp2_cap_supplement')
    assert len(rows)==88 and len(extra)==4
    assert [(r['group'],r['episode_id'],r['target_embodiment']) for r in rows]==cross.jobs()
    assert [r['target_embodiment'] for r in extra]==cross.A
    assert len({r['task_family'] for r in rows})==8
    for r in rows+extra:
        ep = r['episode_id']
        target = r['target_embodiment']
        path = RESULTS/'exp2_runs'/ep/target
        m = read(path/'verification.json')
        assert r['source_physics_success']==str(source(ep,'result')['final']['task_success'])
        assert r['task_success']==str(m['task_success'])
        assert r['compiled_ok']=='True' and float(r['sim_wall_s'])>0
        assert r['task_family']==ROWS[ep]['task_family'] and r['source_embodiment']==ROWS[ep]['primary_embodiment']
        for k in cross.FIELDS:
            if k=='task_success':
                continue
            v = m[k] if m[k] is not None else math.inf
            assert math.isclose(float(r[k]),v,abs_tol=1e-10)
        if r['group']=='supplement':
            assert r['primitive']=='cap' and math.isclose(float(r['rotation_deg']),m['rotation_deg'])
        with np.load(path/'trace.npz',allow_pickle=False) as track:
            assert np.isfinite(track['qpos']).all() and np.all(np.diff(track['time_s'])>0)
    summary = read(RESULTS/'exp2_summary.json')
    assert summary['overall']['passed']==sum(r['task_success']=='True' for r in rows)
    targets = {(e,r) for e,robots in cross.STILLS.items() for r in robots}
    assert targets=={(f['episode_id'],f['robot']) for f in summary['stills']}
    assert all(not f['ego_hidden_links'] for f in summary['stills'])
    return dict(pairs=len(rows),sources=len({r['episode_id'] for r in rows}),
                caps=len(extra),images=check_images(cross.PNG,targets))

def native(episodes=RESULTS/"native/episodes"):
    rows = table('exp2_native_transfer')
    pairs = {(r['episode_id'],r['target_embodiment']) for r in rows}
    assert len(pairs)==len(rows)==80
    assert set(Counter(r['episode_id'] for r in rows).values())=={4}
    assert sum(r['reference']=='True' for r in rows)==20
    scenes = {}
    total = valid = novel = 0
    for r in rows:
        ep = r['episode_id']
        path = episodes/ep
        src = path/'replay.npz'
        meta = read(path/'task_analysis.json')
        assert hashlib.sha256(src.read_bytes()).hexdigest()==r['replay_sha256'],ep
        target = r['target_embodiment']
        assert target in cross.A
        key = (target,str(meta['mounts']))
        if key not in scenes:
            cfg = dict(base_mounts=meta['mounts'],precision_tool='jaw',table=True,
                       table_pos=(.47,0,-.036),table_size=(.76,.82,.036))
            scenes[key] = compose_scene(target,cfg)
        s = scenes[key]
        assert not any('adapter' in s.model.body(i).name for i in range(s.model.nbody))
        with np.load(RESULTS/'exp2_native_runs'/f'{ep}__{target}.npz',allow_pickle=False) as a, np.load(src) as b:
            for k in ('source_frame','time_s','object_xyz','object_rotation','nominal_width','tcp_target'):
                assert np.array_equal(a[k],b[k])
            turn = int(r['pad_exchange_deg'])
            assert turn==0 or (turn==180 and target!='dexterous_allegro')
            X = np.diag([-1.,-1.,1.]) if turn else np.eye(3)
            assert np.allclose(a['tcp_rotation'],b['tcp_rotation']@X)
            q = a['qpos']
            n = len(q)
            p = np.empty((n,3))
            R = np.empty((n,3,3))
            overlap = set()
            for i,x in enumerate(q):
                d = s.data(x)
                site = d.site(s.sites[0])
                p[i],R[i] = site.xpos,site.xmat.reshape(3,3)
                for c in d.contact:
                    if c.dist>=-.001:
                        continue
                    names = [s.model.body(s.model.geom_bodyid[g]).name for g in c.geom]
                    if any(t.startswith('arm') for t in names) and all(t=='world' or t.startswith('arm') for t in names):
                        overlap.add(i)
            assert np.allclose(p,a['fk_xyz'][:,0]) and np.allclose(R,a['fk_rotation'][:,0])
            error = np.linalg.norm(p-a['tcp_target'][:,0],axis=1)
            angle = Rotation.from_matrix(R.transpose(0,2,1)@a['tcp_rotation'][:,0]).magnitude()
            passed = int(((error<=.001)&(angle<=.01)).sum())
            assert passed==int(r['ik_ok']) and len(overlap)==int(r['penetration_frames'])
            rad = np.linalg.norm(p-meta['mounts'][0],axis=1)
            dt = np.diff(a['time_s'])
            assert np.allclose(dt,.05) and n==int(r['frames'])
            speed = np.linalg.norm(np.diff(p,axis=0),axis=1)/dt
            omega = Rotation.from_matrix(R[1:].transpose(0,2,1)@R[:-1]).magnitude()/dt
            vmax = np.max(np.abs(np.diff(q[:,s.indices(s.arms[0])],axis=0))/dt[:,None])
            limited = s.model.jnt_limited.astype(bool)
            limits = s.model.jnt_range[limited]
            bounded = q[:,s.model.jnt_qposadr[limited]]
            limits_ok = np.all((bounded>=limits[:,0]-1e-8)&(bounded<=limits[:,1]+1e-8))
            good = bool(limits_ok and passed==n and not overlap and .25<=rad.min() and rad.max()<=.8
                        and p[:,2].min()>=.01 and speed.max()<=.60 and omega.max()<=1.5 and vmax<=2.175)
            assert str(good)==r['motion_check']
            total += n
            valid += passed
            novel += int(r['reference']=='False' and good)
    report = read(RESULTS/'exp2_native_summary.json')
    assert report['all_pairs']['frames']==total and report['all_pairs']['ik_ok']==valid
    assert report['transfers']['passed']==novel
    return dict(native_scenes=len(pairs)//4,pairs=len(pairs),recomputed_fk_frames=total,
                images=check_images(RESULTS/'exp2_native_stills',pairs))

def policies():
    rows = table('exp4_per_episode')
    agg = table('exp4_agent_ablation')
    ids = [r['episode_id'] for r in policy.subset()]
    assert len(rows)==180 and len(agg)==6
    ledger = policy.ledger_index()
    report = read(RESULTS/'exp4_summary.json')
    assert report['episodes']==ids
    unique = set()
    for i,name in enumerate(policy.VARIANTS):
        group = [r for r in rows if r['variant']==name]
        assert [r['episode_id'] for r in group]==ids
        assert math.isclose(sum(int(r['strict_pass']) for r in group)/30,float(agg[i]['strict_pass_rate']))
        assert math.isclose(sum(float(r['usd']) for r in group)/30,float(agg[i]['mean_usd_per_episode']))
        for r in group:
            ep = r['episode_id']
            full = source(ep,'result')
            effort = ('medium','high','max')[i%3]
            old = full if effort=='max' else read(RESULTS/'exp4_runs'/effort/ep/'result.json')
            escalated = i in (3,4) and not policy.strict(old['initial'])
            assert r['escalated']==str(escalated)
            final = full['final'] if escalated or i==5 else old['initial']
            assert int(r['physics_success'])==final['task_success'] and int(r['strict_pass'])==policy.strict(final)
            calls = r['call_ids'].split(';')
            expect = {k for k in old['call_ids'] if ledger[k]['stage']=='perception'}
            if escalated or i==5:
                expect.update(full['call_ids'])
            assert set(calls)==expect and len(calls)==len(expect)
            assert all(ledger[k]['episode_id']==ep for k in calls)
            assert math.isclose(sum(ledger[k]['est_cost_usd'] or 0 for k in calls),float(r['usd']),abs_tol=1e-9)
            assert math.isclose(sum(ledger[k]['elapsed_s'] for k in calls),float(r['api_wall_s']),abs_tol=1e-4)
            assert int(r['total_tokens'])==sum(ledger[k]['total_tokens'] or 0 for k in calls)
            unique.update(calls)
    extra = {k for k in unique if ledger[k]['requested_effort'] in ('medium','high')}
    assert len(extra)==report['live_audit']['attempts']
    assert len(unique)==report['unique_historical_audit']['attempts']
    assert sum(ledger[k]['total_tokens'] or 0 for k in extra)==report['live_audit']['total_tokens']
    return dict(rows=len(rows),variants=len(agg),matched_episodes=len(ids),
                historical_calls=len(unique),additional_historical_calls=len(extra))

def audit(episodes=RESULTS/'native/episodes'):
    start = time.perf_counter()
    result = dict(fixtures=fixtures(),native=native(episodes),policies=policies(),
                  validation_wall_s=time.perf_counter()-start)
    dump(RESULTS/'exp24_validation.json',result)
    print(result)

if __name__=='__main__':
    from verify_exp2_sources import check
    print(check())
    audit()
