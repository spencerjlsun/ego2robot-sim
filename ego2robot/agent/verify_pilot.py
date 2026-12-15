"""Read back the pilot, independently rebuild its scenes and replay all accepted rollouts."""
import json

import cv2
import numpy as np

from .astra_client import CACHE, MODEL, digest, dump
from .cohort import PILOT, episodes
from .consult_astra import NOTES
from .perception_agent import validate_evidence
from .reflexive_critic import faults
from .rendering import audit
from .run_pilot import reconcile
from .scene_compiler import REGISTRY, compose_scene, verify


def load(path):
    return json.loads(path.read_text())


def check(flag,message):
    if not flag:
        raise AssertionError(message)


def main():
    summary = load(PILOT/'pilot_summary.json')
    rows = {r['call_id']:r for r in reconcile()}
    cache = {v['call_id']:v['result'] for v in (load(f) for f in CACHE.glob('*.json'))}
    review = summary['consultation_call_id']
    check(load(NOTES)==cache[review] and rows[review]['stage']=='consultation','review provenance')
    cohort = list(episodes())
    check(len(summary['episodes'])==len(cohort) and not summary['errors'],'cohort')
    linked = {review}
    checks = []
    for result,(row,robot) in zip(summary['episodes'],cohort):
        eid = row['episode_id']
        folder = PILOT/eid
        check((result['episode_id'],result['embodiment'],result['task_family'])==
              (eid,robot,row['task_family']),eid)
        history = load(folder/'history.json')
        check(history[0]['metrics']==result['initial'] and len(history)==result['repair_rounds']+1,eid)
        chosen = [h for h in history if h['accepted']][-1]
        check(chosen['metrics']==result['final'],eid+' history')
        motion = load(folder/'motion.json')
        meta = dict(motion,arms=REGISTRY[robot].arms)
        spec = validate_evidence(load(folder/'SelectiveWorldSpec.json'),meta)
        original = validate_evidence(load(folder/'initial_spec.json'),meta)
        source = original if not chosen['round'] else load(folder/f"proposal_{chosen['round']}.json")
        check(spec==source,eid+' selected spec')
        check(original['selective_partition']['camera_fit']['2D_landmarks']==
              spec['selective_partition']['camera_fit']['2D_landmarks'],eid+' fixed landmarks')
        for record in result['live_calls']:
            cid = record['call_id']
            linked.add(cid)
            entry = rows[cid]
            check(entry['episode_id']==eid and entry['embodiment']==robot,eid+' ledger')
            check(all(entry[k]==v for k,v in record.items()),eid+' reported usage')
            target = original if entry['stage']=='perception' else history[int(entry['stage'].split('_')[1])]['patch']
            check(cache[cid]==target,eid+' response cache')
        scene = compose_scene(robot,load(folder/'world_spec.json'))
        commands = load(folder/'commands.json')
        with np.load(folder/'trace.npz') as saved:
            trace = []
            replay = verify(scene,commands,initial_q=saved['qpos'][0],trace=trace,settle=1.)
            np.testing.assert_allclose(saved['time_s'],[t for t,q in trace],atol=1e-10,rtol=0)
            np.testing.assert_allclose(saved['qpos'],[q for t,q in trace],atol=1e-8,rtol=0)
        if scene.world['task_family']=='pick_place':
            R = scene.data(trace[-1][1]).body('payload').xmat.reshape(3,3)
            yaw = float(np.rad2deg(np.arctan2(R[1,0],R[0,0])))
            goal = np.clip(spec['plan']['yaw_deg'],-65,65)
            replay.update(achieved_yaw_deg=yaw,yaw_error_deg=abs((yaw-goal+180)%360-180),
                          tilt_deg=float(np.rad2deg(np.arccos(np.clip(R[2,2],-1,1)))))
        check(set(replay)==set(result['final']),eid+' metric names')
        for key,value in replay.items():
            if value is None or isinstance(value,bool):
                check(result['final'][key]==value,eid+' '+key)
            else:
                np.testing.assert_allclose(result['final'][key],value,rtol=1e-7,atol=1e-9)
        check(faults(result['final'])==result['remaining_issues'],eid+' checks')
        check(len(load(folder/'eef_trajectory.json'))==len(trace),eid+' trajectory')
        w,h = motion['resolution']
        audit(folder,len(trace),w,h)
        for mode in ('ego','wide'):
            keys = list(folder.glob(mode+'_*.png'))
            check(len(keys)==3 and all(cv2.imread(str(f)).std()>5 for f in keys),eid+' keyframes')
        files = sorted([*folder.glob('*.mp4'),*folder.glob('*.png')])
        check(len(files)==9,eid+' expected 3 videos and 6 PNGs')
        checks.append(dict(episode_id=eid,embodiment=robot,trace_samples=len(trace),
                    full_replay_matched=True,media_sha256={f.name:digest(f.read_bytes()) for f in files},
                    proxy_notes=scene.world['proxy_notes'],remaining_issues=faults(replay),
                    ego_camera='base-mounted carry view' if scene.spec.mobile else 'source reference',
                    ego_cutaway='arm0_link0 through arm0_link6' if scene.spec.precision else None))
        print(eid,robot,len(trace),'frames per MP4, replay matched, remaining checks',
              result['remaining_issues'],flush=True)
    for cid in linked:
        r = rows[cid]
        check(r['model']==r['response_model']==MODEL and r['parsed'] and r['http_status']==200
              and r['requested_effort']==r['response_effort']=='max',cid+' model/effort')
        check(r['total_tokens']==sum(r[k] for k in ('uncached_input_tokens','cached_input_tokens',
                                                   'output_tokens')),cid+' tokens')
    cached = sum(rows[c]['cached_input_tokens'] for c in linked)
    check(cached==summary['cached_input_tokens'] and cached>rows[review]['cached_input_tokens'],
          'no verified server cache reuse')
    total = round(sum(rows[c]['est_cost_usd'] for c in linked),9)
    check(total==summary['linked_cost_usd'],'linked cost')
    check(summary['task_successes']==sum(e['final']['task_success'] for e in summary['episodes']),
          'success count')
    check(summary['all_checks_passed']==all(not item['remaining_issues'] for item in checks),'check count')
    check(summary['status']=='completed','processing status')
    dump(PILOT/'verification.json',dict(episodes=checks,linked_call_ids=sorted(linked),
         summary_sha256=digest((PILOT/'pilot_summary.json').read_bytes()),
         server_cache_hits=sum(rows[c]['cached_input_tokens']>0 for c in linked),
         cached_input_tokens=cached,linked_cost_usd=total))
    print(len(linked),'verified calls,',cached,'cached tokens, USD',total)


if __name__=='__main__':
    main()
