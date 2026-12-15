"""Feedback from actual verifier traces. Measurement and task fields are read-only."""
import json
import time
from copy import deepcopy

import cv2
import numpy as np

from .astra_client import ask, digest, dump
from .trace_diagnostics import sampled_evidence
from .camera_diagnostics import projection_diagnostic
from .perception_agent import require, validate
from .scene_compiler import compile_scene, k
from sim.selective_renderer import SelectiveRenderer

REPROJECTION_PX = 40.
EDITABLE = {
    'camera_fit': ['cam_pos_m','cam_target_m','fovy_deg'],
    'plan': ['grasp_offset_m','insert_depth_m','lift_m','speed_scale','closure','cycles'],
}


def faults(metrics, threshold=REPROJECTION_PX):
    tests = {'task_success':not metrics['task_success'],
             'ik_success_rate':metrics['ik_success_rate']<.98,
             'self_collision_count':metrics['self_collision_count']>0,
             'workspace_violation_count':metrics['workspace_violation_count']>0,
             'peak_rim_load_N':metrics['peak_rim_load_N']>5.,
             'reprojection_err_px':(metrics['reprojection_err_px'] or 0)>threshold,
             'orientation':metrics.get('yaw_error_deg',0)>15 or metrics.get('tilt_deg',0)>10}
    return [name for name,failed in tests.items() if failed]


def diagnostic(run,path,threshold=REPROJECTION_PX):
    scene,commands,m,trace = run
    issues = faults(m,threshold)
    # Trace samples are spaced by the servo period. Find the earliest sampled
    # collision, IK miss, or largest tracking deviation. Substep maxima are
    # available only as aggregate verifier metrics.
    samples = sampled_evidence(scene,commands,trace)
    idx,reason = len(trace)-1,'terminal predicate'
    if issues==['reprojection_err_px']:
        idx,reason = 0,'reference camera mismatch'
    elif any(x in issues for x in ('self_collision_count','ik_success_rate','peak_rim_load_N',
                                   'workspace_violation_count')):
        q0 = trace[0][1]
        worst = -1.
        for i,cmd in enumerate(commands,1):
            d = scene.data(trace[i][1])
            if 'ik_success_rate' in issues:
                ik = k.solve_ik(scene,previous=q0,**{a:b for a,b in cmd.items() if a!='jaw'})
                q0 = ik.qpos
                if not ik.success:
                    idx,reason = i,'first IK miss'
                    break
            robot_hit = False
            rim = False
            for c in d.contact:
                names = [scene.model.body(scene.model.geom_bodyid[g]).name for g in c.geom]
                robot_hit |= all(x.startswith('arm') for x in names) and c.dist < -1e-6
                rim |= any('_rim' in scene.model.geom(g).name for g in c.geom)
            if robot_hit or rim:
                idx,reason = i,'first sampled robot collision or rim contact'
                break
            err = np.linalg.norm(np.array([d.site(s).xpos for s in scene.sites])-cmd['positions'])
            if err>worst:
                idx,reason,worst = i,'largest sampled tracking error',err
    elif scene.world['task_family']=='pick_place':
        # Show the first post-lift contact loss when one was observed.
        for event in samples['contact_changes']:
            if event['time_s']>samples.get('lift_time_s',np.inf) and not event['contact_bodies']:
                idx = next(j for j,(t,_) in enumerate(trace) if t==event['time_s'])
                reason = 'first sampled loss of all hand contacts after lift'
                break
    renderer = SelectiveRenderer(scene,448,288,aa=1)
    tiles = []
    for j,(label,i) in enumerate([('start',0),('diagnostic',idx),('end',len(trace)-1)]):
        t,q = trace[i]
        d = scene.data(q)
        view = 'ego' if j==1 and reason=='reference camera mismatch' else 'wide'
        img = renderer.render(d,view)[:,:,::-1].copy()
        cv2.rectangle(img,(0,0),(195,24),(18,24,30),-1)
        cv2.putText(img,f'{label}  {t:.2f}s',(7,17),cv2.FONT_HERSHEY_SIMPLEX,.5,
                    (255,255,255),1,cv2.LINE_AA)
        tiles.append(img)
    if not cv2.imwrite(str(path),np.hstack(tiles),[cv2.IMWRITE_JPEG_QUALITY,90]):
        raise IOError(path)
    return dict(issues=issues,metrics=m,servo_samples=samples,sample_time_s=trace[idx][0],sample_reason=reason,
                terminal_position_m=scene.data(trace[-1][1]).body('payload').xpos.tolist(),
                projection=projection_diagnostic(scene.world),compiled_world=scene.world)


def apply_patch(spec,patch,meta,*,baseline=None):
    changed = deepcopy(spec)
    original = baseline if baseline is not None else spec
    targets = dict(camera_fit=changed['selective_partition']['camera_fit'],plan=changed['plan'])
    base = dict(camera_fit=original['selective_partition']['camera_fit'],plan=original['plan'])
    require(isinstance(patch['diagnosis'],str) and isinstance(patch['expected_effect'],str),
            'diagnosis required')
    edits = patch['edits']
    if patch.get('abstain') is True:
        require(edits==[],'no edits on abstention')
        return changed
    require(1<=len(edits)<=3,'edit count')
    require(len({e['field'] for e in edits})==len(edits),'duplicate field')
    if len(edits)>1:
        require(all(e['section']=='camera_fit' for e in edits),'one intervention only')
    for edit in edits:
        group,key,val = edit['section'],edit['field'],edit['value']
        require(key in EDITABLE.get(group,[]),'forbidden field')
        require(val!=targets[group][key],'identical edit')
        old = base[group][key]
        if key=='grasp_offset_m':
            require(np.max(np.abs(val))<=.015 and np.max(np.abs(np.subtract(val,old)))<=.015,
                    'grasp residual exceeds 15 mm')
        if group=='camera_fit' and key!='fovy_deg':
            require(np.linalg.norm(np.subtract(val,old))<=.5,'camera change exceeds 0.5 m')
        if key=='fovy_deg':
            require(abs(val-old)<=25,'field of view drift')
        if key=='insert_depth_m':
            require(.008<=val<=.018,'insertion bounds')
        if key=='cycles':
            require(2<=val<=10,'cycle count')
        if key=='lift_m':
            require(.09<=val<=.22,'lift bounds')
        targets[group][key] = val
    return validate(changed,meta)


def guarded_patch(spec,patch,meta,baseline,baseline_id,attempt,issues):
    require(patch['baseline_id']==baseline_id and patch['attempt']==attempt,'stale intervention')
    for key in ('earliest_failure','rollback_if','diagnosis','expected_effect'):
        require(isinstance(patch[key],str) and patch[key].strip(),key)
    if issues==['reprojection_err_px']:
        require(all(e['section']=='camera_fit' for e in patch['edits']),'calibration only')
    return apply_patch(spec,patch,meta,baseline=baseline)


def rank(m,threshold):
    return (not m['task_success'],bool(m['self_collision_count']),len(faults(m,threshold)),
            -m['ik_success_rate'],m['peak_rim_load_N'],m['reprojection_err_px'] or 0.)


def repair(spec,run,meta,out,*,effort='max',max_repairs=2,threshold=REPROJECTION_PX,call_ids=None,timings=None):
    robot = meta['target_embodiment']
    baseline = spec
    baseline_id = digest(json.dumps(spec,sort_keys=True).encode())[:16]
    history = [dict(round=0,baseline_id=baseline_id,metrics=run[2],issues=faults(run[2],threshold),accepted=True)]
    dump(out/'history.json',history)
    for i in range(1,max_repairs+1):
        if not faults(run[2],threshold):
            break
        path = out/f'diagnostic_{i}.jpg'
        diag = diagnostic(run,path,threshold)
        dump(path.with_suffix('.json'),diag)
        request = dict(stage='repair',attempt=i,baseline_id=baseline_id,episode=meta,spec=spec,diagnostic=diag,
            original_controls=baseline['plan'],original_camera=baseline['selective_partition']['camera_fit'],
            threshold_px=threshold,allowed_fields=EDITABLE,
            previous_attempts=history[1:],instructions='First image is source, second is start, '
            'diagnostic and end. Return JSON with baseline_id and integer attempt copied exactly, '
            'earliest_failure, diagnosis, expected_effect and rollback_if as concise nonempty strings, '
            'abstain boolean and edits array. One intervention, normally one {section,field,value} '
            'object. A camera calibration alone may replace 1..3 camera fields as one unit. '
            'Use an empty edits list only with abstain=true for insufficient evidence. '
            'Replace entire changed values, no deltas or unchanged fields. No evidence or goal edits. '
            'Cumulative limits from original: camera vectors shift <=0.5 m each, fovy change <=25 degrees, '
            'grasp residual each axis absolute and change <=0.015 m, speed_scale 0.6..1.4, '
            'closure 0..1, cycles integer 2..10, lift_m .09.. .22, insert_depth_m .008.. .018. '
            'For projection errors fit the fixed landmarks '
            'with camera parameters only. Inspect per-landmark residuals in pixels, positive depth '
            'and the bounded least-squares camera suggestion. It uses fixed correspondences and '
            'is a hypothesis, not independent evidence. Reject implausible proposals. Other fields '
            'are immutable. Avoid repeating failed changes.')
        patch = ask(request,episode_id=meta['episode_id'],stage=f'critic_{i}',embodiment=robot,
                    images=[out/'strip.jpg',path],tag=f'repair-{i}',effort=effort,call_ids=call_ids,
                    validate=lambda patch:guarded_patch(spec,patch,meta,baseline,baseline_id,i,diag['issues']))
        if patch.get('abstain') is True:
            history.append(dict(round=i,patch=patch,accepted=False,rejected='abstained'))
            dump(out/'history.json',history)
            break
        proposal = apply_patch(spec,patch,meta,baseline=baseline)
        dump(out/f'proposal_{i}.json',proposal)
        entry = dict(round=i,patch=patch,accepted=False)
        started = time.monotonic()
        try:
            candidate = compile_scene(proposal,robot,resolution=meta['resolution'])
        except (ValueError,RuntimeError) as exc:
            entry['rejected'] = str(exc)
        else:
            entry.update(metrics=candidate[2],issues=faults(candidate[2],threshold))
            new_faults = set(entry['issues'])-set(diag['issues'])
            if new_faults:
                entry['rejected'] = 'new failed checks: '+', '.join(sorted(new_faults))
            elif rank(candidate[2],threshold)<rank(run[2],threshold):
                spec,run = proposal,candidate
                entry['accepted'] = True
            else:
                entry['rejected'] = 'no verifier improvement'
        finally:
            if timings is not None:
                timings.append(time.monotonic()-started)
        history.append(entry)
        dump(out/'history.json',history)
    return spec,run,history
