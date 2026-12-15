"""Evidence from saved qpos samples. Never substitute it for substep verifier metrics."""
import numpy as np


def sampled_evidence(scene,commands,trace):
    model = scene.model
    initial = scene.data(trace[0][1]).body('payload').xpos.copy()
    contacts,windows,first = set(),[],{}
    peak_tracking = peak_height = 0.
    peak_index = 0
    precontact = None
    evidence = {}
    for i,(t,q) in enumerate(trace):
        d = scene.data(q)
        payload = d.body('payload')
        displacement = payload.xpos-initial
        if displacement[2]>.005 and 'lift_time_s' not in evidence:
            evidence['lift_time_s'] = t
        peak_height = max(peak_height,float(displacement[2]))
        pairs = set()
        for c in d.contact:
            a,b = [model.body(model.geom_bodyid[g]).name for g in c.geom]
            if a.startswith('payload'):
                a,b = b,a
            if b.startswith('payload') and a.startswith('arm'):
                pairs.add(a)
                first.setdefault(a,t)
        if pairs != contacts:
            windows.append(dict(time_s=t,contact_bodies=sorted(pairs)))
            contacts = pairs
        if 0<i<=len(commands):
            targets = np.asarray(commands[i-1]['positions']).reshape(-1,3)
            actual = np.array([d.site(name).xpos for name in scene.sites])
            deviation = float(np.linalg.norm(actual-targets,axis=1).max())
            if deviation>peak_tracking:
                peak_tracking,peak_index = deviation,i
        if scene.world['task_family']=='precision_insert' and 'precontact_pin_minus_hole_xy_m' not in evidence:
            tips = np.array([d.site(f'tip{j}').xpos for j in range(2)])
            local = (tips-payload.xpos)@payload.xmat.reshape(3,3)
            if local[:,2].min()>.03:
                precontact = (t,local[:,:2]-[[-.018,0],[.018,0]])
            elif precontact is not None:
                evidence.update(precontact_time_s=precontact[0],precontact_pin_minus_hole_xy_m=precontact[1])
    if scene.world['task_family']=='precision_insert' and precontact is not None and 'precontact_time_s' not in evidence:
        evidence.update(last_above_rim_s=precontact[0],last_above_rim_pin_minus_hole_xy_m=precontact[1])
    evidence.update(first_contact_s=first,contact_changes=windows[:12],
                    total_contact_changes=len(windows),maximum_rise_m=peak_height,
                    max_sampled_tracking_error_m=peak_tracking,
                    max_tracking_error_time_s=trace[peak_index][0],
                    sampling='Servo snapshots. Geometric contacts only. Loads and support use verifier substeps.')
    if 'target' in scene.world:
        evidence['terminal_minus_target_m'] = payload.xpos-np.asarray(scene.world['target'])
    return evidence
