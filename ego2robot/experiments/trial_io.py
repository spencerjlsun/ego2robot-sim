"""Provenance of simulator inputs and criterion for motion-valid task outcomes."""
import hashlib
import json
import numpy as np
from bench import EPISODES,source,compose_scene

def digest(eid):
    """Hash selected specifications and controls, including the exact initial joint state."""
    h=hashlib.sha256()
    for name in ('SelectiveWorldSpec','world_spec','commands'):
        h.update(json.dumps(source(eid,name),sort_keys=True,allow_nan=False,separators=(',',':')).encode())
    with np.load(EPISODES/eid/'trace.npz') as trace:
        h.update(trace['qpos'][0].astype('<f8').tobytes())
    return h.hexdigest()

def original_trial(eid):
    row=source(eid,'result')
    scene=compose_scene(row['embodiment'],source(eid,'world_spec'))
    with np.load(EPISODES/eid/'trace.npz') as trace:
        q=trace['qpos'][0].copy()
    return scene,source(eid,'commands'),q

def motion_valid(m):
    """Joint criterion reported alongside the task-only outcome."""
    return bool(m['task_success'] and m['ik_success_rate']>=.98 and not m['self_collision_count']
                and not m['workspace_violation_count'] and
                (m['obstacle_clearance_m'] is None or m['obstacle_clearance_m']>=0))
