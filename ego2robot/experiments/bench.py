"""Shared I/O for the paired experiments."""
import csv
from run_exp1_scale import EPISODES, RESULTS, ROOT, manifest, read, dump, faults
from agent import scene_compiler as sc
from sim import physics_verifier as pv
from sim.embodiments import compose_scene, BASE
import numpy as np

ROWS={r['episode_id']:r for r in manifest()}

def source(eid,name='SelectiveWorldSpec'):
    return read(EPISODES/eid/(name+'.json'))

def write(name,rows):
    path=RESULTS/(name+'.csv')
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def original(eid):
    r=source(eid,'result')
    assert r['final']['task_success']
    scene=compose_scene(r['embodiment'],source(eid,'world_spec'))
    with np.load(EPISODES/eid/'trace.npz') as t:
        q=t['qpos'][0]
    return scene,source(eid,'commands'),q
