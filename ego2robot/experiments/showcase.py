"""Replay the selected traces into audited selective reconstructions."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
from uuid import uuid4

import cv2
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.astra_client import ROOT,dump,digest
from agent.rendering import render,audit,dimensions
from agent.scene_compiler import compose_scene

SHOW = ROOT/'showcase_renders'
EP = ROOT/'results/exp1_episodes'


def read(p):
    return json.loads(p.read_text())


def select(rows,manifest):
    chosen = []
    for family in dict.fromkeys(r['task_family'] for r in rows):
        pool = [r for r in rows if r['task_family']==family]
        seen,labels,sources = set(),set(),set()
        def score(r):
            source = manifest[r['episode_id']]
            return (r['final_task_success'],r['source_dataset'] not in sources,
                    source['task_label'] not in labels,r['adaptation_strategies'] not in seen,
                    r['background_preservation_ratio'],-r['reprojection_err_px'])
        for _ in range(4):
            best = max(pool,key=score)
            pool.remove(best)
            seen.add(best['adaptation_strategies'])
            labels.add(manifest[best['episode_id']]['task_label'])
            sources.add(best['source_dataset'])
            chosen.append(best)
    return chosen


def export_one(r,source):
    eid = r['episode_id']
    folder = EP/eid
    out = SHOW/eid
    motion = read(folder/'motion.json')
    motion.update(episode_id=eid)
    spec = read(folder/'SelectiveWorldSpec.json')
    world = read(folder/'world_spec.json')
    signature = digest(b''.join((folder/name).read_bytes() for name in
                                ('trace.npz','SelectiveWorldSpec.json','world_spec.json')))
    with np.load(folder/'trace.npz') as data:
        trace = list(zip(data['time_s'],data['qpos']))
    if (out/'verified.json').exists() and read(out/'verified.json')['signature']==signature:
        try:
            audit(out,len(trace),*dimensions(motion))
            return
        except IOError:
            pass
    scene = compose_scene(r['embodiment'],world)
    tmp = SHOW/('.'+eid+'-'+uuid4().hex)
    tmp.mkdir()
    try:
        render(scene,trace,ROOT/'corpus'/source['local_path'],spec,motion,tmp)
        dump(tmp/'verified.json',dict(signature=signature,frames=len(trace)))
        if out.exists():
            shutil.rmtree(out)
        tmp.replace(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def grid(chosen):
    # One row per family, with episode identifiers and the full verification verdict.
    canvas = np.full((8*294+104,4*700+24,3),(27,24,20),np.uint8)
    def label(text,x,y,scale,color=(245,242,235),thickness=1):
        cv2.putText(canvas,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)
    label('Ego2Robot-120   /   Experiment 1',24,55,1.34,thickness=2)
    label('32 EPISODES     /     8 TASK FAMILIES     /     EGO + WIDE',1930,53,.83,(198,190,171))
    for i,r in enumerate(chosen):
        eid = r['episode_id']
        out = SHOW/eid
        x,y = 24+(i%4)*700,94+(i//4)*294
        if i%4==0:
            label(r['task_family']+'    /    '+r['embodiment'],x,y+19,.72,(203,205,177))
        for j,mode in enumerate(('ego','wide')):
            img = cv2.imread(str(sorted(out.glob(mode+'_*.png'))[1]))
            scale = min(336/img.shape[1],204/img.shape[0])
            tile = cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            h,w = tile.shape[:2]
            left,top = x+340*j+(336-w)//2,y+34+(204-h)//2
            canvas[top:top+h,left:left+w] = tile
        label(eid,x,y+260,.62)
        passed = r['final_task_success']
        label('PASS' if passed else 'FAIL',x+609,y+260,.62,
              (150,221,140) if passed else (118,161,255))
    if not cv2.imwrite(str(SHOW/'showcase_grid.jpg'),canvas,[cv2.IMWRITE_JPEG_QUALITY,95]):
        raise IOError('grid export failed')


def showcase(rows):
    import csv
    with (ROOT/'corpus/manifest.csv').open() as stream:
        sources = {r['episode_id']:r for r in csv.DictReader(stream)}
    chosen = select(rows,sources)
    SHOW.mkdir(exist_ok=True)
    dump(SHOW/'selection.json',[r['episode_id'] for r in chosen])
    staged = ROOT/'results'/'.exp1_media'
    for r in chosen:
        eid = r['episode_id']
        if (staged/eid/'verified.json').exists() and not (SHOW/eid).exists():
            (staged/eid).replace(SHOW/eid)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(export_one,r,sources[r['episode_id']]) for r in chosen]
        for job in jobs:
            job.result()
    grid(chosen)
