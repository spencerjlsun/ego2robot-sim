"""Closed-loop episode runner. Simulation artifacts always correspond to the selected pass."""
from pathlib import Path
import numpy as np
import time
import json

from .astra_client import ROOT, dump, rebuild_ledger_csv
from .cohort import PILOT
from .keyframe_distiller import distill
from .perception_agent import perceive
from .reflexive_critic import repair, faults, REPROJECTION_PX
from .rendering import render, preservation
from .scene_compiler import compile_scene, REGISTRY


def prepare(episode_row,embodiment_id,out_dir):
    eid = episode_row['episode_id']
    out = Path(out_dir)/eid
    clip = ROOT/'corpus'/episode_row['local_path']
    motion = distill(clip,out)
    dump(out/'motion.json',motion)
    meta = dict(episode_id=eid,task_family=episode_row['task_family'],
                task_label=episode_row['task_label'],target_embodiment=embodiment_id,
                arms=REGISTRY[embodiment_id].arms,**motion)
    return meta,out,clip


def process_episode(episode_row,embodiment_id=None,effort='max',enable_critic=True,
                    render_video=False,out_dir=PILOT,*,max_repairs=2,
                    baseline_mode='astra_corrected',reprojection_threshold=REPROJECTION_PX,
                    benchmark=False):
    robot = embodiment_id or episode_row['primary_embodiment']
    meta,out,clip = prepare(episode_row,robot,out_dir)
    saved = out/'call_ids.json'
    previous_ids = json.loads(saved.read_text()) if benchmark and saved.exists() else []
    ids = []
    timings = []
    try:
        spec = perceive(meta,out/'strip.jpg',effort,ids)
        dump(out/'initial_spec.json',spec)
        started = time.monotonic()
        run = compile_scene(spec,robot,baseline_mode,meta['resolution'])
        timings.append(time.monotonic()-started)
        # Baselines use the identical initial world, commands alone differ.
        rounds = max_repairs if enable_critic and baseline_mode=='astra_corrected' else 0
        spec,run,history = repair(spec,run,meta,out,effort=effort,max_repairs=rounds,
                                 threshold=reprojection_threshold,call_ids=ids,timings=timings)
    finally:
        current_ids = list(dict.fromkeys(ids))
        ids = list(dict.fromkeys(previous_ids+current_ids))
        dump(out/'call_ids.json',ids)
        rebuild_ledger_csv()
    scene,commands,metrics,trace = run
    dump(out/'SelectiveWorldSpec.json',spec)
    dump(out/'world_spec.json',scene.world)
    dump(out/'commands.json',commands)
    np.savez_compressed(out/'trace.npz',time_s=[t for t,_ in trace],qpos=[q for _,q in trace])
    if render_video:
        render(scene,trace,clip,spec,meta,out)
    initial = history[0]['metrics']
    result = dict(episode_id=meta['episode_id'],task_family=meta['task_family'],embodiment=robot,
                  effort=effort,baseline_mode=baseline_mode,critic_enabled=bool(rounds),
                  call_ids=ids,initial=initial,final=metrics,repair_rounds=len(history)-1,
                  task_success_lift=int(metrics['task_success'])-int(initial['task_success']),
                  remaining_issues=faults(metrics,reprojection_threshold),
                  predicate=scene.world['task_family'],limitations=spec['limitations'],
                  omitted_objects=scene.world['unmodeled_objects'],render_verified=render_video)
    if benchmark:
        counts,pixels = preservation(scene,trace,clip,spec,meta)
        dump(out/'plate_pixels.json',dict(observed=counts,pixels_per_frame=pixels))
        result.update(current_call_ids=current_ids,sim_wall_s=sum(timings),simulation_times_s=timings,
                      background_preservation_ratio=sum(counts)/(len(counts)*pixels),
                      source_sha256=episode_row['sha256'],
                      adaptation_strategies=[a['adaptation_strategy'] for a in spec['embodiment_adaptations']])
    dump(out/'result.json',result)
    return result
