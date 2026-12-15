"""A single contract for observed source tracks, proxy geometry and robot rewrites."""
from math import isfinite
from pathlib import Path

from .astra_client import ContractError, ask

ROLES = 'manipulated articulated fixture target_container obstacle'.split()
SHAPES = ('box cylinder sphere drawer door oven_door bottle threaded_cap tray bin cup '
          'wiping_board socket collar').split()
PHASES = ('approach pre_grasp grasp transfer manipulate wrist_reset finger_gait insert '
          'release retreat').split()
STRATEGIES = ('parallel_jaw_rim_grasp fixture_brace_replacement open_jaw_wrist_reset '
              'dexterous_finger_gait min_jerk_normal_sweep fixture_aligned_insert '
              'holonomic_base_arm_decouple bimanual_symmetric_hold').split()

def require(ok, reason):
    if not ok:
        raise ContractError(reason)


def numeric(v):
    return type(v) in (float,int) and isfinite(v) and abs(v)<1e5


def vector(v,n):
    require(isinstance(v,list) and len(v)==n and all(map(numeric,v)), 'vector')


def strings(d,keys):
    for k in keys.split():
        require(isinstance(d[k],str) and bool(d[k].strip()),k)


def validate(spec, meta):
    p = spec['selective_partition']
    objects = p['active_3d_objects']
    names = set()
    for o in objects:
        strings(o,'name')
        require(o['name'] not in names,'unique object names')
        require(o['role'] in ROLES,'role must be one of '+' '.join(ROLES))
        require(o['shape_primitive'] in SHAPES,'shape_primitive must be one of '+' '.join(SHAPES))
        names.add(o['name'])
        vector(o['est_pos_world_m'],3)
        vector(o['est_size_m'],3)
        vector(o['est_quat_wxyz'],4)
        require(min(o['est_size_m'])>0 and .9<sum(x*x for x in o['est_quat_wxyz'])<1.1,'size/quat')
        for k in ('friction_prior','mass_kg'):
            require(numeric(o[k]) and o[k]>0,k)
        if o['joint_axis'] is not None:
            vector(o['joint_axis'],3)
            require(any(o['joint_axis']),'axis')
        travel = o['joint_travel_m_or_deg']
        require(travel is None or numeric(travel),'travel')
    bg = p['preserved_background_elements']
    require(isinstance(bg,list) and bg and all(isinstance(x,str) for x in bg),'plate')
    strings(p,'occlusion_notes')
    anchor = p['scale_anchor']
    strings(anchor,'feature')
    for k in ('size_m','uncertainty_m'):
        require(numeric(anchor[k]) and anchor[k]>0,k)
    boxes = p['foreground_boxes']
    require(len(boxes)==5,'foreground boxes')
    for tile in boxes:
        for rect in tile:
            vector(rect,4)
            a,b,c,d = rect
            require(0<=a<c<=1 and 0<=b<d<=1,'box')
    cam = p['camera_fit']
    vector(cam['cam_pos_m'],3)
    vector(cam['cam_target_m'],3)
    require(cam['cam_pos_m']!=cam['cam_target_m'] and numeric(cam['fovy_deg'])
            and 15<=cam['fovy_deg']<=120,'camera')
    require(len(cam['2D_landmarks'])>=4,'landmarks')
    for lm in cam['2D_landmarks']:
        strings(lm,'name')
        vector(lm['world_xyz_m'],3)
        vector(lm['normalized_xy'],2)
        require(all(0<=v<=1 for v in lm['normalized_xy']),'pixel')
    prev = 0
    require(spec['event_graph'] and spec['embodiment_adaptations'],'empty graph')
    for e in spec['event_graph']:
        a,b = e['source_frame_range']
        require(type(a)==type(b)==int and prev<=a<=b<meta['total_frames'],'phase range')
        prev = a
        require(e['phase'] in PHASES and type(e['contact_flag'])==bool,'event')
        strings(e,'success_predicate evidence')
    for a in spec['embodiment_adaptations']:
        strings(a,'original_human_behavior robot_conflict_reason')
        require(a['adaptation_strategy'] in STRATEGIES and
                isinstance(a['geometric_parameters'],dict) and a['geometric_parameters'],'strategy')
    plan = spec['plan']
    require(plan['subject'] in names,'subject')
    for k in ('target_xyz_m','grasp_offset_m','base_end'):
        vector(plan[k],3)
    for k in ('lift_m','yaw_deg','insert_depth_m','cycles','closure','speed_scale'):
        require(numeric(plan[k]),k)
    require(type(plan['cycles'])==int and 0<=plan['closure']<=1 and .6<=plan['speed_scale']<=1.4,
            'plan bounds')
    track = spec['source_track']
    require([x['frame'] for x in track]==meta['distilled_frame_indices'],'track frames')
    n = meta['arms']
    for x in track:
        require(len(x['hands_xyz_m'])==n,'arms')
        for pt in x['hands_xyz_m']:
            vector(pt,3)
        vector(x['yaw_deg'],n)
        vector(x['aperture_m'],n)
        vector(x['base_xyyaw'],3)
    strings(spec,'limitations')
    return spec


def validate_evidence(spec,meta):
    validate(spec,meta)
    p = spec['selective_partition']
    anchor = p['scale_anchor']
    strings(anchor,'plane')
    require(anchor['provenance'] in ('prior','measured'),'scale provenance')
    indices = meta['distilled_frame_indices']
    require(anchor['reference_frame'] in indices,'reference frame')
    if anchor['endpoints_xy'] is not None:
        require(len(anchor['endpoints_xy'])==2,'endpoints')
        for xy in anchor['endpoints_xy']:
            vector(xy,2)
            require(all(0<=v<=1 for v in xy),'anchor pixel')
    for feature in p['camera_fit']['2D_landmarks']:
        strings(feature,'provenance')
    require(len(p['foreground_owners'])==5,'owners')
    for names,boxes in zip(p['foreground_owners'],p['foreground_boxes']):
        require(isinstance(names,list) and len(names)==len(boxes) and
                all(isinstance(n,str) and n.strip() for n in names),'owner count')
    for event in spec['event_graph']:
        require(event['contact_status'] in ('observed','inferred','unresolved'),'contact status')
        strings(event,'support_transition')
    for t in spec['source_track']:
        require(len(t['visibility'])==meta['arms'] and
                all(v in ('visible','partial','hidden','unresolved') for v in t['visibility']),'visibility')
        require(t['evidence_frames'] and set(t['evidence_frames'])<=set(indices),'evidence frames')
    return spec


def perceive(meta, strip, effort='max', call_ids=None):
    request = dict(stage='perception', episode=meta)
    return ask(request,episode_id=meta['episode_id'],stage='perception',
               embodiment=meta['target_embodiment'],images=[Path(strip)],effort=effort,
               tag='perception-v3',validate=lambda s:validate_evidence(s,meta),
               call_ids=call_ids)
