"""Machine-readable constraints for the immutable perception contract."""
import json
from .astra_client import SYSTEM

CONTRACT = json.loads(next(line for line in SYSTEM.splitlines() if line.startswith('{"selective_partition"')))
NUMBER = dict(type='number')
INTEGER = dict(type='integer')


def array(item):
    return dict(type='array',items=item)


def record(fields):
    return dict(type='object',properties=fields,additionalProperties=False,required=list(fields))


def enum(options):
    return dict(type='string',enum=options.split())


def schema(name,description):
    if isinstance(description,dict):
        return record({k:schema(k,v) for k,v in description.items()})
    if isinstance(description,list):
        if isinstance(description[0],dict):
            return array(schema(name,description[0]))
        if name=='preserved_background_elements':
            return array(dict(type='string'))
        return dict(type='string',enum=description)
    if name in ('est_size_m','est_pos_world_m','est_quat_wxyz','cam_pos_m','cam_target_m',
                'normalized_xy','world_xyz_m','base_xyyaw','target_xyz_m','grasp_offset_m','base_end'):
        return array(NUMBER)
    if name in ('joint_axis','endpoints_xy'):
        return dict(type=['array','null'],items=NUMBER if name=='joint_axis' else array(NUMBER))
    if name=='joint_travel_m_or_deg':
        return dict(type=['number','null'])
    if name in ('frame','cycles','reference_frame'):
        return INTEGER
    if name in ('source_frame_range','evidence_frames'):
        return array(INTEGER)
    if name=='hands_xyz_m':
        return array(array(NUMBER))
    if name=='foreground_boxes':
        return array(array(array(NUMBER)))
    if name=='foreground_owners':
        return array(array(dict(type='string')))
    if name=='contact_flag':
        return dict(type='boolean')
    if name=='contact_status':
        return enum('observed inferred unresolved')
    if name=='visibility':
        return array(enum('visible partial hidden unresolved'))
    if name=='provenance' and description=='prior or measured':
        return enum('prior measured')
    if name=='geometric_parameters':
        return record(dict(grasp_offset_m=array(NUMBER),lift_m=NUMBER,yaw_deg=NUMBER,
                           insert_depth_m=NUMBER,closure=NUMBER,base_end=array(NUMBER)))
    if name=='aperture_m' or (name=='yaw_deg' and 'per arm' in description):
        return array(NUMBER)
    if name in ('friction_prior','mass_kg','fovy_deg','size_m','uncertainty_m','lift_m',
                'yaw_deg','insert_depth_m','closure','speed_scale'):
        return NUMBER
    return dict(type='string')


PERCEPTION = dict(type='json_schema',name='SelectiveWorldSpec',strict=True,schema=schema('',CONTRACT))
