"""Offline controller regression cases. No API, ledger or pilot artifacts."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
from .reflexive_critic import apply_patch, diagnostic, faults
from .perception_agent import validate
from .scene_compiler import compile_scene


def fixture(robot):
    shape = dict(panda='box',precision_panda='socket',dexterous_allegro='cup',
                 dual_panda='tray',mobile_bimanual='tray')[robot]
    def obj(name,kind,pos,size,role):
        return dict(name=name,shape_primitive=kind,est_size_m=size,role=role,est_pos_world_m=pos,
                    friction_prior=1.,mass_kg=.04 if kind!='tray' else .09)
    mobile = robot=='mobile_bimanual'
    cup = shape=='cup'
    pos = [.50,-.12 if shape in ('box','cup') else 0,1.015 if mobile else .025]
    size = [.28,.46,.05] if shape=='tray' else [.066,.066,.085] if cup else [.087,.048,.05]
    objects = [obj('source',shape,pos,size,'manipulated')]
    if shape in ('box','cup'):
        objects.append(obj('bin','bin',[.49,.12,.04],[.25,.20,.07],'target_container'))
    camera = dict(cam_pos_m=[-.22,-.16,.77],cam_target_m=[.49,0,.1],fovy_deg=55,
                  **{'2D_landmarks':[dict(normalized_xy=[.5,.5],world_xyz_m=[.49,0,.1])]})
    return dict(plan=dict(subject='source',target_xyz_m=[.41,.08,.03],grasp_offset_m=[0,0,0],
                          lift_m=.14,yaw_deg=35 if cup else 0,base_end=[1.2,0,0],
                          closure=1,speed_scale=1,insert_depth_m=.01,cycles=6),
                selective_partition=dict(active_3d_objects=objects,camera_fit=camera))


def drawer_fixture(obj):
    # Dimensions and rail travel of the registered tabletop drawer.
    obj.update(shape_primitive='drawer',est_size_m=[.17,.144,.046],
               est_pos_world_m=[.48,-.145,.025],joint_travel_m_or_deg=.07,
               friction_prior=.45,mass_kg=.15)


class PhysicsTests(unittest.TestCase):
    def test_infeasible_drawer_rejected(self):
        # A shallow tray at the base or an overlong rail stroke induces an IK miss.
        # Keep both synthetic stress cases and verify that neither is accepted.
        for robot,pos,size in [('panda',[.5,0,0],[.22,.26,.024]),
                               ('iiwa',[.5,0,.775],[.087,.048,.05])]:
            with self.subTest(robot=robot):
                spec = fixture('panda')
                objs = spec['selective_partition']['active_3d_objects']
                objs[:] = objs[:1]
                objs[0].update(shape_primitive='drawer',est_pos_world_m=pos,est_size_m=size)
                _,_,m,_ = compile_scene(spec,robot)
                self.assertFalse(m['task_success'],m)
                self.assertIn('ik_success_rate',faults(m),m)

    def test_controllers(self):
        for robot in ['panda','precision_panda','dexterous_allegro','dual_panda','mobile_bimanual']:
            with self.subTest(robot=robot):
                scene,commands,m,trace = compile_scene(fixture(robot),robot)
                self.assertFalse(faults(m),m)
                self.assertGreater(len(trace),len(commands))
                self.assertGreater(m['steps'],0)

    def test_other_adapters(self):
        for robot,kind in [('panda','drawer'),('panda','door'),('panda','wiping_board'),
                           ('dual_panda','threaded_cap'),('dexterous_allegro','threaded_cap')]:
            with self.subTest(robot=robot,kind=kind):
                spec = fixture('panda')
                spec['embodiment_adaptations'] = [dict(adaptation_strategy='fixture_brace_replacement')]
                objs = spec['selective_partition']['active_3d_objects']
                objs[:] = objs[:1]
                objs[0].update(shape_primitive=kind,est_pos_world_m=[.5,0,0],
                               joint_travel_m_or_deg=None,est_size_m=[.22,.26,.024])
                if kind=='drawer':
                    drawer_fixture(objs[0])
                self.assertFalse(faults(compile_scene(spec,robot)[2]))

    def test_scale_adapters(self):
        for robot,kind in [('iiwa','drawer'),('iiwa','oven_door'),('ur5e','box'),
                           ('iiwa','threaded_cap'),('dexterous_allegro','wiping_board'),
                           ('precision_panda','socket'),('precision_panda','collar'),
                           ('precision_panda','threaded_cap'),('mobile_panda','box'),
                           ('mobile_panda','fixture')]:
            with self.subTest(robot=robot,kind=kind):
                spec = fixture('panda')
                objs = spec['selective_partition']['active_3d_objects']
                objs[:] = objs[:1]
                objs[0].update(shape_primitive=kind,est_pos_world_m=[.5,0,.775])
                if kind=='drawer':
                    drawer_fixture(objs[0])
                if robot=='mobile_panda':
                    spec['plan'].update(base_end=[.55,.25,0],target_xyz_m=[1.05,.25,.775])
                    if kind=='fixture':
                        objs[0].update(role='fixture',shape_primitive='box',est_pos_world_m=[1.05,.25,.7])
                        spec['plan']['target_xyz_m'][2] = .85
                    objs.append(dict(name='barrier',role='obstacle',est_pos_world_m=[.45,-.82,.3],
                                     est_size_m=[.12,.12,.6]))
                scene,commands,m,trace = compile_scene(spec,robot)
                self.assertGreater(m['steps'],0)
                self.assertTrue(m['task_success'],m)
                if scene.spec.mobile:
                    self.assertLess(m['base_error'],.012)
                    self.assertLess(m['base_stop_speed'],.01)
                    self.assertGreater(m['obstacle_clearance_m'],0)
                if kind in ('collar','socket'):
                    self.assertEqual(scene.world['fixtures'][0]['type'],kind)
                    self.assertLessEqual(m['pin_offset_m'],.001)
                    self.assertGreaterEqual(m['insertion_depth_m'],.0075)

    def test_collision_free_mobile_start(self):
        from .scene_compiler import make_world
        spec = fixture('panda')
        objects = spec['selective_partition']['active_3d_objects']
        objects[1].update(role='obstacle',est_pos_world_m=[-.68,.12,.25],
                          est_size_m=[.6,1.02,.5])
        spec['plan']['target_xyz_m'] = [1.7,0,.775]
        world = make_world(spec,'mobile_panda')
        np.testing.assert_array_equal(world['obstacles'][0]['pos'],[-.68,.12,.25])
        np.testing.assert_array_equal(world['base_goal'],spec['plan']['base_end'])
        self.assertGreater(world['base_pose'][0],.1)

    def test_hinged_flap(self):
        spec = fixture('panda')
        objects = spec['selective_partition']['active_3d_objects']
        objects[:] = objects[:1]
        objects[0].update(shape_primitive='door',est_size_m=[.46,.2,.006],
                          joint_axis=[-1,0,0],joint_travel_m_or_deg=-6,mass_kg=.065)
        spec['plan'].update(target_xyz_m=[.48,.1,.203],speed_scale=.85)
        scene,commands,m,trace = compile_scene(spec,'iiwa')
        self.assertTrue(m['task_success'],m)
        self.assertGreater(m['continuous_contact_rate'],0)
        self.assertLess(m['opening'],.02)

    def test_collar_polish(self):
        spec = fixture('precision_panda')
        spec['selective_partition']['active_3d_objects'][0]['shape_primitive'] = 'collar'
        spec['event_graph'] = [dict(phase='manipulate')]
        _,_,m,_ = compile_scene(spec,'precision_panda')
        self.assertGreaterEqual(m['bore_contact_fraction'],.4)
        self.assertLessEqual(m['peak_rim_load_N'],5)
        self.assertTrue(m['task_success'])

    def test_baselines(self):
        spec = fixture('panda')
        spec['event_graph'] = [dict(source_frame_range=[0,100])]
        spec['source_track'] = [dict(frame=i*25, hands_xyz_m=[[.45,y,.12]],yaw_deg=[0],
                                     aperture_m=[.06],base_xyyaw=[0,0,0])
                                for i,y in enumerate([-.1,.08,-.04,.12,.08])]
        runs = [compile_scene(spec,'panda',mode) for mode in
                ('astra_corrected','direct_1to1','gaussian_smooth')]
        for scene,cmd,m,t in runs:
            self.assertEqual(scene.xml,runs[0][0].xml)
            np.testing.assert_array_equal(t[0][1],runs[0][3][0][1])
            self.assertEqual(len(cmd),len(runs[0][1]))
        self.assertFalse(np.allclose(runs[1][1][0]['positions'],runs[2][1][0]['positions']))

    def test_precision_diagnostic(self):
        spec = fixture('precision_panda')
        spec['plan']['grasp_offset_m'] = [.004,0,0]
        run = compile_scene(spec,'precision_panda')
        with tempfile.TemporaryDirectory() as tmp:
            diag = diagnostic(run,Path(tmp)/'diagnostic.jpg')
            self.assertIn('peak_rim_load_N',diag['issues'])
            self.assertFalse(diag['metrics']['task_success'])
        spec['plan']['grasp_offset_m'] = [0,0,0]
        self.assertFalse(faults(compile_scene(spec,'precision_panda')[2]))

    def test_patch_guards(self):
        spec = fixture('panda')
        meta = dict(arms=1,total_frames=5,distilled_frame_indices=list(range(5)))
        p = spec['selective_partition']
        p.update(occlusion_notes='test case',scale_anchor=dict(feature='cube',size_m=.05,
                 uncertainty_m=.01),preserved_background_elements=['table'],foreground_boxes=[[]]*5)
        for obj in p['active_3d_objects']:
            obj.update(est_quat_wxyz=[1,0,0,0],joint_axis=None,joint_travel_m_or_deg=None)
        p['camera_fit']['2D_landmarks'] = [dict(name=str(i),normalized_xy=[x,y],world_xyz_m=[x,y,0])
                                            for i,(x,y) in enumerate([(0,0),(1,0),(1,1),(0,1)])]
        spec.update(event_graph=[dict(phase='transfer',source_frame_range=[0,4],contact_flag=True,
                         success_predicate='placed',evidence='observed')],limitations='test',
                    embodiment_adaptations=[dict(original_human_behavior='pinch',robot_conflict_reason='width',
                        adaptation_strategy='parallel_jaw_rim_grasp',geometric_parameters=dict(width=.05))],
                    source_track=[dict(frame=i,hands_xyz_m=[[.4,0,.1]],yaw_deg=[0],
                                   aperture_m=[.04],base_xyyaw=[0,0,0]) for i in range(5)])
        validate(spec,meta)
        edit = dict(section='plan',field='grasp_offset_m',value=[.001,0,0])
        patch = dict(diagnosis='test',expected_effect='offset',edits=[edit])
        self.assertEqual(apply_patch(spec,patch,meta)['plan']['grasp_offset_m'][0],.001)
        self.assertEqual(spec['plan']['grasp_offset_m'][0],0)
        edit['field'] = 'target_xyz_m'
        with self.assertRaises(ValueError):
            apply_patch(spec,patch,meta)


if __name__=='__main__':
    unittest.main()
