# v7 MuJoCo suite

From the project root, run

```sh
python ego2robot/sim/test_embodiments.py
python ego2robot/sim/demo_export.py
```

The first command uses the bundled models and writes the eight 640×480 images, qa_summary.json and panda_sweep.json under qa/. The second is an optional compositing demo that requires the local hoyer_pick-00156 clip. The CPU rasterizer uses a C++17 compiler on its first call in each process and needs no OpenGL context.

## Models and provenance

The seven families have eight registry keys because both Ridgeback layouts are tested. The self-contained asset tree carries the licenses next to the models. Menagerie sources are [UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e), [2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85) and [Allegro](https://github.com/google-deepmind/mujoco_menagerie/tree/main/wonik_allegro). Their source XML snapshots are stored as *.xml.source. The optional `python ego2robot/assets/robots/fetch_assets.py` installer tries each upstream model and its complete set of mesh files, compiles the staging copy and then replaces the local version. Pass `--require-upstream` to fail if an upstream set is unavailable. A .upstream marker records a successful install.

See ../assets/robots/provenance.json for the selected geometry. The initial offline bundle uses robosuite 1.4 UR5e OBJ and Robotiq STL geometry with fitted pads. Allegro uses rounded visual shapes fitted to the official collision dimensions. The source XML defines the joints, contacts and transmissions. Mesh-dependent inertias and contact properties can change after an upstream refresh, so regenerate QA. seed_offline.py documents how the packaged fallback meshes were prepared. It is unnecessary for normal use.

## Scene and commands

Run this example from the repository root.

```python
from ego2robot.sim.embodiments import compose_scene
from ego2robot.sim.kinematics import adapt_precision_insert
from ego2robot.sim.physics_verifier import verify

s = compose_scene('precision_panda', {'task_family': 'precision_insert', 'hz': 800})
start = s.data().site(s.sites[0]).xpos.copy()
plan = adapt_precision_insert(start, [.47, 0, .03])
trace = []
metrics = verify(s, plan, trace=trace)
print(metrics)
```

Scene.xml contains the composed MJCF with resolved paths. Scene.model is the compiled model. Scene.data() initializes the model-specific home pose and servo targets. The registered arms use gravity compensation. Units are metres and radians. Body quaternions are wxyz. SLERP accepts matrices or SciPy xyzw quaternions.

* world_spec accepts task_family, objects, fixtures, obstacles, base_mounts, base_pose, camera_pose, table_z, table, hz and workspace. Workspace bounds are two XYZ vectors. The default step rate is 500 Hz. The supported range is 500–960 Hz.
* Each item has pos and optional name, type, size, rgba, mass, friction, free, quat or euler. Primitive types include box, cylinder, capsule and sphere. MuJoCo size conventions apply. Tray and bin use half extents and half wall height. Cups and collars use inner radius and half height. For bottle, threaded_cap, cup, socket and collar, pos is the bottom centre. For a tray or bin it is the centre of the bottom slab. A door or oven_door rotates around its bottom edge. Drawer travel and axis are configurable. Board and wiping_board use box half sizes. Use active=True to include fixtures in the photographic composite.
* Each base_mounts entry gives a position vector or a dictionary with pos and optional absolute root quat. On a mobile platform these are chassis-local. base_pose is the planar chassis pose. The platform uses position-controlled planar joints and four velocity-driven Mecanum wheels. There is no wheel traction or slip model. Navigation inflates obstacle boxes by a configurable disc radius, with separate clearance checks during physics.
* camera_pose sets the ego camera pos, target and vertical fovy in degrees. A separate wide camera observes the cell. Optional calibration uses a 3×3 K, OpenCV world_to_camera transform, world landmarks and paired image pixels. Reprojection and obstacle metrics are null when the inputs are absent.
* solve_ik takes scene, positions, optional rotations, previous full qpos, optional fixed base, fingers and clearance. Omitting base lets the solver use mobile joints. Use one XYZ and rotation matrix per arm in scene.sites order. Finger targets accept joint angles or a synergy dictionary containing name, closure and phase. The cap gait expects the centre of the 54 mm cap. It alternates tangential strokes while the hand pose is held fixed.
* verify consumes command dictionaries containing positions and any of rotations, base, fingers, clearance and jaw. Jaw width is in metres and may be a scalar or per-arm list. The default command interval is 40 ms. Position targets interpolate at the physics rate. initial_q can initialize a pregrasp. The trace records simulated time and full qpos. See test_embodiments.py for complete task setups, including which cases start at a pregrasp.
* Use subject to name the measured object. The first object is the default, except for precision insertion. Move, lift, pick_place and tray transport use a target XYZ and tolerance. Drawer and door use threshold in metres or radians. Cap uses a degree threshold. The insertion test checks both pin tips and summed rim contact force. Wiping uses a board-local 30×30 coverage grid and wipe_radius. Tray transport checks support, tilt, height and goal. Contact rate counts loaded arm contacts with the subject per physics tick. Collision counts accumulate penetrating robot contact pairs over ticks. Peak jerk uses third differences of actual end-effector positions.
* evaluate_perturbed returns per-draw results and sampled offsets and scales. The default is 30 deterministic draws with independent XY offsets up to 10 mm per object and shared per-draw mass/inertia and finger-friction multipliers.

## Rendering

SelectiveRenderer.render takes a MuJoCo data instance and mode ego, wide or comparison. Images are RGB uint8. Pass an ego plate plus optional camera-axis background depth in metres. The z-buffer uses live MuJoCo geom transforms and mesh triangles. Static geometry occludes virtual actors. Soft shadows are projected onto a horizontal plane. The elevated view renders the simulated workcell. Comparison shows stabilized source and ego side by side.

export accepts synchronized trace and RGB frame sequences, an output directory and optional per-frame nonzero foreground masks. Choose fps to match the trace. ORB and optical flow estimate homographies to frame zero. Temporal median and inpainting recover the plate. Supply masks for gloves, sleeves and replaced objects since the default skin-color heuristic is approximate. A planar warp cannot compensate for strong parallax. The demo uses a manually chosen pose, foreground regions and motion. It illustrates compositing and does not estimate robot trajectories from video.
