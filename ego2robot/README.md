# Ego2Robot · V8 reproduction guide

**Jianli Sun**  
Institute of Automation, Chinese Academy of Science

Ego2Robot converts a human demonstration into an object-level task, a compact simulation and a robot trajectory. The compiler uses the target robot's kinematics and the task's contact constraints. A drawer travels along its rail, a tray needs two supporting grasps, and a mobile platform must stop at the workspace before the arm interacts.

The release has two complementary evaluation paths. The **135-episode simulation** checks object-state changes under MuJoCo dynamics. The **32 registered scenes** combine source imagery with articulated robot geometry and detailed objects. In those scenes, reviewed object keyframes define the interaction and a fresh inverse-kinematics solve generates the robot motion. A separate FK readback measures tracking and motion validity.

## Installation

Run the commands below from the repository root on macOS or Linux. The reference environment uses CPython 3.10, a C++17 compiler available as `c++` and `curl` for optional acquisition. The CPU rasterizer needs no GPU or display server.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ego2robot/verify_inputs.py --simulate
python ego2robot/corpus/verify_corpus.py --manifest-only
```

These checks work without any video downloads or API credentials. They verify the hashes of the experiment inputs and robot assets, link stored interpretations to historical requests, validate the source manifest and run a Panda simulation from the first stored interpretation. For a broader offline test, run the following commands.

```sh
python ego2robot/sim/test_embodiments.py
python -m unittest -v ego2robot.agent.test_transport ego2robot.agent.test_physics
```

The simulator test exercises all eight registered configurations, including both Ridgeback layouts. The unit tests use a mock transport and local physics fixtures.

## Reproduce one registered scene

This example downloads one openly licensed source, checks its digest and extracts a reviewed window. The replay uses archived perception and feedback. It makes no model requests.

```sh
python ego2robot/corpus/build_corpus.py --episode gridai_04-00720
python ego2robot/replay_episode.py gridai_04-00720 --native
```

The first pass writes the 25 Hz simulation, chosen scene specification and diagnostic history under `ego2robot/results/exp1_episodes/gridai_04-00720/`. The native pass writes synchronized videos, motion, camera and object data under `ego2robot/results/native/episodes/gridai_04-00720/`. The command also re-solves the selected plan and checks the rendered and decoded frames. For a different registered clip use an ID in [native/cases.json](native/cases.json). Omit `--native` for any of the other clips in the [135-episode manifest](corpus/manifest.csv).

### Reading an episode

| Artifact | Content |
| --- | --- |
| `human.mp4`, `robot_reconstructed.mp4`, `wide.mp4`, `comparison_orig_vs_robot.mp4` | Matched source, registered robot view, external view and side-by-side comparison |
| `task_analysis.json`, `scene_plan.json` | Camera registration, robot geometry, source interval, object dimensions, contact events and phase boundaries |
| `motion_correction_log.json` | Changes from the human motion, candidate mounts and selected configuration |
| `eef_trajectory.csv`, `eef_trajectory.json` | One row per output frame and arm, including source time, phase, desired and measured pose, gripper state, base and joint positions |
| `replay.npz`, `objects.npz` | Joint states, target and measured TCPs, full object transforms, camera poses and source-frame mapping |
| `visibility.csv`, `validation.json` | Foreground and observed background fractions, IK error, velocity, workspace and timing measurements |

The coordinate convention is right-handed. X points forward, Y left and Z up. Distances are metres and angles are radians unless a field specifies another unit. Quaternions in the trajectory use `[x, y, z, w]`. Time runs at 20 Hz in the registered export. `source_frame_idx` links each sample to its original decoded frame after retiming. A bimanual frame has two rows distinguished by `arm`. `contact_flag` records planned engagement. The simulation verifier separately measures physical contact.

## Reproduce the five studies

The [corpus guide](corpus/README.md) documents the 130 openly licensed clips, the five additional reference recordings and the exact local filenames. Use authorized copies of the five reference recordings for the full benchmark. The public metadata contains source URLs or relative reference names. The builder writes `generated_manifest.csv` separately from the frozen experiment manifest. Exact reproduction uses the pinned source and encoded-clip hashes.

```sh
python ego2robot/corpus/build_corpus.py --with-references
python ego2robot/corpus/verify_corpus.py --published
```

Run the following stages in order. The first stage recompiles the archived model outputs, evaluates candidate repairs, and measures photographic background preservation. The separate redistillation pass checks which source frames the motion analysis selects.

```sh
python ego2robot/experiments/run_exp1_scale.py
python ego2robot/experiments/redistill.py
python ego2robot/native/scale.py
```

The registered layer uses additional episode-specific scene plans. Eight of these need background plates computed from multiple frames. The plate builder regenerates them from local inputs. The native renderer preserves the original robot links and uses depth testing for occlusions.

```sh
python ego2robot/native/plans/station/plates.py
python ego2robot/native/render.py --workers 2
python ego2robot/native/object_tracks.py
python ego2robot/native/diagnostics.py
python ego2robot/native/dual_checks.py
python ego2robot/native/tool_contacts.py
python ego2robot/native/tray.py
python ego2robot/native/validate.py
python ego2robot/native/reproduce.py
```

The remaining studies consume these results. Each command runs locally with no additional API charge. Use a regular Python interpreter with assertions enabled for all verification commands.

```sh
python ego2robot/experiments/run_exp2_cross_embodiment.py --workers 2
python ego2robot/experiments/run_exp2_native_transfer.py --workers 2
python ego2robot/experiments/run_exp3_correction.py
python ego2robot/experiments/run_exp4_agent_ablation.py --workers 2
python ego2robot/experiments/run_exp5_robustness_policy.py
python ego2robot/experiments/run_native_sensitivity.py --workers 2
python ego2robot/experiments/verify_exp24.py
python ego2robot/experiments/verify_mechanisms.py
python ego2robot/experiments/verify_policy_numerics.py
```

| Study | Design | Main outputs under `ego2robot/results/` |
| --- | --- | --- |
| 1. Scale | 135 source episodes in eight task families. The strict criterion combines the physics predicate with reachability, contact, orientation and camera checks. | `exp1_summary.json`, `native_scale.csv`, `native/validation.csv` |
| 2. Transfer | 88 controlled trials, four additional cap trials and 80 native single-arm replays. The native group includes 20 original-platform references and 60 changed-platform trials. | `exp2_cross_embodiment.csv`, `exp2_native_transfer.csv` |
| 3. Motion correction | Seven mechanisms with three strategies each. The controlled insertion tests use a two-pin gauge. The native precision scenes retain Panda jaws. | `exp3_correction.csv`, `exp3_traces.csv` |
| 4. Routing | Six policies on the same 30 source episodes, including three single passes, two adaptive routes and Max with feedback. | `exp4_agent_ablation.csv`, `exp4_per_episode.csv` |
| 5. Robustness and imitation | Perturbed dynamics and closed-loop policy trials. A separate native sensitivity pass tests fixed replay against a fresh IK solution under a shared displacement. | `exp5_robustness.csv`, `exp5_policy.csv`, `native_sensitivity.csv` |

The [transfer and routing protocol](experiments/EXP24.md) and [mechanism and policy protocol](experiments/MECHANISMS.md) document selection, seeds and measurement details. The first study can be split into `--physics` and `--project` phases. Use `WORKERS=1` for serial simulation or registration if memory is limited. Across platforms, numerical libraries and video encoders can introduce small differences. Use the decoded-frame and motion checks in `native/reproduce.py` to inspect them.

## Reproduce the earlier control studies

The supplementary studies retain their own task definitions, clocks and evaluation populations. The [fixture controls](legacy_controls/README.md) use the original 960 Hz contact geometry and the V8 Panda assets. The [two-recording transfer](legacy_transfer/README.md) applies a fixed gate to two archived SmartDeer interpretations. Both are self-contained and run offline.

```sh
python ego2robot/legacy_controls/run_fixtures.py
python ego2robot/legacy_controls/run_packing.py
python ego2robot/legacy_controls/audit.py
python -B ego2robot/legacy_transfer/transfer.py
```

The [registration and mobile audit](legacy_mobile/README.md) reads the original report archive, including its reference videos, robot motion, scene model and navigation logs. Set `ORIGINAL_OUTPUTS` to the archive's outputs directory. These additional archive files are required only for the mobile audit.

```sh
python -B ego2robot/legacy_mobile/replay.py --outputs "$ORIGINAL_OUTPUTS"
```

The [earlier request ledger](inputs/earlier_calls.csv) provides the corresponding historical conversion and calibration usage. The accounting script keeps these entries separate from the five-study ledger.

## Try a new human demonstration

Local distillation reads an RGB clip and outputs motion measurements and a five-frame evidence strip. Choose a family and a robot key from the manifest.

```sh
python ego2robot/run_episode.py --video demo.mp4 --family articulated --label "Slide the drawer open" --robot iiwa
```

For optional live conversion, inject `OPENAI_API_KEY` and `ASTRA_BASE_URL` into the process environment. The [environment example](../.env.example) lists the settings. The endpoint must support the Responses API, the configured model and its effort and token usage fields. The live command sends selected evidence to that endpoint and can incur charges.

```sh
python ego2robot/run_episode.py --video demo.mp4 --family articulated --label "Slide the drawer open" --robot iiwa --live --render
```

The live agent uses the compact scene compiler. Registering an additional detailed native scene entails adding a reviewed plan in `native/plans/`, camera and object anchors, and an entry in `native/cases.json`. See the [agent interface](agent/README.md) and [simulator guide](sim/README.md).

## Accounting and attribution

The archived Max ledger in [ledger/costs.csv](ledger/costs.csv) and the paired Medium and High [request ledger](experiments/exp4_costs.csv) identify unique conversion attempts. `verify_inputs.py` checks request linkage and recomputes metered estimates with the recorded rates of USD 8, 0.40 and 40 per million uncached input, cached input and generated tokens, respectively. The six policy estimates share requests. Count each distinct request ID once across studies. Unmetered attempts remain explicitly identified. Local replay timing is recorded separately from historical request durations.

The [source catalog](corpus/README.md) credits HoyerChou, Galafinger Labs, SmartDeer, Humyn Labs, AxonData, Grid AI, the YouCook2 references and the project recordings. Derived visualizations crop and resample footage, restore occluded regions, and composite robot and task geometry.

The robot bundle uses [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [robosuite](https://github.com/ARISE-Initiative/robosuite) and Clearpath Ridgeback geometry. The [asset provenance](assets/robots/provenance.json) describes fitted and substituted geometry. Redistribution notices accompany the [Panda](assets/robots/panda/LICENSE), [iiwa14](assets/robots/iiwa14/LICENSE), [UR5e](assets/robots/universal_robots_ur5e/LICENSE), [Robotiq](assets/robots/robotiq_2f85/LICENSE), [Allegro](assets/robots/wonik_allegro/LICENSE), [Ridgeback](assets/robots/ridgeback/assets/LICENSE) and [robosuite](assets/robots/LICENSE_robosuite) files.
