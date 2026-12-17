# Dexterous transfer with a free payload

Each of five object tasks runs on two arm installations, a Franka Panda and a KUKA LBR iiwa 14. Both use the same right Allegro hand. Three conditions share each installation and the source command clock. The unit of comparison is one arm and task pair. The thirty replays give ten such pairs.

## Run

From `ego2robot` with the project dependencies, including MuJoCo 3.17, use the following commands. The first two are entirely offline. Rendering uses an OpenGL context and imageio-ffmpeg.

```sh
python studio14/hand/run.py --out results/hand --save results/hand_runs --workers 3
python studio14/hand/verify.py --out results/hand --save results/hand_runs
python studio14/hand/views.py panda 1 results/hand_runs 82
python studio14/hand/views.py iiwa 4 results/hand_runs 332
```

The view command accepts the arm, zero-based task index, saved states directory and camera azimuth in degrees. Omitting the azimuth produces a contact sheet. Tasks in order are brick, die, stapler, tape measure and bottle. Rendering reads the recorded positions of all 23 robot joints and the free payload from the selected trajectory.

## Grasp planning and control

The source programs, fitted supports, object geometry, mass, friction, gravity and free joints come from `studio13`. The robot has seven arm joints and sixteen hand joints. The stock 95 mm palm length runs from the mounting surface to the finger roots. The iiwa mounting surface is the model's flange site. The thumb base search is bounded by 1.04 rad on the iiwa to clear the wrist. The fixed arm mount for each task and robot is chosen during planning. The CSV records its world pose.

A least-squares fit aligns three fingertip capsules with the object faces. The thumb opposes the index and middle fingers. A second fit opens each side by 7 mm. The ring finger stays clear. For the tall bowl, release is raised by 25 mm to clear the rim. The bottle grasp moves 30 mm toward the base to reduce the moment of its weight. The planner uses the original task clock, solves a new wrist path and interpolates 30 Hz arm samples by a clamped cubic spline. The hand's contact targets follow the original jaw closure schedule.

MuJoCo integrates at 960 Hz. The arm follows a prescribed trajectory. All fingers evolve dynamically under joint torques bounded by 0.45 Nm. The position servo uses gain 8 Nm/rad, damping compensation for the reference velocity and gravity compensation. Projecting desired normal loads of 1.2, 1.2 and 2.4 N through the three contact Jacobians gives the preload torque. This term scales with the fourth power of the closure fraction. The free object receives no external wrench or pose updates. The recorded normal loads are measured contacts.

| Condition | Contact placement | Preload | Task | Strict |
| --- | --- | --- | ---: | ---: |
| `no_preload` | Object-dependent | Off | 0/10 | 0/10 |
| `fixed_span` | 34 mm | On | 10/10 | 7/10 |
| `tripod` | Object-dependent | On | 10/10 | 10/10 |

Span measures the distance between the index and middle contact targets on one face. The object-dependent fit uses 62 mm for the stapler and bottle and 34 mm for the other objects. Six pairs therefore have identical span conditions. Among the four pairs that change, the fixed fit passes one strict test and the wider fit passes all four. These are reviewed plans for the five specified tasks.

## Scores and records

The terminal task test requires the object origin to rise above 50 mm, settle within 9 mm of the fitted goal with tilt under 5 degrees, have no finger load above 0.01 N for the last 384 substeps, maintain support over the last 320 substeps, and remain within 0.6 mm of its final position over the last twelve frames.

Strict scoring also requires all three normal forces above 0.01 N at every substep from the first lift frame through the last lower frame. Object drift in the hand frame must stay below 3 mm, and modeled overlap below 1.5 mm. Extra contacts and joint range violations fail the test. The shared grasp-center speed limits are 0.6 m/s and 1.5 rad/s. Arm joints must stay below 2.175 rad/s. Grasp centers must lie between 0.25 m and 0.80 m from the base and at least 10 mm above the support plane.

- `trials.csv` and `summary.json` give condition, task and strict counts, failure modes, forces, motion and timing. The acceleration ratio is a diagnostic against the source reference vector.
- `signals.csv` records the ten object-dependent preload replays at 30 Hz, including the arm, finger joints, object pose and normal loads. Object quaternions in this MuJoCo readback use labeled columns in scalar-first order.
- `forces_960hz.npz` contains the complete contact record for all thirty replays. Keys follow `{robot}__{id}__{policy}`. Each array holds index, middle, thumb and ring normal loads in newtons. Frame j corresponds to row 32j.
- `verification.json` reports a second forward-kinematics pass, checks the saved free-object poses and reads the recorded forces independently. `--save` also retains complete per-step commanded finger torques and frame-level states to reproduce this check.

## Camera azimuths for the ten nominal clips

The choices below frame each grasp in the workcell. Frame indices and the world-state clock stay fixed.

| Arm | Brick | Die | Stapler | Tape measure | Bottle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panda | 71° | 82° | 120° | 130° | 332° |
| iiwa 14 | 248° | 245° | 224° | 130° | 332° |
