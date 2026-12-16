# Ego2Robot · Source-view collection
Jianli Sun · Institute of Automation, Chinese Academy of Science

## Coverage

All 135 local clips were decoded, totaling 51,589 frames. Their file digests match the corpus manifest. The collection uses selected intervals from 58 of 130 public ego clips, both YouCook2 clips and all three local demonstrations. Six neighboring factory clips describe one uninterrupted sequence. Two shots from a single batter clip produce separate outputs. These choices yield 59 distinct robot trajectories from 63 source clips. The recording sessions contain repeated task variants. Split by source recording for evaluation.

| Task group | Outputs | Newly generated | Replayed |
|---|---:|---:|---:|
| Sponge and tube | 19 | 18 | 1 |
| Loaded tray | 15 | 14 | 1 |
| Bottle transfer or reorientation | 16 | 16 | 0 |
| Whisking | 3 | 3 | 0 |
| Cap removal | 2 | 0 | 2 |
| Surface contact | 2 | 0 | 2 |
| Drawer and fruit | 2 | 0 | 2 |

The four reference replays are drawer, fruit, pack and return. Four further replays use archived arm programs for a loaded board stroke, a two-pass bore operation and two bottle caps. The eight controllers were re-executed and their joint states checked against the archived renders. Their robot RGB is retained. The white cap uses a new common frame map for its source video and trajectory, anchored to the visible separation around frames 450–455. The left video is sampled at robot time and may repeat or skip source frames. The original recordings remain in the project corpus.

## What to open

- Open index.html in the local collection to filter paired movies by task, search for YouCook2 or jump to first contact. Each clip directory also contains separate human and robot videos. Ego2Robot.mp4 presents all episodes with frame indices, phase, TCP positions and contact labels. chapters.json uses a 30 Hz presentation clock.
- screening.csv lists the source decision, reason, selected local interval, output IDs, file digest, license and origin. episodes.csv has one row per robot trajectory. The 72 skipped clips combine 17 excluded tasks, 18 moving workspaces, 12 deformation cases, 13 fine-contact problems, 9 hidden transitions and 3 material changes.
- Motion.zip contains model assets, episode files, audit tables and an offline checker. Source.zip contains the reconstruction and review code. The motion package can be verified independently. The generation scripts use the existing project tree and its local source media.
- Original media retains its source terms. The YouCook2 examples are local research material. See provenance.json and screening.csv for attribution.

## Method

The survey decodes the corpus and identifies abrupt image changes. Source programs from Astra Max propose the active objects, relative motion, contact order and ambiguity. They are hypotheses. Visual inspection, source landmarks, fitted geometry and physical replay determine the exported action. The 61 program requests include two candidates subsequently skipped. Proposals can span a different interval from the final selection. The batter proposal covers the second shot, with the first shot fitted separately. The saved proposals support inspection of the original interpretation.

The virtual camera stays fixed to the work surface. A source plate retains non-interactive objects and surroundings. Patches from the same sequence or local filling remove human hands and duplicate payloads. Only the interacting bodies and required supports enter the contact model. Monocular scale, depth, mass, surface properties and hidden geometry are estimated. Both grippers retain the standard Panda geometry. The hand can obscure the payload. The sponge is approximated as a rigid body.

The 16 bottle transfers cover eight upright carries and eight side-to-upright turns. The mean initial bottle landmark discrepancy is 9.23 pixels in the 960 × 540 images. The 14 new loaded-tray examples include 12 round trips and two transfers that end at the first set-down. The median sponge-center discrepancy at the fitted tabletop view is 15.96 pixels. Tube orientation in 04080 is closer to parallel with the sponge than in the recording. These image statistics describe the fitted frames. The pick measurement table reports visible-color overlap separately from geometric fit.

In the controlled tray test, independently interpolating the two wrists interrupted at least one pad force in 3 of 14 transfers. Moving both wrists with the shared tray transform preserved contact in 14 of 14. The threshold is 0.01 N at any 960 Hz transport substep. Maximum contact overlap changed from 1.583 to 0.573 mm. See audit/tray_wrist_feedback.json for the paired settings.

The surface tasks measure a single loaded wiping stroke and two loaded arcs inside a bore. The bore replay references the full 1,972-frame original. Six clips cover frames 0–1949 and the continuous source supplies the remaining 22 frames during withdrawal. The last source image is held for 40 robot frames. The short bottle and tall bottle programs end after cap separation. No cap set-down is required.

YouCook2 uses batter frames 0–107 and 108–196, plus egg frames 97–170. The fixed whisk stirs 144 planar particles. Tool contact, containment, material redistribution and the final tip height are checked. A procedural surface illustrates the motion. Viscosity, splashing and egg cracking are outside the measured outcome.

## Motion format and checks

Each motion.npz stores time-major numeric arrays and strings with no Python objects. Load with numpy.load and allow_pickle=False. The arm axis follows task_analysis.json. A single Panda uses one arm, and paired arms use left then right. The keys joints_rad, joint_velocity_rad_s, gripper_setpoint_m, gripper_width_m, contact_flag, bilateral_contact, eef_xyz_base_m, eef_quat_xyzw_base, eef_xyz_world_m, eef_xyz_cam_m, source_frame_idx, objects_xyz_world_m and objects_quat_xyzw_world are shared. qpos and qvel are MuJoCo state vectors in the joint order of scene.xml. Raw free-joint rotations use MuJoCo order wxyz. Explicit pose fields use xyzw.

The TCP frame uses the actual hand site. Base X points forward, Y left and Z up. The camera uses OpenCV right, down and forward. camera.json gives the arm mounts and world-to-camera transform. Contact denotes the relevant hand or tool interaction. A fixed-tool contact is distinct from opposed-pad contact. The CSV has one row per arm per frame and the JSON has one record per robot frame. Each motion correction interval uses source seconds. The episode files include source-frame indices local to each clip, except the long bore recording.

The export has 21,780 frames, 36,274 arm samples and a duration of 763.33 s. One bore sequence uses 15 Hz and the other 58 use 30 Hz. Every stored state was loaded in MuJoCo and checked against the exported base, camera and object poses. The full simulations cover 730,939 integration steps. Peak sampled linear, angular and joint rates were 0.563 m/s, 1.476 rad/s and 2.088 rad/s. The maximum simulated contact overlap was 2.204 mm. This includes compliant pad contact. The commanded opening stays within 80 mm. The largest measured finger separation was 80.0013 mm, within the numerical tolerance of the joint limit. Each of the 177 source, robot and paired movies was decoded in full. The peak mean image difference between a source frame and the corresponding human video frame was 2.01 on a 0–255 scale after area downsampling to 128 × 96.

Run the following from the extracted motion package. The optional media check takes the directory containing the complete videos.

```sh
python verify.py .
python verify.py . --media
```

## Generation usage

The generation receipts report 459,475 uncached input, 3,328 cached input and 121,352 output tokens from 61 metered Astra Max requests. At USD 8, 0.40 and 40 per million respectively, the total is 584,155 tokens and an estimated USD 8.53. A further 75 HTTP 503 responses returned no usage record. The production interval lasted 1,222.6 seconds including concurrent work and revisions, from the batch marker to the last accepted render or source remap. API request times overlap. generation.json and audit/generation_receipts.csv record the basis of the estimate.
