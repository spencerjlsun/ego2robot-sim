# Experiment 5 • perturbation and frozen-policy evaluation

## Reproduction

Set E2R_EXPANDED to the unpacked motion directory containing manifest.json and the episode folders. Run from the project Python root, the directory containing studio12, experiments and sim. Use the Python packages listed at the repository root, MuJoCo 3.17.0 and a C11 compiler on Linux or macOS. The scripts write to results/study12/robust. Use an empty output directory for an independent rerun. A partial run resumes at complete files. The dynamics code uses MuJoCo's installed C library and headers.

```sh
python studio12/robust/check_knots.py
python studio12/robust/run_stress.py --workers 2 --mode fixed
python studio12/robust/run_stress.py --workers 2 --mode shifted
python studio12/robust/score.py --shifted
python studio12/robust/frozen_eval.py --workers 2
python studio12/robust/check.py
```

The first four commands operate on the current episode archive. The fifth evaluates a separate panel of five historical tasks. No external API calls are needed.

## Dynamics under perturbations

The three Hoyer tasks provide repeated, independently timed scenes with free payloads. From the newly generated clips of each task, sort by source identifier and take eight indices by rounding an evenly spaced grid from the first to the last index. Run every selected clip at its full duration and the original 960 Hz step. The C loop in replay.c reconstructs the clamped joint spline and the force-limited finger controller used by the source-view renderer. It prescribes the seven arm coordinates and lets the jaw joints and objects move in MuJoCo. The one-arm programs include inverse-dynamics compensation. The dual-arm programs use bias forces. The script first compares all stored qpos values to a fresh nominal rollout. The largest allowed component difference is 1e-5. The identifiers and hashes of the XML plus motion file appear in stress_summary.json.

The 30 Hz command knots and the 960 Hz sampled arm states represent the same times using different floating-point operations. In two contact-sensitive cases, resplining the samples changed the final roll of a free object. Two small knot files recover the original joint coordinates before interpolation. Their largest change to a sampled arm angle is 2.23e-15 rad. The check_knots script independently solves the original waypoint IK and verifies both tables. The restored coordinates apply to both controllers.

The default set is 24 trajectories and 30 draws per trajectory. Clip index i uses a NumPy generator seeded with 5000 + i. Each draw translates the payload by a uniform shift in [−10, 10] mm along each world horizontal axis. Both packing items move independently. In tray transport, the tray and both occupied items move together. A shared uniform factor in [0.8, 1.2] scales all free-body masses and inertias. Another in [0.65, 1.4] scales sliding friction on the finger geometries. Supports, goals, gripper timing and trajectory duration stay fixed.

The main experiment replays the unmodified commands. A paired condition repeats the first five draws from each of the 24 clips using the true translation at pickup. The compensator adds a quintic offset during approach. It removes that offset during the first horizontal transfer so the planned drop location remains fixed. Each hand follows its own item when packing. During transport, both hands share the tray correction. A per-frame Jacobian pseudoinverse and two residual iterations update the joint path. Mass and friction stay unknown to the compensator. All controller comparisons use the same 120 paired draws. The interval resamples clip means 10,000 times at fixed source recordings. Different clips of the same recording share visual conditions.

## Scoring

The task gate tracks the observed target conditions and release. The strict gate additionally checks pad force above 0.01 N through the transport windows, allowed robot contacts and at most 3 mm solver contact overlap. For the corrected path it checks joint limits, sampled TCP speed and workspace, FK residual and spline joint speed. The fixed path has already passed the motion checks in the episode package. These are disturbance tests with common endpoint predicates. The original reconstruction checks also include image-specific conditions.

* Packing requires both items supported in the bin, their final sides preserved, a rim clearance above 10 mm during transfer and low residual velocities. The footprint tolerance is 1 mm.
* Reorientation requires a lifted bottle, upright final axis, support inside the basket, a seated bottom and low displacement across the last 12 samples.
* Tray transport requires both objects aboard, an upright tray, clearance on each transfer, and stable support on the desk and after return. The horizontal goal tolerance is 9 mm and the yaw tolerance is 4 degrees.

The per-draw file keeps all failures and one row for each replay. The first three columns identify the clip, family and controller. Use id plus draw to match controllers. The field failure joins all unsatisfied predicates. The task field counts the outcome alone. The continuous field checks all required fingers at every relevant substep. The strict field combines the outcome and transport checks.

## Fixed feedback panel

The frozen folder contains 60 small networks and five historical simulation descriptions. The test uses the previous controller code at 25 Hz per action with the original held-out seeds 50000 through 50049. Four label regimes and three model seeds cross the five tasks. This contributes 3,000 closed-loop evaluations. The benchmark reads the frozen weights and does no optimization. The five fixture definitions stay constant across editions. The resulting rates describe these fixed tasks independently of the newly selected videos.

Each episode's first held-out trial is compared against the Python reference simulator. Frozen input hashes and parity diagnostics accompany the result tables. The policy contrast intervals resample test seeds and model seeds separately, preserving pairings across regimes at a fixed set of tasks. The primary endpoints are task completion and the combination of task completion with at least 98% IK success, no self-collisions or workspace violations, and nonnegative clearance when applicable.
