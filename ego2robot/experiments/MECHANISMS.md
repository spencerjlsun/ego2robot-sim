# V8 mechanics and sensitivity experiments

Run from the study root after Experiment 1 and the native replay export. Use the same Python environment and MuJoCo assets as the main benchmark.

```sh
python experiments/run_exp3_correction.py
python experiments/run_exp5_robustness_policy.py
python experiments/run_native_sensitivity.py --cohort all
python experiments/verify_policy_numerics.py
python experiments/verify_mechanisms.py
```

The scripts recompute every trial from the current study. For staged production, run the Experiment 5 script with `--stage policy`, then `--stage stress`, and finally `--stage merge`. Each stage fingerprints its selected specifications, compiled commands and initial joint vectors. A changed input invalidates the corresponding stage during consolidation. Set `EXP3_WORKERS`, `EXP5_WORKERS` or `--workers` for the native script to control parallelism. Individual stages can be audited with `verify_mechanisms.py --studies 3`, `--studies 5` or `--studies native`. The complete audit writes `results/mechanism_checks.json` and derives the trial-level CSV tables from the raw files. Runtime JSON records elapsed wall time and incremental use of the conversion API. These local replays use the selected interpretation from Experiment 1.

## Mechanism controls

Each of seven mechanisms has three trials. The control frequency is 25 Hz and the final settling interval is one second. The three trajectories share reset state and horizon within an embodiment. Direct mapping interpolates the inferred hand and base coordinates. The Gaussian baseline applies a filter with a standard deviation of three commands. The third trajectory uses the mechanism-specific controller.

The cap experiment instead compares closed and open jaw resets with a continuous Allegro tripod gait. The Allegro trial has a separate embodiment and horizon. Cap contact counts the driving hand alone. Wrist resets count contiguous reverse strokes in the command sequence. The cabinet clip supplies a bottom-hinge transfer case. The insertion and bore stations include the controlled twin-pin gauge. Native replays below use the registered end effectors.

Signed insertion depth is measured from the rim. Engaged depth also requires the largest lateral tip offset to be at most 1 mm. For the drawer and hinge, the simulation records the peak net load orthogonal to the instantaneous handle tangent. Board coverage counts activated sites on a 30 × 30 surface grid, while bore coverage counts touched rim facets out of 24. Tray support requires simultaneous contact by both arms.

- `exp3_correction.csv` contains one result per trial.
- `exp3_traces.csv` stores insertion, cap and tray observations at simulator frequency. `exp3_aux_traces.csv` stores the other four mechanisms. Samples correspond to the pre-integration instant. The contact threshold is 1 mN.
- `exp3_summary.json` includes reset hashes, command counts, raw metrics and worker times.

## Perturbation and imitation

The stress test fixes three source IDs for each of eight embodiments before evaluation. Every selected source contributes 30 draws, including sources with a failed nominal replay. It replays the same commands and robot start pose under 30 independent parameter draws per scene. The seed is 5000 plus the zero-based index in `STRESS`. The object displacement is uniform within ±10 mm on each horizontal axis, with a common mass and inertia multiplier in [0.8, 1.2] and finger friction multiplier in [0.65, 1.4]. Fixed workpieces respond to position changes only. Each trial uses the task predicate in `sim/physics_verifier.py`.

The imitation experiment uses one source for each of five tasks. For every task, the four training sets contain a single direct example, a single corrected example, the first 10 accepted perturbed demonstrations or the first 25 accepted perturbed demonstrations. The perturbed sets exclude the nominal example. Direct examples are retained regardless of success. Corrected demonstrations must pass their task, solve at least 98% of IK commands, and have zero self-collision events. Training samples start at seed 10001. Draws vary object position, friction, a shape dimension and the task goal. The drawer and insertion goals vary travel and seat depth.

A two-layer tanh model with 64 units per layer predicts changes in TCP positions, yaw, finger and mobile base state, where applicable. Inputs include those measured states, relative object and target positions and a 32-dimensional phase representation. Adam runs for 1,800 updates with training-set normalization. For each training seed (19, 43 and 97), the resulting policy is evaluated from the same 50 held-out draws (seeds 50000 through 50049). Test episodes supply an initial pose and duration from the task compiler. The policy receives state feedback at 25 Hz. Success uses the task predicate. Final error is Euclidean payload displacement from the target, or the largest distance from a pin to its intended seat in the insertion test. Standard deviations use the population convention across the three training seeds. The 3,000 rollouts measure generalization to new parameter draws of those five tasks. The randomized mobile target uses the same rigid transform as the scene compiler, including the measured terminal yaw.

A second, motion-valid outcome requires task success, IK at 98% or more of the commands, no self-collisions or workspace violations and nonnegative obstacle clearance where obstacles exist. This criterion also appears in the contact study. Clearance cells stay blank for scenes without registered obstacles.

An optional C routine executes the original MuJoCo steps, control interpolation and contact instrumentation. The Python implementation supplies the original IK, state feedback and task predicates. Every scene first runs through both paths and must yield identical logged joint vectors and matching metrics before acceleration. A second comparison checks the first perturbed replay and the first held-out policy rollout for enabled scenes. These checks retain the same denominator. Set `E2R_ACCEL=0` to execute all trials with the Python implementation. A missing compiler automatically selects Python.

- `exp5_robustness.csv` and `exp5_stress_trials.csv` contain aggregated and per-draw results.
- `exp5_policy.csv`, `exp5_models.csv`, `exp5_demonstrations.csv` and `exp5_closed_loop.csv` contain per-regime, per-model, per-candidate and per-rollout records.
- `exp5_runs/` contains raw measurements, training arrays and the fitted NumPy weights. The audit regenerates each stress perturbation, checks training and test split membership, verifies all 60 weight hashes are distinct and recomputes every reported mean.

## Native registration sensitivity

The primary set contains the fixed 32 episode IDs in `native_primary_ids.txt`. The extended set includes all 135 IDs from the current corpus manifest. Each source contributes 30 paired draws. Primary IDs keep the same seeds and responses in both tables. The `--cohort primary` option runs only the primary set. The optional `--watch` mode begins each case after its fresh `validation.json` appears and requeues any case changed before completion. Runtime uses the union of active simulation intervals. One world-frame XY translation is sampled independently and uniformly within ±10 mm per axis, then applied to the complete object path and associated tool targets. All arms share the same offset. Each pair compares replaying fixed joint positions with solving IK from the recorded joint vector at each frame. The solver uses at most 20 updates, targeting 0.1 mm and 0.001 rad. The base trajectory, finger states, mounting transforms, orientations and 20 Hz clock stay fixed.

The outcome is kinematic feasibility across every frame and arm. The checks use measured forward kinematics in both base and world coordinates. Translation and rotation residuals must remain within 1 mm and 0.01 rad. The velocity ceilings are 0.6 m/s, 1.5 rad/s and 2.175 rad/s for arm joints. Reach must remain in [0.25, 0.80] m and height at least 0.01 m above each mount. Joints must respect their limits. Native self, inter-arm and table overlap must remain within 1 mm. Objects are scripted. The test isolates sensitivity to scene registration under those constraints.

`native_sensitivity_runs.csv` contains both responses for every paired draw. `native_sensitivity.csv` stores source-level aggregates and hashes of the relevant native replay arrays. `native_sensitivity_summary.json` provides counts, median path RMS error and the paired difference in pass proportion. A 95% percentile interval resamples the episode-level differences within each cohort with replacement (10,000 replicates, seed 31047). Repeated draws from a clip stay grouped. Extended tables use the `native_sensitivity_all` prefix. Nominal failures remain in both populations.

### Numerical replication

After policy fitting, run `python experiments/verify_policy_numerics.py` in the same numerical environment. This separately repeats all 108,000 Adam updates on the stored demonstrations. It checks each matrix product, gradient tensor, first moment, second moment and model tensor for finite entries. The audit compares all saved model arrays exactly and checks a subset of training and inference products against independent unoptimized Einstein summation. The audit JSON separates reported arithmetic status flags from actual non-finite output tensors. It also records the elapsed verification time.
