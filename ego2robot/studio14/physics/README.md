# Single-load controls and disturbance tests

Run from the repository root on macOS or Linux with a C11 compiler, MuJoCo 3.17.0, NumPy 2.2.6 and SciPy. The released archives supply the motions. These tests run offline.

```sh
cd ego2robot
export E2R_EXPANDED="$PWD/motion"
export E2R_EGO5="$PWD/results/extra_bundle"
python -m zipfile -e ../docs/Motion.zip "$E2R_EXPANDED"
python -m zipfile -e ../docs/Ego5.zip "$E2R_EGO5"
python -m studio14.physics.study
python -m studio14.physics.control
python -m studio14.physics.check
```

Each command accepts `--baseline`, `--dest` and `--raw`. By default the first two commands read the earlier comparison groups from `../paper/tables` and write fresh measurements to `results/study14/tables`, keeping raw arrays in `results/study14/physics`. The final command compares the fresh CSV rows against the published measurements and re-scores each new replay from the saved arrays. The results directory need contain only new or changed files. The merged report retains the previous dual-arm controls and frozen-policy evaluations.

## Contact and motion

The grasp audit reruns the [original point reprojection](../../studio12/control/measure_grips.py) on all 64 trajectories. Exclude four fixed-tool episodes. Require both pad normal loads to exceed 0.01 N. Each interval uses its first sample as an anchor in object coordinates. For every later sample compare the TCP with the anchor projected from the current pose, the preceding pose, or the initial pose. The recording-level estimate gives equal weight to each source video, including the five distinct new recordings.

The five single-load scenes add ten conditions apiece. Six translate the 14-frame opening ramp by ±7, ±14 and ±28 frames at 30 Hz while leaving all commanded arm joints unchanged. Three alter the wrist path while holding the jaw commands fixed. Direct interpolation follows the straight segment between grasp and placement and interpolates the orientation by the shortest rotation. Gaussian smoothing filters the scalar progress with a four-frame standard deviation and restores both endpoints. The fixed-clearance condition follows the planned phase timing and raises the TCP to 65 mm above its higher endpoint. The original trajectory serves both comparisons. Each alternative path uses Panda inverse kinematics. The timing controls and the path controls share one planned reference per episode.

The single-load placement metric checks the final pose, release and stability independently of lift. Task completion also requires the payload origin to rise above 50 mm. The pose tolerance is a 9 mm Euclidean ball around the fitted goal and less than five degrees of tilt. Require displacement under 0.6 mm from the final position during the last 12 observations, no remaining finger load above 0.01 N over the last 384 physics steps and continuous support above 0.01 N from the target floor or bottle table over the last 320 physics steps. Strict success adds both pad loads above 0.01 N from the first lift sample through the last lowering sample, no unexpected robot contact, overlap at most 3 mm, and valid kinematics. Early release can miss the specified contact interval even when the load lands successfully.

## Disturbances

The [original draws](../../studio12/robust/stress.py) continue with seeds 5024 through 5028 in the order brick, die, stapler, tape measure and bottle. Each scene receives 30 independent draws of ±10 mm horizontal translation per axis, mass and inertia scale in [0.8, 1.2] and sliding friction scale on finger geoms in [0.65, 1.4]. Support geometry and goals remain fixed. The [Jacobian compensator](../../studio12/robust/compensate.py) receives the exact translation on the first five draws of each scene. The correction fades in during approach and out during transfer or turning. Commands prescribe seven arm coordinates. The force-limited fingers and payload evolve at 960 Hz. The C loop accumulates separate support forces at each step. The nominal replay must agree with the archive within 1e-5 in every position component.

All five new scenes form the `single` group. The original 24 scenes retain their task-specific predicates and seeds. Merged comparisons use 29 clips with 30 open-loop draws and five paired draws each. We reuse the [original paired bootstrap](../../studio12/robust/score.py) with 10,000 resamples of whole clips, conditional on the source recordings. The known-offset condition isolates pickup registration. In the separate inference study, `simulate(id, dx_m, dy_m)` instead perturbs the grasp while keeping the object at its nominal position. Registration errors beyond 80 mm use the original out-of-range rule.
