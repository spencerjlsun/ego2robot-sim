# Arm and hand transfer on 64 trajectories

The study follows a matched trajectory through four substitutions. The source Panda provides a control for every trial. There are 28 single-arm and 36 bimanual trajectories, 23,056 synchronized frames and 37,550 individual arm poses. Bimanual trials replace both robots together.

## Reproduction

Use Python 3.10, MuJoCo 3.17.0, NumPy, SciPy and a C++17 compiler on Linux or macOS. The optional figure also uses a MuJoCo renderer, OpenCV and Matplotlib. Run from the repository root. Choose a fresh work directory for the index and state traces.

```sh
python -m zipfile -e docs/Motion.zip runs/original
python -m zipfile -e docs/Ego5.zip runs/additional
python ego2robot/studio14/transfer/reproduce.py \
  --source runs/original --extra runs/additional \
  --work runs/transfer-work --out runs/transfer-results --workers 3 --figure
```

The two archives supply all motion and calibration inputs. Remove `--figure` for headless numerical evaluation. The runner rebuilds the tables, writes state arrays under `runs/transfer-work/states`, and optionally saves the matched illustration under `runs/transfer-work/figure`. No inference calls are needed.

## Comparison

The control uses saved Panda joints. A damped Jacobian solver follows the same world targets, station and clock on the four substitutions. Consecutive frames use the previous joints as the initial guess. Symmetric grippers may swap opposing pads by a constant half turn. Replanning tests reverse seeding, different elbow seeds for redundant arms and independent pad exchange in paired trials. Time scaling is permitted for a speed-only failure up to a factor of 1.5. All accepted plans here retain their original clock.

Each arm must track every target within 1 mm and 0.01 rad. A motion pass further requires valid joint limits, TCP speed at most 0.6 m/s, angular speed at most 1.5 rad/s and arm joint speed at most 2.175 rad/s. The base distance remains between 0.25 and 0.80 m and height at least 10 mm. Self, inter-arm and support overlap may reach 1 mm. The test uses the collision geometry of the released robot models.

| Configuration | All-frame IK | Motion | Replanned motion |
|---|---:|---:|---:|
| Panda and Panda hand | 64 | 64 | 64 |
| KUKA iiwa 14 and Panda hand | 11 | 11 | 11 |
| UR5e and Robotiq 2F-85 | 64 | 57 | 57 |
| Panda and Allegro | 59 | 13 | 15 |
| KUKA iiwa 14 and Allegro | 25 | 0 | 0 |
| Four substitutions | 159/256 | 81/256 | 83/256 |

The iiwa and Allegro assembly mounts the 95 mm palm on the iiwa flange 45 mm from the link 7 origin. The arm has seven joints and the hand has sixteen. The direct baseline maps gripper opening to the same joint synergy and nominal tool site used on Panda and Allegro. Each side in a paired trial uses the released Allegro right hand. The visual meshes use the repository's local proxies.

## Grasp frame

The direct mapping puts the proximal thumb against the iiwa wrist collision sphere on every trajectory. Peak overlap per trajectory ranges from 2.86 to 3.53 mm. Limiting only the first thumb joint to 1.0 rad clears that pair and yields 7 motion passes.

The tripod fit estimates the aperture from the median width during opposed contact, or the median width if no bilateral contact is recorded. It rounds that value to the nearest 0.5 mm. Bounded least squares positions the index and middle fingertips 17 mm either side of the grip centreline and the thumb opposite them. The model uses a 12 mm pad radius and allows 7 mm of extra opening per side. The upper bound for the iiwa thumb base is 1.015 rad before the optimizer's joint margin. Each arm tests the two assignments of the thumb to opposing faces. The fit maps the same target pose to a palm pose, solves arm IK and transforms the measured pose back to the opposition frame for scoring. Hardware geometry, installation and timing remain fixed.

| Allegro arm | Direct motion | Tripod motion | Tripod motion on added clips |
|---|---:|---:|---:|
| Panda | 13/64 | 30/64 | 5/5 |
| iiwa 14 | 0/64 | 15/64 | 4/5 |
| Combined | 13/128 | 45/128 | 9/10 |

The paired difference is +25.0 percentage points. A 10,000-draw cluster bootstrap over 16 source recording groups gives a 95% interval of [13.18, 66.67] points. The comparisons cover kinematics and clearance. The separate [contact study](../hand) follows force and motion during lifting and release. Figure generation takes frame 98 of the die transfer and computes a cross section through the link 7 sphere centre, proximal thumb box centre and nearest corner. The cyan wireframe marks the target. The signed separation agrees with MuJoCo's geometry distance.

## Registration and installation

Every trajectory receives 30 paired planar offsets, drawn uniformly over ±10 mm on each axis. A PCG64 generator uses 62000 plus the original sorted index, then 62059 through 62063 for the sorted additions. Fixed joints pass 22 of 1,920 draws. Resolving from each original frame with the supplied offset passes all 1,920. Median path RMS error falls from 8.127 to 0.039 mm.

The iiwa station sweep moves each base along local negative X. The 16 original bottle placements and five added objects also run free-body physics at 960 Hz. The commanded arms follow clamped cubic interpolation and the fingers use a 14 N force bound. We keep failed kinematic tracks in the denominator. The combined criterion requires motion and the task's original contact and final-state checks.

| Setback in mm | Motion on 64 | Bottle motion and contact on 16 | Added motion and contact on 5 | Pooled on 21 |
|---:|---:|---:|---:|---:|
| 0 | 11 | 4 | 1 | 5 |
| 50 | 24 | 12 | 3 | 15 |
| 100 | 39 | 12 | 3 | 15 |
| 150 | 40 | 13 | 4 | 17 |
| 200 | 40 | 15 | 4 | 19 |

The [original bottle protocol](../../studio12/transfer) requires the basket-specific final pose. The five additional trials require continuous opposing force above 0.01 N from lift through lowering, under 3 mm of slip, overlap below 1.5 mm and no unexpected contact. The load must rise above 50 mm and settle within 9 mm of its fitted target at less than 5 degrees tilt. Support continues for the last 320 substeps, opposed grip remains absent for 384 substeps and the final 12 frames stay within 0.6 mm of the terminal pose.

## Evidence

[The combined tables](../../../paper/tables/transfer) contain paired motion and registration results, station sweeps, bottle and additional free-body trials and the hand posture ablation. The file `summary14.json` aggregates them. The independent Python readback in `check.py` evaluates all 230,560 saved transfer frames against the C++ solver, including joint-derived poses and contact distances. Final program wall times include verification. The original iiwa film receipt describes a separate media export.
