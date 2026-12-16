# Robot transfer and camera registration

The unit of analysis is a complete source-view trajectory. All 59 outputs enter the motion tests. There are 23 single-arm and 36 dual-arm trajectories, covering 21,780 frames. The contact test uses the 16 bottle transfers on one recording. Each score uses the same frame interval across its paired conditions.

## Reproduction

Use Python 3.10, MuJoCo 3.17.0, NumPy, SciPy and a C++17 compiler on macOS or Linux. The repository supplies the robot models in `assets/robots` and the MJCF composer in `sim/embodiments.py`. Extract the collection's motion bundle and set `E2R_EXPANDED` to its root containing `manifest.json`, `model` and the 59 episode directories. Run from `ego2robot`.

```sh
export E2R_EXPANDED=/path/to/extracted/motion
python studio12/transfer/measure.py --workers 3 --save
python studio12/transfer/station.py --workers 3 --save
python studio12/transfer/bottles.py --workers 3 --save
python studio12/transfer/verify.py
```

All four programs also accept `--source` and `--out`. Use the same output directory for each step. By default, results go to `results/study12/transfer`. The temporary shared library is built against the imported MuJoCo package. The `--save` flags retain intermediate states for the Python checker. No video, credentials, or paid calls are needed for these experiments. Floating-point contact trajectories and wall times can vary with the platform.

## Motion on a different robot

Each shoulder retains its measured position and mounting orientation. For a two-arm sequence both arms change to the target model. The four systems are the source Panda, the KUKA LBR iiwa 14 with a Panda hand, UR5e with Robotiq 2F-85 and a Panda arm with the Allegro hand. The Panda and iiwa tool site is 102.9 mm along hand Z. The other two end-effector sites are defined in their MJCF. The two-finger opening drives the Robotiq linkage and a bounded Allegro finger synergy. The motion test uses the repository's collision geometry for the arms, hands and work surface.

The fixed protocol checks the saved Panda states directly. Other systems solve damped geometric Jacobian IK from home, seeding each subsequent frame from the last solution. A constant half turn about local Z can exchange the two pads for the whole trajectory on symmetric grippers. The paired planning variant adds reverse seeding, independent pad exchange for a pair of hands, and alternative elbow seeds on redundant targets. A speed-only failure may use up to 1.5 times the original duration. No accepted alternative needed extra time in this run.

Pass requires every TCP sample to track within 1 mm and 0.01 rad. The common comparison envelope limits linear speed to 0.6 m/s, angular speed to 1.5 rad/s and arm joint speed to 2.175 rad/s. Each base-relative radius must stay between 0.25 and 0.80 m and height must stay at least 0.01 m. The model joint limits apply. Self, inter-arm and work-surface overlap must stay within 1 mm. This test measures movement feasibility. Free-body contact is evaluated separately below.

At the fixed installation, 124 of 177 changed systems achieved all-frame IK. Adding the other checks left 74 passes. The planning variant yielded 76. All 59 Panda references passed. The station sweep moves each iiwa mount rearward along its own X axis and reruns fixed-clock IK at each position. The mount stays fixed during a trajectory. Object, camera and target TCP poses remain unchanged.

| Setback in mm | All-frame IK / 59 | All motion checks / 59 | Bottle motion / 16 | Bottle motion and contact / 16 |
|---:|---:|---:|---:|---:|
| 0 | 10 | 10 | 4 | 4 |
| 50 | 35 | 21 | 12 | 12 |
| 100 | 54 | 36 | 12 | 12 |
| 150 | 54 | 36 | 13 | 13 |
| 200 | 54 | 36 | 16 | 15 |

## Contact transfer

The dynamic experiment loads each bottle scene and repeats the Panda control. It then replaces the seven links with the iiwa 14 chain, attaching the original hand at the model's flange site. Basket, bottle, source pad geometry, table, 30 Hz command schedule and camera registration remain fixed. MuJoCo integrates at 960 Hz. Arm servos prescribe a clamped cubic trajectory, while the fingers use the original force-limited control with a 14 N command bound. The bottle remains a free body. The experiment runs every trial including infeasible IK solutions and counts an infeasible path as a combined failure.

Each pad must transmit over 0.01 N throughout lifting, transport and lowering. The grasp drift must stay under 3 mm, with at most 3 mm simulated contact overlap and no unexpected robot contacts. The bottle origin must rise above 113 mm, then reach the basket floor at 4 ± 1 mm. Final horizontal tolerances are 53 mm in X and 103 mm in Y around (521, 0) mm. The last 0.4 s require continuous support and release. The last 12 poses must have vertical axis Z above 0.999 and displacement under 0.5 mm from the final pose. The Panda reproduced all 16 controls. With a 200 mm setback all 16 iiwa trials reached the terminal predicate, but one lost pad pressure for four substeps and had unintended contact. Only 15 passed the combined criterion.

## Known XY offset

Every trajectory receives 30 independent offsets, uniform over ±10 mm per horizontal axis, from PCG64 with seed 62000 plus the zero-based index in sorted episode order. One draw translates the entire work path. The baseline keeps the saved arm states. The other condition is given that offset and solves each frame with its own nominal state as the seed. Both share the same clock, mount, fingers and orientation. This controlled test measures the benefit of correcting a supplied offset. It does not estimate the offset from pixels. Fixed states passed 19 of 1,770 draws, re-solved states passed 1,770. The median path RMS translation error changed from 8.109 to 0.039 mm.

## Output files

- `transfer.csv`, `registration.csv` and `summary.json` report the robot changes and paired XY shifts. `times.csv` gives per-trajectory worker times for these tasks.
- `station.csv` and `station.json` report all 295 iiwa installation trials. `bottles.csv` and `bottles.json` report all 96 dynamics trials. Coordinates are in metres and contact loads are in newtons.
- `xyz_ranges.csv` records the observed source task TCP and object bounds. `verification.json` checks source hashes, paired draws, physical outcomes and the stored FK and overlap results through a second MuJoCo Python pass. Publication tables can omit the regenerable `states` cache.
- The verification report samples 11 source recordings with replacement 10,000 times, retaining all windows and trials within each recording. Each bootstrap replicate uses the pooled pass-rate difference. The older trajectory-level resampling rule remains in `summary.json` for comparison.
