# Full-arm and installation views

Run these commands at the repository's Python source root, alongside `studio13`, `studio14` and `studio15`. Use the environment in [the Allegro experiment](../../studio14/hand/README.md) with MuJoCo 3.17, OpenGL, NumPy, SciPy, OpenCV and imageio-ffmpeg. Rendering works offline.

## Full-arm replay

```sh
python studio14/hand/run.py --out results/hand --save results/hand_runs --workers 3
python studio14/hand/verify.py --out results/hand --save results/hand_runs
python studio15/wide/wide.py
python studio15/wide/check.py
python studio15/wide/ablation.py
```

The first two commands generate and check the underlying 30 physical trials. The ten full-arm videos replay the nominal tripod trials directly at 30 Hz. Each robot and task uses one fixed camera. Its distance and target come from the projected corners of the robot and payload geometry bounds across all frames. The worktop finish, mounting marks and height-dependent soft shadows are display layers. They have no contact geometry. The recorded base, 23 joint angles and seven free-body pose coordinates determine each rendered frame.

`wide.py --robot panda 1` renders just the die. The indices 0 through 4 refer to the brick, die, stapler, tape measure and bottle. Use `--preview` to compare alternate viewing angles. The videos go to `results/study15/videos` and camera records to `results/study15/wide`. The independent check validates hashes of the state arrays and movies, measures stream lengths and tests the recorded image margins. When close-ups and source views are available together, pass their directory to `check.py --siblings DIRECTORY` to check all three clocks. The released films have a minimum 37-pixel full-arm silhouette margin across 2,552 frames. Local GPU and codec versions can affect video hashes.

`ablation.py` uses the Panda die trajectory from the no-preload condition and the matching 82° close-up camera for the control comparison.

## Installation diagnostics

```sh
python -m zipfile -e ../docs/Ego5.zip results/extra_bundle
python studio15/wide/diagnostic.py
```

Adjust the archive location to the published Ego5 download if needed. The extracted directory must contain `dice-15494/fit.json`, `stapler-8135/fit.json` and their respective `state.npz` files. The script uses the original camera and the plates from `studio15/source`. Results appear in `results/study15/diagnostic`, separately from the nominal trials.

The first screen tests 19 IK seeds at the original mount and grasp using 19 time samples. A candidate passes the preliminary speed screen when the largest interval-average joint speed is at most 2.2 rad/s. The visibility proxy intersects the segments from the camera to the load center and three fingertip centers with the iiwa collision spheres. All sampled feasible candidates had an intersection. This finite search leaves other postures unexplored.

The second step replays two reviewed alternatives. Each changes the arm mount and swaps which opposed object face receives the thumb. Task timing, contact span, hand geometry, force controller and object dynamics remain fixed. The 960 Hz simulation, strict scoring and 30 Hz joint records are regenerated. To measure arm occlusion, two segmentation passes at each frame retain the same hand and load, with the arm links visible in only one pass. The table counts frames where the arm removes at least one visible load pixel. Finger self-occlusion remains possible. The movie always shows the full model from the source camera.

| iiwa task | Nominal | Alternative | Minimum visible load area in alternative | Final offset |
| --- | ---: | ---: | ---: | ---: |
| Die | 242/248 | 0/248 | 331 px | 2.13 mm |
| Stapler | 193/248 | 0/248 | 1,437 px | 1.57 mm |

The script saves `summary.json`, each calibrated mount in world coordinates with yaw in radians, two state archives in `states/iiwa`, image statistics in `stats` and source-view movies in `videos`. Both alternatives pass the strict dynamics gate. Their outcomes are excluded from the paired experiment totals.
