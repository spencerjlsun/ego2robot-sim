# Earlier scene-registration and mobile replay protocol

Run this independent audit with Python 3.10+, MuJoCo 3.17.0, SciPy, NumPy, OpenCV and the project’s V8 simulation code.

```sh
python -B ego2robot/legacy_mobile/replay.py --outputs "$ORIGINAL_OUTPUTS"
```

Run from the repository root with `ORIGINAL_OUTPUTS` pointing at the outputs directory of the original research archive. The code defaults to the bundled V8 robot models and writes to `ego2robot/results/`. The separate archive is required for the original media and trajectories. The audit reads the following files without changing them.

- `english/Motion.zip`, `english/Ego2Robot-LaTeX.zip`, `english/SHA256SUMS`, `english/verification.csv` and the 39 robot clips in `english/site/`
- `expansion/06_nav/base_trajectory.json` and `expansion/06_nav/aria_motion.npz` from the Project Aria replay
- `suite/05_mobile_pick/scene.xml`, `suite/05_mobile_pick/eef_trajectory.json`, `suite/05_mobile_pick/ridgeback_assets/` and `suite/panda/model/assets/` from the Ridgeback and Panda archive

The audit checks the archive digests and motion clocks, verifies the source and decoded frame counts, and recomputes mean Euclidean pixel errors from the published landmarks. There are six fitted points across four cases and eight held-out fixture points for insertion. The two drawer cases share a recording. The extension has 257 additional simulated frames. Primary case clocks count once per case.

Wheel rates drive the navigation replay at 300 Hz. A separate mecanum integration checks the recorded pickup base motion. A 960 Hz MuJoCo run then follows the original clamped base and arm splines and force-controlled fingers while the three glasses move freely. It checks both pad forces, glass order, object tilt, tray support, loaded travel and the two published time series.

For arm geometry the script also applies the archived joint vectors to the current native Panda models and compares their poses against the archived tool targets. Each arm uses its local mount frame. The mobile pickup uses the full mobile Panda in world coordinates. The old tool frame lies 102.9 mm along the hand axis and the current frame lies 103.0 mm along that axis. Both definitions are unchanged. Position and angular tolerances are 1 mm and 0.01 rad. The native check also applies arm joint limits.

The output contains `legacy_mobile.json` and six CSV tables for the cases, views, landmarks, native joint checks and two mobile traces. Timing covers one complete audit. The API totals in the archive are historical. This rerun sends no API requests. These results belong to the earlier protocol and remain separate from the main cohort.
