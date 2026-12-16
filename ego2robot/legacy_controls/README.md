# Original 960 Hz controls with V8 Panda readback

These scripts rerun the dedicated cap, terminal and repeated-packing controls. They use the same V8 Panda asset folder as the main experiments. The 67 mesh digests in `panda_mesh_sha256.json` must match. The three scene files preserve the original fixture dimensions, force-limited finger servos, contact pads and object physics. Each servo follows the commanded arm joint spline. The task object responds to simulated contact. The terminal carries its own pins.

Run from the repository root with the study environment. The output directory is `ego2robot/results/`.

```sh
python ego2robot/legacy_controls/run_fixtures.py
python ego2robot/legacy_controls/run_packing.py
python ego2robot/legacy_controls/audit.py
```

The first command reconstructs three XML scenes from the current stock Panda MJCF and solves the packing path from the 20 annotated packing events. It requires only the original task annotations, the controller source, and the registered meshes. Scene XML, packing motion and operation tables are generated files. The generation record fingerprints all inputs and products. The fixture and packing runners may then execute concurrently. Set `PACKING_WORKERS` to change packing parallelism. The audit recomputes V8 forward kinematics and writes `results/legacy_controls.json` after both simulations finish. The summary measures elapsed simulation time by the union of active intervals and lists verification time separately. All four scripts are offline.

## Cap

`cap/anchors.json` contains the timing and separation landmarks. `cap_task.py` prescribes two 112° wrist strokes. A passive spring and damper guide with a 6 mm lead disengages at 201°. The key comparison holds 366 joint poses per arm fixed at 30 Hz and changes only the right jaw command on the reset. The hashes in `legacy_controls_cap.csv` check equality of both arm paths. Two additional 300-frame timing variants retain the original controller study. Results distinguish physical object outcome and the complete predicate, which includes dense kinematic and arm-contact checks.

## Terminal

`terminal/anchors.json` and `terminal_task.py` contain the timing and relative landmark measurements. A three-pixel final displacement maps to approximately 3.86 mm. Each square pin is 3 mm across, with 1 mm side clearance. The same initial state, vertical approach, 15 Hz clock and jaw control apply to direct, Gaussian-filtered and fixture-aligned plans. The transfer jerk uses a third finite difference. The seating test checks both depths against 8 ± 0.5 mm, positive clearance, housing support and stability after release. The traces store the shallower pin depth. The force archives in `results/legacy_controls_runs/` retain every 960 Hz rim and support measurement.

## Repeated packing

The locked 2,782-frame control schedule moves a tube and sponge 40 times at 15 Hz. The nominal replay has seed −1. Seeds 0 through 29 draw independent initial offsets within ±6 mm on each axis, two mass and inertia ratios from [0.8, 1.2] and a common finger friction coefficient from [0.65, 1.40]. A 960 Hz simulation checks loaded force, joint travel, lift and contact. The contiguous-grasp test reads 15 Hz samples. Every transfer must also end in the destination, settle, and release. The nominal run is stored separately from the 30 randomized trials. Per-transfer failures appear in `legacy_controls_transfers.csv`.

## Independent V8 readback

`audit.py` loads the registered V8 single and dual Panda with the original mounts. It applies the recorded arm positions, measured finger states for cap and terminal, and the nominal finger command for packing. The native tool reference is at 103.0 mm from the palm and the original task reference is at 102.9 mm. The audit preserves both references and reports their residual. It checks FK against target poses, joint limits, speeds, workspace and native body overlap at the stored clock. The 40-transfer sequence has one commanded arm trajectory shared by all 31 initializations. The 960 Hz object outcomes retain the original task-specific contact models.
