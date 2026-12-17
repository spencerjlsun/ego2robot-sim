# Three views of dexterous contact

The [viewer](https://spencerjlsun.github.io/ego2robot-sim/#dexterity) aligns a human demonstration with an Allegro hand on a Franka Panda and a KUKA LBR iiwa 14. Each robot trajectory has a registered source camera, a full-arm workcell camera and a contact close-up. Switch cameras at the same 30 Hz frame. Force readouts come from the corresponding 960 Hz simulation. [Five studies and agent programs](../studio14/README.md) describe the underlying evaluations.

## Check a release

Run from the repository root using the project requirements. These checks work offline.

```sh
python ego2robot/studio14/validate.py
python ego2robot/studio15/timing.py
python ego2robot/studio15/stages.py
python ego2robot/studio15/validate.py
python ego2robot/studio15/film/verify.py --root . --out docs
```

The [timing ledger](../../paper/tables/timing) separates accepted local solution and rendering from batch production. The 56 new trajectories supply the per-episode measurements. Six replays have controller-only timers and two were timed only as part of the batch. The two production windows include overlapping work. [Stage totals](../../paper/tables/timing/stages.csv) distinguish solver time, image production and separately timed readback. Image timers are measured for 52 trajectories and recovered by subtraction for four. [Stage definitions](../../paper/tables/timing/stages.json) include the effect of substituting a later bottle render. No new inference is required to export camera views from stored states.

The [camera tables](../../paper/tables/views) include source indices, visible target area, retained image fraction, camera parameters and checksums. The validator decodes all 30 camera streams, five aligned excerpts, two independent installation tests and the no-preload control. Each replay uses seven arm and sixteen hand joint angles plus one free payload pose. The combined hand table labels its scalar-first object quaternion components explicitly.

## Rebuild views

```sh
cd ego2robot
python -m zipfile -e ../docs/Ego5.zip results/extra_bundle
python studio14/hand/run.py --out results/hand --save results/hand_runs --workers 3
python studio14/hand/verify.py --out results/hand --save results/hand_runs
python studio15/source/render.py --robot panda
python studio15/source/render.py --robot iiwa
python studio15/wide/wide.py
python studio15/wide/check.py
python studio15/wide/ablation.py
python studio15/wide/diagnostic.py
```

The [source renderer](source/render.py) reads each fitted camera and the retiming map from Ego5. It combines rendered geometry and projected shadows with the fixed, repaired reference images in `source/plates`. A static visual foot grounds exposed base mounts. These layers do not participate in the dynamics. Plates derive from the source frames using the [background workflow](../studio13/plates.py). See the [recording and model credits](../../docs/credits.html) for attribution. Use `--preview` to inspect key frames, or append task indices 0–4 for a subset.

The [close-up renderer](../studio14/hand/views.py) accepts arm name, task index, input directory and azimuth. In task order (block, die, stapler, tape measure, bottle) use 71, 82, 120, 130 and 332 degrees for the Panda, and 248, 245, 224, 130 and 332 degrees for the iiwa. For example, run `python studio14/hand/views.py panda 1 results/hand_runs 82` to render the die.

The [workcell and installation study](wide/README.md) includes the fixed-mount visibility screen and two independent placements for the die and stapler. The two additional simulations are kept separate from the paired contact trials. Both change the base pose and opposing contact assignment, preserving hand and arm geometry.

## Paper, site and film

Run `python paper/source/views.py` from the repository root to regenerate the camera comparisons and the runtime figure. Compile with `tectonic paper/source/Ego2Robot_Paper.tex`. The [site](site/README.md) and [film](film/README.md) have standalone build instructions. The [data index](../../docs/episodes.csv) covers all 64 main trajectories.
