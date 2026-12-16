# Contact and timing experiments

Run these commands in the project Python environment from the directory containing `studio12`. Set `MOTION` to `$E2R_EXPANDED`, the extracted source-view motion archive, with `manifest.json` and the model assets at its root. Set `ORIGINAL_OUTPUTS` to the earlier project outputs if repeating the historical camera and mobile checks. The scripts require Python 3.10, NumPy, SciPy, MuJoCo 3.17, OpenCV and a C compiler on macOS or Linux. All measurements are offline.

```sh
python studio12/control/measure_grips.py --motion "$MOTION"
python studio12/control/release_timing.py --motion "$MOTION" --workers 2
python studio12/control/run_historical.py --outputs "$ORIGINAL_OUTPUTS"
python studio12/control/publish.py
```

The first two commands use the released robot programs. The third runs the earlier controls in a scratch directory. The last verifies row counts and recomputes aggregates, then prepares `results/study12/control/public/`. Each script accepts `--destination` for independent runs.

## Current robot trajectories

**Grasp drift.** For each arm and object, split the recorded 30 Hz poses into contiguous intervals where both normal forces exceed 0.01 N. Express the first tool center point in the object frame. Reproject it into world coordinates from each later object pose. Measure the distance to the corresponding observed tool center. Compare against reprojecting from the previous pose (33.3 ms lag) and retaining the initial world point. The initial frame sets the anchor and does not enter the error distribution. This is a synchronization test within the simulation. The surface tool and three whisk runs have fixed mounts and are excluded. In the return reference, a single release frame has zero measured pressure under an active contact flag and is excluded under the force rule.

The pooled error summary weights each retained arm frame equally. The separate paired analysis computes one difference between median errors for each source recording and takes their unweighted mean. It resamples whole recordings with replacement 20,000 times using seed 1203.

**Independent release.** Replay all 18 new two-object packing motions at 960 Hz with the prescribed arm commands. Hold each hand's grasp width, opening pulse and final width fixed. In the three timing controls, start both opening pulses at the earlier, midpoint or later of the two planned opening times. Use both individual times in the reference run. Each episode checks equality of all 14 commanded arm trajectories and checks that sampled arm positions agree with the archived joints within 1e-8 rad. Free-payload position and angular differences are measured separately. The physical endpoint test requires bin support, containment, settling and unloaded pads. It imposes no desired order of release. The shared timing comparisons test these specific sequential placement paths. The original four reference cases are excluded from this timing test.

The mandatory pre_spline.py step reconstructs each pre-integration IK knot from its archived waypoints. Fitting a second cubic to rounded samples can change an impact and the pose of a freely rolling object. All four conditions share one set of recovered knots. The replay backend uses the sibling `robust/stress.py` and `robust/replay.c`. The inputs remain local. The summary records both object-only success and the separate motion contact gate.

## Previous protocols

`frozen_mechanisms.json.gz` contains seven selective scene specifications and the original controls and initial joint vector needed to check the prior input digests. The seven-mechanism run generates controls from the specifications. The cap comparison uses closed reset, open reset and a dexterous gait. The six other mechanisms use direct mapping, Gaussian smoothing and task-aware correction. The earlier bottom hinge is a transfer proxy. The original 21 controls remain separate from the newly selected video trajectories.

The historical wrapper copies the existing simulator, experiment and fixture code into a separate scratch folder. Independent controls regenerate the 960 Hz cap, terminal and 40-transfer fixtures, including 30 randomized repeats. Two annotated cap clips use the existing eligibility rule. The earlier camera audit requires the media and trajectories listed in `legacy_mobile/README.md`. For a standalone mechanism check without these external recordings, run the following.

```sh
python studio12/control/run_historical.py --steps prepare exp3
```

The full tables include per-condition outcomes, solver traces in compressed CSV, source-specific motion hashes, wall times and file digests. Read the compressed tables directly with Python's gzip and csv modules. Preserve the 59-trajectory, earlier fixture and camera denominators separately.
