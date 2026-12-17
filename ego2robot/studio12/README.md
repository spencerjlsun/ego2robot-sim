# Reproducing the five studies

Use a fresh checkout on Linux or macOS, Python 3.10 and C11 and C++17 compilers. The repository requirements pin MuJoCo 3.17.0, NumPy, SciPy, OpenCV and the rendering dependencies. From the repository root, install the environment, extract the expanded collection's Motion.zip and check its contents.

```sh
python -m pip install -r requirements.txt
cd ego2robot
export E2R_EXPANDED="$PWD/motion"
python -m zipfile -e ../docs/Motion.zip "$E2R_EXPANDED"
python "$E2R_EXPANDED/verify.py" "$E2R_EXPANDED"
```

Keep the working directory at `ego2robot` and the variable set for the entire session. The extracted directory directly contains `manifest.json`, `model/`, `audit/` and 59 episode folders. The following measurements run offline and write to `results/study12/`. Start with an empty results directory for a fresh run. Some scripts resume completed trials. Native floating-point dynamics can vary across systems.

## E1 · Source alignment and grasp stability

```sh
python studio12/scale/visual.py
python studio12/scale/photographic_area.py
python studio12/control/measure_grips.py
```

The visual measurement uses archived image centroids and areas from paired frames in 34 two-object and tray sequences. It computes visibility, pixel errors and temporal comparisons. To repeat the segmentation step, supply the exact paired 960 × 540 streams `human.mp4` and `robot_reconstructed.mp4` in each corresponding episode folder and use `--decode`. Motion.zip alone supports the default measurements. The grip check compares object-frame anchors, one-frame lag and static positions in 55 sequences with jaw contact.

The photographic area script reads the original renderer statistics from the motion archive. The image support mask excludes foreground, repair and cast shadow. Its 48 records correspond to the new tabletop trajectories. The reported average gives every trajectory equal weight.

## E2 · Robot transfer and camera registration

```sh
python studio12/transfer/measure.py --workers 2 --save
python studio12/transfer/station.py --workers 2 --save
python studio12/transfer/bottles.py --workers 2 --save
python studio12/transfer/verify.py
```

The transfer tests use the checked-in robot assets, all 59 motion sequences and a 16-episode bottle subset. Keep the saved state traces until verification completes. See [transfer](transfer/README.md) for the four embodiments and geometry tests.

## E3 · Release timing and motion correction

```sh
python studio12/control/release_timing.py --workers 2
python studio12/control/run_historical.py --steps prepare exp3
```

The timing test compares four commands per episode on 18 packing trajectories. The second command reruns three conditions on each of seven independent historical fixtures from the included checksummed initial states. Six compare direct mapping, smoothing and correction. The cap fixture compares two reset strategies and a finger gait. These fixtures are a separate panel. The [control notes](control/README.md) describe the optional older packing, mobile and camera protocols. The complete historical audit additionally requires the original media and distribution archives under `ORIGINAL_OUTPUTS`.

## E4 · Matched inference and routing

```sh
python studio12/inference/evaluate.py --workers 2
python studio12/inference/evaluate.py --verify-only
python studio12/inference/paired.py --tables ../paper/tables --out results/study12/inference
```

The first command verifies the frozen input hashes, samples ten episodes per family from three families and evaluates six decisions per episode. The input folder contains 90 generated programs across three inference settings, calibration and segmentation references, experimental design and usage receipts. The replay applies each predicted spatial offset to a common physical task. It reuses identical physical rollouts for matched decisions. The checker compares all 180 rows with the published table after evaluation. The paired analysis matches all six rules by clip. It reports descriptive sign tests on non-tied recording totals, with one recording per task family. All three commands run offline.

## E5 · Perturbations and fixed policies

```sh
python studio12/robust/check_knots.py
python studio12/robust/run_stress.py --workers 2 --mode fixed
python studio12/robust/run_stress.py --workers 2 --mode shifted
python studio12/robust/score.py --shifted
python studio12/robust/frozen_eval.py --workers 2
python studio12/robust/check.py
```

The physical sweep uses 24 episodes, 720 fixed trials and 120 paired shifts. The independent [policy panel](robust/README.md) uses the supplied 60 historical checkpoints and 50 resets per checkpoint. The scripts compile the replay library against the installed MuJoCo headers.

## Optional camera views

With a working MuJoCo rendering backend, run `python studio12/wide.py preview` for stills or `python studio12/wide.py` for all wide-view videos under `lab12/wide`. After E2, run `python studio12/transfer/wide_iiwa.py --preview` for the iiwa view.

## Previous project film

The current [142-second film recipe](../studio13/film/README.md) includes the board contact and five new episodes. The following command rebuilds the earlier cut.

After extracting the motion archive, run `python studio12/film/cut.py` from `ego2robot`. The script reads the repository videos and tables, generates the soundtrack and renders the project film to `docs/film.mp4`. The published version uses the macOS fonts. Linux rendering uses DejaVu.
