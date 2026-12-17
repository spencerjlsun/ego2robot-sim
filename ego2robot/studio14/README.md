# Reproducing the five studies

Jianli Sun and Yonglin Tian · Institute of Automation, Chinese Academy of Science

The first archive contains 59 trajectories. The second contains five single-object tasks, called Ego5. The main tables combine both, with eligibility determined by each measurement. The [coverage matrix](../../paper/tables/coverage.csv) lists the five tasks and the number of rows in each test.

Use a clean checkout, CPython 3.10 and the [pinned packages](../../requirements.txt). Numerical tests use a C/C++17 compiler. Rendering also needs an OpenGL context. Start in the repository root.

## Images and inference

```sh
python -m pip install -r requirements.txt
python ego2robot/studio14/recheck.py
```

This extracts Ego5, recovers the original comparison rows by excluding the five IDs, loads the 15 saved object programs and checks the physical consequences of each predicted image offset. It verifies all 210 scores and the six policy aggregates against the paper. It uses the first frame of each source under the [original terms](../../docs/source_manifest.json). To also compare all 4,058 image pairs, first retrieve the pinned source clips. The optional extraction uses DuckDB and curl.

```sh
python -m pip install duckdb==1.4.5
python ego2robot/studio13/extract_sources.py --out runs/videos --parquet runs/suz.parquet
python ego2robot/studio14/recheck.py --input runs/videos --images --masks
```

The source annotations in [agree.py](scale/agree.py) mark 17 approximate locations per clip to disambiguate colors. Interpolated windows restrict component selection. The tape measure is excluded when the dark component joins the case and reaches the window boundary. Rendered silhouettes come from visible geometry IDs with the same case and tray lip masks as in the compositor. Both views require at least 1,200 pixels. Each distinct mapped source frame contributes at most one midpoint. Omitting `--masks` uses archived visibility masks.

[Matched inference](inference/matched14.py) accepts an injected client. All three efforts receive the same 960 × 540 reference and nine-frame sheet. Physical evaluation back-projects the offset onto a plane at the initial object center, keeps the body fixed and updates the pickup. The local fit selects the nearest eligible component within 72 pixels for the predicted class. It never uses the annotated search windows. The archived bottle tasks use cap centers, while Ego5 uses the whole object center. The two routers reuse matched requests. The 15 programs and redacted receipts are in [inference](../../paper/tables/inference). No model access is required for replay.

## Transfer, controls and perturbations

- [Transfer and registration](transfer/README.md) covers five configurations on 64 trajectories, including the original reference. Replanning changes seeds and pad assignments. Separate hand tests recalibrate the grasp center without moving the original mount.
- [Dexterous contact](hand/README.md) measures a different condition with task-specific mounts and free objects. Each of the two arms attempts five tasks with three hand controls. Joint and force traces are in [hand](../../paper/tables/hand).
- [Control and robustness](physics/README.md) describes 50 single-arm control replays and 175 perturbation replays. The single-arm trials are separate from the existing dual-arm release and tray controls. Existing policy evaluations retain their original fixtures.
- The [initial study guide](../studio12/README.md) documents the earlier fixtures. The [previous release](https://github.com/spencerjlsun/ego2robot-sim/tree/adc66317dc83b970e23528e687e12683f101b21c) preserves the input tables before the five additions.

## Publication

```sh
python ego2robot/studio14/validate.py
python paper/source/figures.py --web docs/assets
python paper/source/views.py
tectonic paper/source/Ego2Robot_Paper.tex
```

The paper reads the published tables and media. Figure 7 is produced by the optional transfer renderer. See the [current film](../studio15/film/README.md) and [camera and timing checks](../studio15/README.md). The static site is self-contained under `docs`. To serve it locally, run `python -m http.server --directory docs 8000`.

The batch assembly scripts `aggregate.py` and `site/build.py` are for the release workspace. They require `E2R_OLD` pointing at the previous release's paper/tables, `E2R_BUILD` pointing at a separate copy of that release, the lab14 run directories, the motion archives and source clips. The offline commands above use the published tables directly.
