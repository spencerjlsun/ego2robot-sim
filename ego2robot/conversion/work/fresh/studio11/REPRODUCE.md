# Reproducing the source-view collection

## Independent state check

Extract Motion.zip with its directory layout intact. With NumPy, SciPy and MuJoCo installed, run `python verify.py .` inside that tree. The package contains the actual model files, Panda meshes and frame states. To also decode all 177 episode videos, run `python verify.py . --media` in the full gallery with OpenCV installed. The sampled verification compares stored joint states to the exported poses and camera projections and evaluates terminal predicates. The 960 Hz contact reports come from the original simulation passes.

## Conversion in the project workspace

The scripts use the local project layout. The public code archive contains this edition's scripts, supporting simulation modules and the generated source programs. Original videos and archived project data remain in the local corpus, earlier output folders and work directories. Keep the existing project tree. Use a fresh output copy to preserve the reviewed results when regenerating.

Run from work/fresh in the project Python environment at ../sim/bin/python. The tested stack includes Python 3.10, NumPy, SciPy, OpenCV, Pillow, imageio-ffmpeg and MuJoCo 3.17.0. File paths in the commands below are relative to work/fresh.

1. Run studio11/survey.py and inspect the source strips. The job files in lab11 list local clip IDs and source windows. proposals.generate(client) accepts the private runtime interface. The 61 saved source programs are in results/expanded/proposals. The client and its credentials stay outside the archive. Program proposals are reviewed against the images before setting pose and timing landmarks.
2. For bottle transfers run studio11/bottle_run.py and studio11/bottle_report.py. For two-object transfers use studio11/pick_scan.py, pick_fit.py, then pick.py, pick_photo.py and pick_export.py with a numeric ID such as 3810. Run pick_audit.py to summarize. For trays run tray_scan.py, tray_model.py, tray_align.py, tray_render.py and tray_verify.py. Inspect the source and reconstructed views, then use tray_verify.py --ready 00150 for a reviewed ID. tray_feedback.py runs the 14 paired controls. For YouCook2 use kitchen.py then kitchen_render.py.
3. Run studio11/baseline.py once for each of drawer, fruit, erase, redcap, tallcap and polish. Run outputs/Ego2Robot_Reference/replay.py for pack and return. The baseline replay compares each simulation against the archived state history before retaining a rendered stream.
4. Use the following sequence for an empty edition directory. A named argument to consolidate.py refreshes a specific case. Run sync.py again after refreshing tallcap or polish. The archive directory is outputs/Ego2Robot_Expanded.

```sh
python studio11/consolidate.py
python studio11/sync.py tallcap polish
python studio11/pairs.py
python studio11/verify.py ../../outputs/Ego2Robot_Expanded --media
python studio11/catalog.py
python studio11/reel.py
python studio11/package.py
```

The simulator performs the 960 Hz checks during generation. The portable verifier independently reconstructs poses for the saved 15 and 30 Hz samples. Capture and render have different clocks. Use source_frame_idx to recover the exact human observation at each robot timestamp.
