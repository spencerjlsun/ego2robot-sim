# Five additional egocentric conversions

**Jianli Sun** and **Yonglin Tian**<br>
Institute of Automation, Chinese Academy of Science

The experiment takes five new wearable-camera clips through the conversion and contact checks. The [pinned source manifest](source_manifest.json) contains the original authors, licenses, file digests and exact dataset revisions. The four manipulation videos are from [Kavin60606, organized from angkul07/ego-data](https://huggingface.co/datasets/Kavin60606/ego-data-by-object). [suz22](https://huggingface.co/datasets/suz22/egocentric_adjust_bottle) supplies bottle episode 11. The 4:3 bottle view is centered in the 16:9 player. The source-area denominator excludes the sidebars.

## Reproduce the motion offline

Use Python 3.10 and the repository requirements. Start at the repository root. The first command extracts the released sessions. The second recomputes the dynamics and compares them with the archive. The third independently solves the trajectories from the reviewed specifications.

```sh
python -m zipfile -e docs/Ego5.zip ego2robot/results/extra_bundle
python ego2robot/studio13/verify.py ego2robot/results/extra_bundle
python ego2robot/studio13/replay.py --out ego2robot/results/extra_motion
```

Choose an empty output folder per run. Use `--search` with replay.py to try alternative mounts and finger orientations. The default run uses [the selected configurations](candidates.json), recomputes 7-DoF inverse kinematics and integrates free objects in MuJoCo. The test repeats every 960 Hz physics sample, checks bilateral contact from lift to the last lower sample and compares the saved 30 Hz observations. The stand-alone archive includes the Panda model and its license. Contact forces are simulation values.

## Regenerate the registered images and workcell views

The extraction command downloads four video files and one Parquet shard. DuckDB handles the shard. A working MuJoCo renderer is required for the second command. Starting at the repository root, run the following.

```sh
python -m pip install duckdb==1.4.5
python ego2robot/studio13/extract_sources.py --out ego2robot/results/rgb --parquet ego2robot/results/raw/bottles.parquet
python ego2robot/studio13/replay.py --out ego2robot/results/extra_render --videos ego2robot/results/rgb
```

The output folder contains `episodes`, `docs/media`, `docs/data`, `plates` and a verification report. The [film recipe](film/README.md) uses the full 64-video gallery.

## Decisions and measurements

1. [Program generation](programs.py) sends twelve chronological observations per clip to the caller's vision client. The [saved programs](programs) preserve the returned event cells, uncertainties and predictions. The offline commands use these records without making any inference requests.
2. [Calibration and planning](convert.py) use the reviewed image coordinates, estimated dimensions and event windows in the script. The proposals supply the action mode and initial timing. We corrected the orientation of the stapler to follow the tray. We rotated the tape measure to clear the lid, and changed the bottle approach and withdrawal to preserve contact and expose the final state.
3. [Plate construction](plates.py) replaces the human arms and manipulated object in the reference image using local image patches. [Rendering](render.py) combines this plate with the simulated foreground, contact shadows and a reprojected bottle label. The two robot cameras use identical joint and payload states.
4. [Trajectory export](export.py) retains the continuous source clock, nearest decoded source frame and robot timestamp. NumPy trajectories contain TCP pose, camera coordinates, finger state, force, contact, joint velocity and free-body pose. Camera positions use OpenCV axes. Quaternion arrays use xyzw except the native MuJoCo state.
5. [Verification](verify.py) checks speed, reach, grasp drift, target support and release. The object displacement in the gripper frame and distance to the fitted destination are evaluated in simulation. See [all five rows](../../paper/tables/supplement/supplement.csv) and [generation receipts](../../paper/tables/supplement/receipts.csv).
