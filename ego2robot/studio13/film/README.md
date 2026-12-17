# Project film

The film compares published human video and robot replay, shows the two arm commands for a loaded tray, and follows a board eraser from approach to release. The closing experiment adds five additional input videos to the original 59-trajectory study. Results on the measurement card use the original cohort.

## Rebuild

Use the packages in the repository requirements. From the repository root, run these commands with a clean output directory.

```sh
python ego2robot/studio13/film/cut.py --root . --out film_build
python ego2robot/studio13/film/verify.py --root . --out film_build
```

Use `--preview` with the first command to inspect three stills per chapter. Rendering uses the released MP4s, `docs/cases.js`, the NumPy motion files, and the study tables. The published cut uses Helvetica Neue, Georgia and Andale Mono on macOS. Linux builds use DejaVu fallback fonts.

## Timeline and data

The H.264 film is 1600 × 900 at 30 frames per second. Shots follow robot time. The human streams already use the source-frame mapping. The bore tool runs at 15 Hz, with each state shown twice. The opening wipe switches from human footage to the registered camera. The soundtrack is synthesized during export.

- The method sequence projects the two wrist paths from the stored image coordinates. The workcell readout uses joint angles, contact flags, jaw opening and tool-center positions in each arm's base frame.
- At 00:32 the board demonstration includes all 297 robot samples, followed by a three-frame hold. At 00:42 frames 137–181 replay at one quarter speed. The plotted force is the simulated board normal, and in-plane displacement is measured between the first and last loaded samples.
- The five additional comparisons start at 01:33. Each shows all samples exactly once. The green bottle sequence adds a simultaneous workcell view so that viewers can follow rotation when the tool leaves the original camera field. Their order and English captions are stored in [additional.json](additional.json).
- The output includes an MP4 with embedded chapter markers, a JSON chapter index, English WebVTT scene descriptions and verification records. The verifier checks timing and audio, recovers the board stroke measurements from the motion trace, and compares sampled pixels in each panel with the corresponding source streams.

See the project [credits](../../../docs/credits.html) for source attribution and license information.
