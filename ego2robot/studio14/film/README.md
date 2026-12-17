# Ego2Robot project film

The 2 min 48 s film follows 64 robot trajectories through the measurement panels and selected examples. It shows the two arm commands for a loaded tray, a complete board stroke, five wearable-camera demonstrations, and two transfers to an Allegro hand. Jianli Sun, Institute of Automation, Chinese Academy of Science.

## Build and verify

Use the packages in the repository requirements. From the repository root, run these commands with a clean output directory.

```sh
python ego2robot/studio14/film/cut.py --root . --out film_build
python ego2robot/studio14/film/verify.py --root . --out film_build
```

Add `--preview` to the first command for three stills per chapter. Rendering uses the released MP4s, `docs/cases.js`, NumPy motion files, and study tables. The published cut uses Helvetica Neue, Georgia and Andale Mono on macOS. Linux builds use DejaVu fallback fonts.

## Timeline and measurements

The H.264 video has 5,040 frames at 1600 × 900 and 30 frames per second. Shots follow robot time. The human streams use the source-frame mapping. The bore tool runs at 15 Hz, with each state shown twice. The opening wipe switches from human footage to the registered camera. The soundtrack is synthesized during export.

- At 00:06 the method sequence projects two wrist paths from stored image coordinates. The workcell readout uses joint angles, contact flags, jaw opening and tool-center positions in each arm's base frame.
- At 00:32 the board demonstration includes all 297 robot samples, followed by a three-frame hold. At 00:42 frames 137–181 replay at one quarter speed. The plotted force is the simulated board normal. The travel distance measures in-plane displacement between the first and last loaded samples.
- At 01:25 the image agreement card reports the median object-center error over 3,005 visible pairs in 39 trajectories. Background retention averages the unmasked area in each of 53 trajectories with a recorded mask.
- At 01:33 the five comparisons show all 1,276 robot frames. The bottle sequence adds a simultaneous workcell view to show the turn behind the robot hand. Their order and captions are stored in [additional.json](additional.json).
- At 02:15.533 a Panda carries a die. At 02:23.800 a KUKA iiwa 14 stands a bottle on its base. Both use Allegro hands. The three force bars display the index, middle and thumb normal loads in newtons at the corresponding physics tick. The verifier compares the displayed data against 960 Hz force traces.
- At 02:33.267 the results show inference, hand motion feasibility, free-body grasping and known-offset replanning. Each row has its own denominator. The disturbance comparison uses five paired draws per scene.

The output includes an MP4 with embedded chapter markers, a JSON chapter index, English WebVTT captions and verification records. The verifier checks timing and audio, recovers board measurements from the motion trace, and compares encoded panels with their source frames.

See [source and model credits](../../../docs/credits.html) for attribution.
