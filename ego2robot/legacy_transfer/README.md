# Fixed timing transfer on two cap-opening recordings

Run the following command from the repository root. The published annotations and source clocks are sufficient for this offline replay.

```sh
python -B ego2robot/legacy_transfer/transfer.py
```

The two source recordings come from [SmartDeer](https://huggingface.co/datasets/SmartDeer/egocentric-manipulation-sample) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [source index](source/source.json) pins the revision, frame counts, URLs, media digests and each human-video interpretation. The same recordings also appear in the broader corpus. Only annotations and timing metadata are included here. To check the original video bytes as well, place the corresponding `ep0001_left.mp4` and `ep0003_left.mp4` beside the annotations.

## Eligibility and control

The original [decision rule](frozen.py) checks whether the left hand supports the bottle, the right hand turns the cap and then moves it to the right. The observations must identify cap separation, provide ordered contact and twist anchors, and give the detachment phase confidence above 0.90. Cases below this threshold go to manual review without simulation.

For an eligible interpretation, each of two wrist strokes takes 45% of the annotated twist-to-separation interval, with a minimum of 78 frames at 30 Hz. The [bimanual cap controller](../legacy_controls/cap_task.py) retains its original mount transforms, object geometry, regrasp schedule and physical success thresholds. The controller holds the bottle with one gripper as the other turns and lifts the cap. A new Python process reads the saved trajectory, checks joint values and frame order, computes FK and verifies the cap angle from the relative motion of the simulated free bodies.

## Integrity and outputs

The [dependency file](freeze.json) retains the date and digest of the original eligibility rule. Its other digests identify the packaged controllers, fixture model and source annotations. The runner compares each media digest to the shared source catalog and checks the optional recordings if present.

Each invocation creates a new run folder under `ego2robot/results/`. The two-row `legacy_transfer.csv` records eligibility and the simulated outcome where applicable. `legacy_transfer.json` summarizes the current replay. A manual review has no physics outcome. Runtime includes local execution and readback. This historical control consumes no new API requests. Its two annotations are isolated from the current experiment inputs.
