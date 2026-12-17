# Ego2Robot
## Object-Centric Robot Replay from Human Video

**Jianli Sun**  
Institute of Automation, Chinese Academy of Science

[Interactive gallery](https://spencerjlsun.github.io/ego2robot-sim/) · [Paper](docs/Ego2Robot_Paper.pdf) · [Project film · 02:22](https://spencerjlsun.github.io/ego2robot-sim/film.mp4) · [59 motion episodes](https://spencerjlsun.github.io/ego2robot-sim/Motion.zip) · [Experiment tables](paper/tables)

[![Human demonstration and robot replay](docs/assets/cover.jpg)](https://spencerjlsun.github.io/ego2robot-sim/)

A loaded tray needs two hands that rotate together. A sponge and tube can land at different times. Ego2Robot reads the object transition, fits a camera and the surfaces involved in contact, and plans motion for the robot. The photographed background preserves visual context while MuJoCo simulates the interaction. The gallery lets you change cameras, jump to contact and inspect the tool positions on the same trajectory.

## Five additional demonstrations

The gallery now contains **64 trajectories and 23,056 robot frames**. The original studies use 59 trajectories. Five additional source clips test object transfer and reorientation with the same Panda hand. All five replays maintained opposed pad contact through transport and reached the fitted support.

[Board wipe · 00:32](https://spencerjlsun.github.io/ego2robot-sim/film.mp4#t=32) · [Five conversions · 01:33](https://spencerjlsun.github.io/ego2robot-sim/film.mp4#t=93) · [Five-episode motion archive](https://spencerjlsun.github.io/ego2robot-sim/Ego5.zip) · [Code and reproduction](ego2robot/studio13) · [Trial data](paper/tables/supplement)

[![Five object transfers, source, robot and workcell](docs/assets/extension.png)](https://spencerjlsun.github.io/ego2robot-sim/#additional)

## Method

![Video sources, agent, simulation and recorded outputs](docs/assets/method.png)

## Original collection

We screened [135 clips](docs/screening.csv) and selected windows from 63 of them. Six adjacent industrial clips form one continuous operation. One cooking excerpt supplies two shots. The result is **59 trajectories** with 21,780 robot frames and 36,274 arm samples. We generated 51 trajectories and re-executed eight earlier controllers, retaining their checked robot imagery. Fifty trajectories come from three tabletop recordings. Group windows by recording when constructing evaluation splits.

The [episode index](docs/episodes.csv) links to both cameras and individual motion files. Three cooking shots use the original publishers' players with independent clocks. The [mobile demonstrations](https://spencerjlsun.github.io/ego2robot-sim/#mobile) belong to the earlier mobile protocol. See [source and model credits](https://spencerjlsun.github.io/ego2robot-sim/credits.html) for attribution.

For [48 new tabletop trajectories](paper/tables/scale/photographic_area.csv), the compositor preserves an average of 65.64% of the registered photograph after foreground, repair and shadow masks. The [paired policy table](paper/tables/inference/paired.csv) records gains and losses for every inference comparison. Both strict gains from local fitting occurred in the same packing recording.

## Five studies

| Study | Comparison | Result |
|---|---|---|
| [Image agreement](paper/tables/scale) | Visible sponge center in 2,725 frame pairs from 34 trajectories | Median error was 11.09% of image diagonal for a stationary reference and 4.72% for replay. |
| [Robot transfer](paper/tables/transfer) | Three substitutions on 59 trajectories | 124 of 177 solved every pose and 74 passed motion and geometry checks. Moving the iiwa mount back 200 mm raised strict bottle passes from 4 to 15 of 16. |
| [Contact and timing](paper/tables/control) | Independent and shared release times | Independent release seated both objects in 18 of 18 staggered placements. No shared timing passed both placements. Six of seven historical fixtures passed after correction. |
| [Program inference](paper/tables/inference) | 90 generated programs for 30 matched scenes | Max passed 27 strict trials. Local fitting raised the count to 29. The six evaluation rules share the same programs. |
| [Robustness](paper/tables/robust) | Position, mass and friction variation | 475 of 720 met the object goal and 303 met all criteria. With known initial offsets, replanning raised strict passes from 48 to 105 on 120 paired trials. |

The earlier protocols include the [camera and mobile audit](paper/tables/control/legacy_mobile.json) and [3,000 evaluations of 60 frozen policies](paper/tables/robust/policy_summary.json). Each table identifies its own unit of analysis.

## Reproduction

Use Python 3.10 and a C/C++ compiler. Starting at the repository root, run the independent trajectory check.

```sh
python -m pip install -r requirements.txt
cd ego2robot
export E2R_EXPANDED="$PWD/motion"
python -m zipfile -e ../docs/Motion.zip "$E2R_EXPANDED"
python "$E2R_EXPANDED/verify.py" "$E2R_EXPANDED"
```

- The [study guide](ego2robot/studio12/README.md) provides commands for all five studies. The supplied programs and checkpoints support offline evaluation.
- The [conversion workflow](ego2robot/conversion) preserves the source generator, reviewed proposals and simulation modules in the original workspace layout. Running the complete video conversion requires the corresponding recordings and project assets.
- [Per-trajectory checks](docs/checks.csv) cover the sampled kinematics. The archive also includes the contact reports from generation.
- [Figure code](paper/source/figures.py) reads the frozen tables. From the repository root, run `python paper/source/figures.py --web docs/assets` followed by `python ego2robot/studio12/build.py` with Tectonic installed to rebuild the report and the website results. The [film script](ego2robot/studio13/film/cut.py) uses the same tables and published media.

## Generation cost

The conversion batch took 20 min 23 s and used 584,155 metered tokens, estimated at USD 8.53. The matched inference study added 328,970 tokens, estimated at USD 2.74. The five additional clips used 93,211 tokens for USD 1.63. Their 9 min 28 s production interval includes review, 157.60 s of inference and 21.59 s for the final simulation and rendering pass. The total estimate is **USD 12.90 for 1,006,336 metered generation tokens**. The [accounting record](paper/tables/usage.json) distinguishes unmetered attempts and shared calls.

[Initial conversion receipts](paper/tables/scale/generation_receipts.csv) · [Matched experiment](paper/tables/inference/receipts.csv) · [Five new programs](paper/tables/supplement/receipts.csv)

[Citation](docs/citation.bib) · [LaTeX](paper/source/Ego2Robot_Paper.tex) · [File checksums](SHA256SUMS) · [Earlier release and its baseline scripts](https://github.com/spencerjlsun/ego2robot-sim/tree/0a6a9fc45910eb071d41c18bb4bc531b09f7bfce)
