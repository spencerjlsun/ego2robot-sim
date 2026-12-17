# Ego2Robot
## Object-Centric Robot Replay from Human Video

**Jianli Sun**  
Institute of Automation, Chinese Academy of Science

[Interactive gallery](https://spencerjlsun.github.io/ego2robot-sim/) · [Paper](docs/Ego2Robot_Paper.pdf) · [Project film · 01:54](https://spencerjlsun.github.io/ego2robot-sim/film.mp4) · [Experiments](paper/tables) · [Reproduction](ego2robot/studio15)

[![Human demonstration and robot replay](docs/assets/cover.jpg)](https://spencerjlsun.github.io/ego2robot-sim/)

A loaded tray needs two hands that rotate together. A sponge and tube can land at different times. Ego2Robot reads the object transition, fits a camera and the surfaces involved in contact, and plans motion for the robot. The photographed background preserves visual context while MuJoCo simulates the interaction.

[Board wipe · 00:35](https://spencerjlsun.github.io/ego2robot-sim/?chapter=35) · [Mobile grasp · 00:55](https://spencerjlsun.github.io/ego2robot-sim/?chapter=55) · [Five Allegro transfers · 01:08](https://spencerjlsun.github.io/ego2robot-sim/?chapter=68) · [Grip force comparison · 01:39](https://spencerjlsun.github.io/ego2robot-sim/?chapter=99)

## Two arms, one dexterous hand

[![Allegro contact sequences and measured finger forces](docs/assets/dexterity.png)](https://spencerjlsun.github.io/ego2robot-sim/#dexterity)

With the original mount and timing, fitting three opposing fingertips raised motion passes from 13 to 30 of 64 on the Panda and from 0 to 15 of 64 on the iiwa. Across the ten Ego5 pairs, nine passed after fitting.

In a separate contact study, we chose a mount for each arm and task. A prescribed arm trajectory drives a 16-joint Allegro hand with torque-controlled fingers. Without preload, none of the ten trials lifted the object. With preload, both spacing rules reached all ten goals. Increasing the contact spacing for the stapler and bottle raised strict passes from 7 to 10. The four affected pairs improved from one strict pass to four. [Compare the ten replays](https://spencerjlsun.github.io/ego2robot-sim/#dexterity) · [Joint and force signals](paper/tables/hand/signals.csv) · [30 trials](paper/tables/hand/trials.csv)

[![Five tasks, three synchronized views](docs/assets/views.png)](https://spencerjlsun.github.io/ego2robot-sim/?hand=block-27082&view=ego#dexterity)

Each of the ten Allegro trajectories has a registered view, a full-arm workcell view and a contact close-up. All three follow one 30 Hz clock. The [camera audit](paper/tables/views) aligns 7,656 video frames with 2,552 measured states. Two [installation tests](paper/tables/views/diagnostic) examine arm occlusion by changing the iiwa base placement and the opposing grasp faces together. The main comparison keeps its original installation.

## From video to robot data

![Video sources, agent, simulation and recorded outputs](docs/assets/method.png)

From [140 clips](docs/screening.csv) we selected 68. Six adjacent industrial clips form one operation. One cooking excerpt supplies two shots. The release contains **64 trajectories, 23,056 robot frames and 37,550 individual arm poses**. We generated 56 trajectories and replayed eight archived programs. Fifty trajectories share three tabletop recordings. Group windows by recording when constructing splits.

Across [53 measured trajectories](docs/photographic_area.csv) an average of 64.77% of the registered image comes directly from the photograph. The gallery includes [mobile benchmarks](https://spencerjlsun.github.io/ego2robot-sim/#mobile) from the earlier navigation and manipulation study.

## Five studies

| Study | Sample | Result |
|---|---|---|
| [Image agreement](paper/tables/scale) | 3,005 visible frame pairs across 39 trajectories | Median error fell from 11.11% to 4.98% of the image diagonal. |
| [Robot transfer](paper/tables/transfer) | Four substitutions on each of 64 trajectories | 159/256 tracked every pose, 81 passed motion checks and 83 passed after replanning. Moving the iiwa back 200 mm improved motion and contact passes from 5 to 19 of 21. |
| [Contact timing](paper/tables/control) | 125 intervals across 60 replays and 50 single-load comparisons | Median residual rose from 0.451 to 2.281 mm with a one-frame delay. Planned clearance and fixed clearance passed all five single-load tasks. |
| [Visual inference](paper/tables/inference) | 105 programs for 35 clips with six scoring rules | Local fitting raised strict passes from 31 to 34 of 35 with the same Max calls. |
| [Robustness](paper/tables/robust) | 870 perturbations and 145 paired recentering trials | 607 met their goal and 415 passed all checks. Replanning with known offsets raised strict passes from 71 to 130 of 145. |

The [five single-object tasks](paper/tables/coverage.csv) contribute to each study. [Dual-arm release tests](paper/tables/control/release_timing.csv) and [3,000 frozen policy evaluations](paper/tables/robust/policy_summary.json) retain their own protocols.

## Data and reproduction

- [64-episode index](docs/episodes.csv) · [59-episode archive](docs/Motion.zip) · [Ego5 archive](docs/Ego5.zip) · [Per-trajectory verification](docs/checks.csv)
- [Agent and conversion](ego2robot/conversion) · [Ego5 conversion](ego2robot/studio13) · [Evaluation and offline checks](ego2robot/studio14) · [Film generator](ego2robot/studio15/film) · [Camera and website code](ego2robot/studio15)
- [Source and model credits](docs/credits.html) · [LaTeX and figure code](paper/source) · [Citation](docs/citation.bib) · [File checksums](SHA256SUMS)

## Conversion time

![Solve and render time by task](docs/assets/timing.png)

The median accepted solve and render took **31.13 s** across 56 newly generated trajectories (interquartile range 18.30–42.99 s). The median processing time per second of robot video was 2.61 s. The [per-episode measurements](docs/conversion_time.csv) list eight reference and archive replays separately. Batch clocks include model calls, retries and review. The initial group took 20 min 23 s and Ego5 took 9 min 28 s. The [timing tables](paper/tables/timing) document the intervals.

## Generation cost

The [conversion batches](paper/tables/scale/generation_receipts.csv) took 29 min 51 s and used 677,366 metered tokens for an estimated USD 10.16. [Matched program generation](paper/tables/inference/receipts.csv) used 464,348 tokens for USD 3.80. The [15 Ego5 calls](paper/tables/inference/receipts14.csv) account for 135,378 of those tokens and USD 1.07. This extension took 9 min 08 s through the last scheduled physical verification, including 142.4 s of matched generation. Across the release, **1,141,714 metered generation tokens cost an estimated USD 13.97**. [Usage and timing](docs/usage.json) count each metered request once, including retries, before rounding.
