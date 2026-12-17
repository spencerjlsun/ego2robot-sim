# Ego2Robot
## Object-Centric Robot Replay from Human Video

**Jianli Sun**  
Institute of Automation, Chinese Academy of Science

[Interactive gallery](https://spencerjlsun.github.io/ego2robot-sim/) · [Paper](docs/Ego2Robot_Paper.pdf) · [Project film · 01:54](https://spencerjlsun.github.io/ego2robot-sim/film.mp4) · [Experiments](paper/tables) · [Reproduction](ego2robot/studio15)

[![Human demonstration and robot replay](docs/assets/cover.jpg)](https://spencerjlsun.github.io/ego2robot-sim/)

Human demonstrations fail when transferred 1:1 onto robot arms or when converted via brittle room-scale 3D reconstruction. **Ego2Robot** treats an **object-state transition** rather than human hand kinematics as the invariant unit of transfer: it compiles MuJoCo contact physics strictly for force-bearing objects and supports, preserves the surrounding workspace in a registered photographic layer, and plans embodiment-specific grasps verified in simulation up to 960 Hz.

### Key Highlights
- **Object-centric selective reconstruction:** Halves median visual localization error relative to a stationary reference (**11.11% → 4.98%** across 3,005 visible pairs) while retaining **64.77%** real photographic pixels across 53 tabletop runs.
- **Cross-embodiment & dexterous adaptation:** Transfers across single arms, dual manipulators, and a 16-DoF Allegro hand; three-finger opposition fitting lifts fixed-mount Allegro motion passes from **13 to 45 of 128**, and preload-plus-span control passes **10/10** free-object strict grasps (`2.33 mm` peak drift).
- **Verified benchmark & low API cost:** Across **64 curated trajectories** (`23,056` frames, `37,550` arm poses), **256 embodiment transfers**, **870 physical perturbations** (`+40.69 pp` recentering recovery), and **3,000 policy rollouts**, metered VLM spend totals **$13.97** (`1,141,714` tokens) with a **31.13 s** median local solve-and-render time.

[Board wipe · 00:35](https://spencerjlsun.github.io/ego2robot-sim/?chapter=35) · [Mobile grasp · 00:55](https://spencerjlsun.github.io/ego2robot-sim/?chapter=55) · [Five Allegro transfers · 01:08](https://spencerjlsun.github.io/ego2robot-sim/?chapter=68) · [Grip force comparison · 01:39](https://spencerjlsun.github.io/ego2robot-sim/?chapter=99)

## Dexterous Hand Transfer and Synchronized Views

[![Allegro contact sequences and measured finger forces](docs/assets/dexterity.png)](https://spencerjlsun.github.io/ego2robot-sim/#dexterity)

Direct aperture mapping onto an anthropomorphic hand frequently causes thumb–wrist collisions (`2.86–3.53 mm` overlap on iiwa). Fitting three opposing fingertips to the payload surface eliminates interference and lifts fixed-mount motion passes from **13 to 45 of 128** (`13 → 30/64` Panda; `0 → 15/64` iiwa14; `9/10` on Ego5).

For unrestrained free-object transport across all 10 arm–object pairs at 960 Hz, fingertip preload (`1.2 N` index/middle, `2.4 N` thumb) enables object lifting (`0/10 → 10/10` goal), and object-specific finger spacing pushes strict grasp acceptance to **10/10** while reducing in-hand drift nearly tenfold (`22.18 mm → 2.33 mm`). [Explore synchronized 30 Hz replays](https://spencerjlsun.github.io/ego2robot-sim/#dexterity) · [Joint & force streams](paper/tables/hand/signals.csv) · [30 contact trials](paper/tables/hand/trials.csv)

[![Five tasks, three synchronized views](docs/assets/views.png)](https://spencerjlsun.github.io/ego2robot-sim/?hand=block-27082&view=ego#dexterity)

Each of the 10 Allegro trajectories renders three time-locked 30 Hz streams: registered source overlay (`_ego`), workcell overview (`_wide`), and fingertip contact close-up. Two [installation diagnostics](paper/tables/views/diagnostic) verify that relocating the iiwa base and reversing opposing grasp assignment eliminates proximal arm occlusion at identical source viewpoints.

## Method and Dataset Overview

![Video sources, agent, simulation and recorded outputs](docs/assets/method.png)

The benchmark comprises **64 synchronized trajectories** (`23,056` robot frames, `37,550` arm poses; [source manifest](docs/screening.csv)) drawn from public wearable egocentric datasets, Project Aria tabletop clips, and YouCook2 internet videos. Because 50 trajectories derive from three tabletop recordings, downstream splits should group windows by source recording. Across [53 measured views](docs/photographic_area.csv), **64.77%** of every composite frame retains real background photography. Interactive [mobile navigation and manipulation](https://spencerjlsun.github.io/ego2robot-sim/#mobile) archives accompany the tabletop corpus.

## Five Controlled Studies

| Study | Scope | Key Finding |
|---|---|---|
| [Visual alignment](paper/tables/scale) | 3,005 visible pairs across 39 trajectories | Replay halves median center error relative to stationary baseline (**11.11% → 4.98%** of diagonal). |
| [Cross-embodiment transfer](paper/tables/transfer) | 256 substitutions across 4 hardware targets | 159/256 pass full IK; 83 pass replanned motion; moving iiwa back 200 mm raises free-object passes **5 → 19/21**. |
| [Contact & release control](paper/tables/control) | 125 grasp intervals across 60 replays + 50 trials | 1-frame delay inflates residual 5× (`0.451 → 2.281 mm`); constrained plans pass **6/7** mechanisms and **5/5** Ego5 goals. |
| [Visual inference & grounding](paper/tables/inference) | 35 clips across 6 policies (105 programs) | Max + zero-cost local color fit achieves **35/35** task and **34/35** strict acceptance (`$0.0326`/program). |
| [Perturbation robustness & BC](paper/tables/robust) | 870 perturbations + 145 paired trials + 3,000 rollouts | Grasp recentering raises strict success **71 → 130/145** (`+40.69 pp`) and cuts frozen BC error 19× (`0.481 → 0.025 m`). |

Five standardized single-object clips ([Ego5](paper/tables/coverage.csv)) anchor all five studies. [Dual-arm release schedules](paper/tables/control/release_timing.csv) and [3,000 frozen BC evaluations](paper/tables/robust/policy_summary.json) accompany the tables.

## Conversion Speed and API Cost

![Solve and render time by task](docs/assets/timing.png)

Local generation and multi-view rendering across 56 new trajectories require a pooled median of **31.13 s** (IQR `18.30–42.99 s`; `2.61 s` compute per second of robot video; [timings](docs/conversion_time.csv)). Multi-view rendering accounts for **88.89%** of local runtime (`28.05 s`), meaning state-only policy training can bypass rendering for nearly 9× faster synthesis.

End-to-end metered vision-language inference across **171 programs** totals **1,141,714 tokens** and **$13.97** (`$10.16` across 66 primary scene proposals; `$3.80` across 105 matched ablation programs; audited in [usage.json](docs/usage.json)).

## Repository Navigation and Reproduction

- **Data & verification:** [64-episode index](docs/episodes.csv) · [59-episode archive](docs/Motion.zip) · [Ego5 archive](docs/Ego5.zip) · [Verification ledger](docs/checks.csv)
- **Code modules:** [Conversion & agent](ego2robot/conversion) · [Ego5 pipeline](ego2robot/studio13) · [Study validation](ego2robot/studio14) · [Film builder](ego2robot/studio15/film) · [Site & camera suite](ego2robot/studio15)
- **Publication & checks:** [Source credits](docs/credits.html) · [Paper LaTeX & figures](paper/source) · [BibTeX](docs/citation.bib) · [Checksums](SHA256SUMS)
