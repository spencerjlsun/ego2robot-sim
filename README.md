# Ego2Robot

**Jianli Sun**  
Institute of Automation, Chinese Academy of Science

[Comparison gallery](https://spencerjlsun.github.io/ego2robot-sim/) · [Three-page paper](report.pdf) · [Cost breakdown](https://spencerjlsun.github.io/ego2robot-sim/#costs) · [Cost records](costs.csv) · [66-second film](film.mp4) · [View manifest](catalog.csv) · [Cap angle trace](cap.csv)

[![Human and dual-arm tray handling](cover.jpg)](https://spencerjlsun.github.io/ego2robot-sim/)

Ego2Robot converts object changes in human demonstrations into simulated robot trajectories. Explore 15 cases from 14 recordings, with 39 robot views. Select a case to compare footage and replay, pause or step through it with the arrow keys. The first 13 cases align original frames to robot events. The two external cooking videos have separate clocks and timestamped source links.

## Cases

| Case | Robot | Views | Footage |
| --- | --- | --- | --- |
| [01 · Carry a loaded tray](https://spencerjlsun.github.io/ego2robot-sim/?task=tray) | Dual Panda | 2 | [HoyerChou](https://huggingface.co/datasets/HoyerChou/EgocentricVideos) · Apache 2.0 |
| [02 · Navigate a living room](https://spencerjlsun.github.io/ego2robot-sim/?task=nav) | TurtleBot3 Burger | 3 | [Meta · Project Aria](https://github.com/facebookresearch/projectaria_tools/tree/16c35acfcd2a31e9dee1ebb0cd0831c07f028913/data/gen1/mps_sample) · Gen1 MPS sample |
| [03 · Collect and carry three cups](https://spencerjlsun.github.io/ego2robot-sim/?task=pick) | Ridgeback + Panda | 2 | [Humyn Labs · Stereo](https://huggingface.co/datasets/humyn-labs/APAC-Egocentric-Stereo-Labeled) · CC BY 4.0 |
| [04 · Twist off a red cap](https://spencerjlsun.github.io/ego2robot-sim/?task=redcap) | Dual Panda | 2 | [SmartDeer](https://huggingface.co/datasets/SmartDeer/egocentric-manipulation-sample) · CC BY 4.0 |
| [05 · Seat a terminal block](https://spencerjlsun.github.io/ego2robot-sim/?task=insert) | Franka Panda | 2 | [Humyn Labs · Monocular](https://huggingface.co/datasets/humyn-labs/APAC-Egocentric-Monocular-Labeled) · CC BY 4.0 |
| [06 · Open a drawer and stow a block](https://spencerjlsun.github.io/ego2robot-sim/?task=drawer) | Franka Panda or KUKA iiwa | 4 | Project footage · Head-mounted RGB |
| [07 · Polish an inner bore](https://spencerjlsun.github.io/ego2robot-sim/?task=polish) | Franka Panda | 2 | [Galafinger Labs](https://huggingface.co/datasets/galafinger/factory-egocentric-sample) · CC BY 4.0 |
| [08 · Align a stack of cups](https://spencerjlsun.github.io/ego2robot-sim/?task=bundles) | Dual Panda | 2 | [Galafinger Labs](https://huggingface.co/datasets/galafinger/factory-egocentric-sample) · CC BY 4.0 |
| [09 · Place fruit in a bowl](https://spencerjlsun.github.io/ego2robot-sim/?task=fruit) | Franka Panda or KUKA iiwa | 4 | Project footage · Head-mounted RGB |
| [10 · Wipe a board](https://spencerjlsun.github.io/ego2robot-sim/?task=erase) | Franka Panda or KUKA iiwa | 4 | Project footage · Head-mounted RGB |
| [11 · Transfer the cap routine](https://spencerjlsun.github.io/ego2robot-sim/?task=tallcap) | Dual Panda | 2 | [SmartDeer](https://huggingface.co/datasets/SmartDeer/egocentric-manipulation-sample) · CC BY 4.0 |
| [12 · Pack and unpack for ten cycles](https://spencerjlsun.github.io/ego2robot-sim/?task=cycle) | Franka Panda or KUKA iiwa | 4 | [HoyerChou](https://huggingface.co/datasets/HoyerChou/EgocentricVideos) · Apache 2.0 |
| [13 · Extend the drawer sequence](https://spencerjlsun.github.io/ego2robot-sim/?task=close) | Franka Panda | 2 | Project footage · Head-mounted RGB |
| [14 · Whisk batter and lift](https://spencerjlsun.github.io/ego2robot-sim/?task=batter) | Franka Panda | 2 | [Crouton Crackerjacks](https://www.youtube.com/watch?v=DHpQOhQhW3A&t=42s) · YouCook2 · 00:42–00:50 |
| [15 · Beat eggs and pause](https://spencerjlsun.github.io/ego2robot-sim/?task=eggs) | Franka Panda | 2 | [FunFoods](https://www.youtube.com/watch?v=xS78EktJZZA&t=111s) · YouCook2 · 01:51–01:54 |

## Measured costs

Seven vision requests with usage records consumed 61,560 tokens. The estimated API cost was $1.05465. The other three calls returned no usage. The [ledger](costs.csv) separates API responses, local processing intervals and prior engineering periods. The times and token costs describe different operations. Local computation, data selection and human annotation have no dollar estimate.

## Interpretation

Replays use modeled object geometry, contact assumptions and camera registration. The drawer extension holds the last recorded frame while the robot finishes a planned closure. The two views of a task may use different mounts. Navigation shows eight registered camera positions, an onboard render and a wide map. Mobile pickup uses a virtual restaurant. Camera tracks and additional robots share source recordings. The project has no physical trials or policy training.

The gallery is a static site. Open index.html locally or serve this directory over HTTP. YouTube sources require an internet connection and may restrict embedding. The locally hosted video streams use H.264. The gallery clock follows the robot. The cap CSV preserves the experimental source indices, which differ slightly from the presentation edit.

## Attribution and modifications

Footage may be trimmed, muted, cropped, resized, masked, retimed, repaired or combined with rendered geometry. Credit and source links appear in the table and in each comparison. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and [Apache 2.0](Apache-2.0.txt) apply where indicated. See the original sources for reuse terms. Project Aria sample footage is credited to Meta Platforms, Inc. and affiliates via the [Project Aria Tools repository](https://github.com/facebookresearch/projectaria_tools). The repository provides an Apache 2.0 license. The sample directory has no separate license statement.

Robot assets and reference geometry include [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and [ROBOTIS TurtleBot3](https://github.com/ROBOTIS-GIT/turtlebot3). Cooking references come from [YouCook2](https://youcook2.eecs.umich.edu/) via the [TornadoLabs index](https://huggingface.co/datasets/TornadoLabs/youcook2). The site links to the original creators and hosts only the simulated cooking footage.
