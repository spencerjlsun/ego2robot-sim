# Ego2Robot

**Object-Centric Replay of Human Video Across Robot Embodiments**

Jianli Sun · Institute of Automation, Chinese Academy of Science

[Explore 135 demonstrations](https://spencerjlsun.github.io/ego2robot-sim/) · [Paper](paper/Ego2Robot_Paper.pdf) · [Film](https://spencerjlsun.github.io/ego2robot-sim/film.mp4) · [Per-clip evidence](paper/tables/lineage.csv)

![Three source-registered robot replays, each shown alongside its input and workspace](docs/assets/fig1.webp)

Ego2Robot takes an object transition from a human video and searches for a feasible way to achieve it with a robot. Each episode preserves its own frame range, primary object, contact schedule, scale estimate, camera transform and gripper geometry. The gallery offers motion downloads and two robot views for every episode. It synchronizes 133 sources locally. The two internet references use the original YouTube player.

## From camera motion to robot motion

![From motion sampling and scene registration to robot control and evaluation](docs/assets/fig2.webp)

1. OpenCV decodes 51,589 frames from 135 clips. Dense flow and a robust background transform locate intervals of object movement. Twelve frames enter the first model request for each clip.
2. A second image request examines a higher-resolution reference and six disjoint frames. It estimates removal regions, supports and other moving parts. The six primary point observations are reserved for measuring image agreement. Both passes use GPT-6.3-Astra at Max effort.
3. A 20 Hz renderer combines the original camera background with depth-tested robot and object meshes. The solver retains the original hands, adaptively retimes fast intervals, and uses the same time map for the human and robot streams. Object states in this replay are scripted. The [motion audit](paper/tables/validation.csv) reads joint coordinates back from disk and evaluates forward kinematics, speeds, joint limits and penetrations.
4. The contact experiment compiles a separate 25 Hz servo program and a simplified MuJoCo world from the first reading. Its controller can make two verifier-guided revisions. The [action-to-test mapping](paper/tables/action_to_test.csv) gives the measured goal for every source action.

## Results

| Study | Protocol | Result |
|---|---|---|
| [Scale](paper/tables/exp1_full_135.csv) | One dynamics trial and one registered trajectory per clip | 94 → 100 strict simulation passes, 135/135 registered paths pass motion checks |
| [Transfer](paper/tables/exp2_cross_embodiment.csv) | Replan a simulated goal, then test fixed Cartesian sequences in a separate protocol | 62/88 task passes, 23/60 changes of arm pass fixed-timing checks |
| [Correction](paper/tables/exp3_correction.csv) | Seven mechanisms, three controls per mechanism | Terminal outcomes, contact loads and motion validity for all 21 trials |
| [Inference](paper/tables/exp4_agent_ablation.csv) | Three readings per clip on 30 matched clips | Six policies, 180 paired evaluations |
| [Robustness](paper/tables/exp5_robustness.csv) | 30 perturbations for each of 24 scenes | 402/720 task passes |
| [Imitation](paper/tables/policy_contrasts.csv) | 60 state-feedback policies, 50 shared resets each | 3,000 evaluations on five fixed fixtures |

The image comparison has 454 usable points out of 810. Median error is 4.07% of image diagonal against another reading by the same model. Holding the first position fixed gives 10.32%. See the [image measurements](paper/tables/holdout.csv), [recording-level intervals](paper/tables/cluster.json) and [full registration-shift experiment](paper/tables/native_sensitivity_all.csv). Earlier fixture, transfer and mobile protocols have separate result tables under [paper/tables](paper/tables).

## Conversion API usage

The [usage ledger](ego2robot/ledger/costs.csv) covers 342 attempts, including metered retries. The two Max passes use 5,928,682 tokens and cost an estimated USD 197.66 for 135 clips (USD 1.464 per clip). The additional 60 Medium and High requests use 338,379 tokens and add USD 5.83. Total measured usage is 6,267,061 tokens, estimated at USD 203.49. Rates per million tokens are USD 8 for uncached input, 0.40 for cached input and 40 for output. The concurrent experiment took 94.5 minutes from source decoding through evaluation. [Stage times](paper/tables/times.csv) overlap.

## Reproduction

Install the packages with CPython 3.10 and a C++17 compiler. Follow [corpus preparation and attribution](ego2robot/corpus/README.md) to obtain the source excerpts in `ego2robot/corpus/clips/`. The 130 open clips and five external or project references have different terms. A full replay requires the exact source hashes in the manifest.

```sh
python -m pip install -r requirements.txt
cd ego2robot
python reproduce.py restore
python reproduce.py simulate --workers 2
python reproduce.py render --workers 4
python reproduce.py experiments --workers 2
python reproduce.py verify
```

The restoration step installs the [source observations](ego2robot/inputs/observations.json.gz) and rebuilds the contact sheets. Simulation and rendering regenerate the worlds, control programs, joint sequences and videos. For new paid readings, use a clean checkout, supply `OPENAI_API_KEY` and `ASTRA_BASE_URL` through the process environment and replace the restore step with `python reproduce.py generate --live --workers 3`. The gateway must support the Responses API and the specified model and effort settings. Fresh readings can differ from the published measurements.

The [fixture protocols](ego2robot/legacy_controls), [mobile audit](ego2robot/legacy_mobile) and [two-clip transfer](ego2robot/legacy_transfer) document their own source requirements. The [report source](paper/source) reads the frozen tables. Run `python figures.py`, `python facts.py` and `tectonic Ego2Robot_Paper.tex` from that directory. The project page is a static site under [docs](docs). A local preview is available with `python -m http.server 8000 --directory docs` at the repository root. The [film source](ego2robot/studio) uses macOS Helvetica Neue and Menlo, OpenCV, FFmpeg and a synthesized score.

See [CITATION.cff](CITATION.cff) for attribution and [SHA256SUMS](SHA256SUMS) for file integrity.
