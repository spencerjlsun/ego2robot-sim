# Ego2Robot

**Object-Centric Replay of Human Video Across Robot Embodiments**

Jianli Sun · Institute of Automation, Chinese Academy of Science

[Project and interactive gallery](https://spencerjlsun.github.io/ego2robot-sim/) · [Paper](docs/Ego2Robot_Paper.pdf) · [Research film](https://spencerjlsun.github.io/ego2robot-sim/film.mp4) · [Experiment code](ego2robot/) · [Data tables](paper/tables/)

[![Human inputs paired with the registered robot camera](docs/assets/fig1.webp)](https://spencerjlsun.github.io/ego2robot-sim/)

A handle slides, a cap turns and two grippers share a load. Ego2Robot turns these object-level constraints into a robot-specific plan. It keeps the surrounding image, solves inverse kinematics with native links and hands, and records object state, commands and source timestamps on the same clock.

## Results

| Study | Unit of analysis | Main finding |
|---|---|---|
| [1 · Conversion](paper/tables/paired.csv) | 135 paired clips | Physical success 86 → 101. Strict acceptance 58 → 78. Mean observed background coverage 53.83%. |
| [2 · Transfer](paper/tables/exp2_cross_embodiment.csv) | 88 planned runs | 66 physical successes, including 45 of 67 robot substitutions. A separate [fixed-path test](paper/tables/exp2_native_transfer.csv) passes 27 of 60 changed-arm motion checks. |
| [3 · Mechanisms](paper/tables/exp3_correction.csv) | 7 mechanisms × 3 strategies | 6 planned strategies pass. The bottom-hinged opening misses the travel threshold. |
| [4 · Inference](paper/tables/exp4_agent_ablation.csv) | 30 clips × 6 strategies | Max strict acceptance rises from 33.3% to 56.7% with feedback. |
| [5 · Perturbations and feedback](paper/tables/exp5_policy.csv) | 720 perturbations and 3,000 closed-loop trials | 540 open-loop trials pass. Policy evaluation covers five tasks, four data regimes, three seeds and 50 held-out resets per seed. |

The 20 Hz [native motion sweep](paper/tables/native_scale.csv) passes 122 trajectories before local retiming and 129 after it. In a [known registration shift](paper/tables/native_sensitivity_summary.json), full-path feasibility changes from 5/960 to 913/960 with an updated IK solution.

The gallery contains 32 individually registered scenes, 3,995 timestamps and 4,844 arm samples. Each scene has synchronized human, robot-camera and wide views, with downloadable JSON and CSV poses. The photographic composites use scripted object motion. The dynamics tables measure contact-driven outcomes in controlled scenes. The [earlier protocols](paper/tables/legacy_mobile.json) include 960 Hz cap and terminal fixtures, a 40-transfer packing sequence, a frozen timing gate, wheeled navigation and a three-glass pickup.

## Reproduce

Use Python 3.10 and a C++17 compiler. Install [requirements](requirements.txt), then run the following checks from the repository root.

    python paper/source/verify_paper_numbers.py
    python ego2robot/verify_inputs.py --simulate
    python ego2robot/sim/test_embodiments.py

The [experiment guide](ego2robot/README.md) covers the corpus verifier, source dependencies, solver and native reconstruction. The [paper](paper/README.md), [site](ego2robot/site_src/README.md), [film](ego2robot/studio/README.md) and [export scripts](ego2robot/analysis/README.md) share the same [study record](paper/tables/study.json). Run the full export after completing the five experiments and their supplemental checks.

## Conversion cost and time

[Unique historical API attempts](paper/tables/costs.csv) account for 11,959,382 metered tokens, estimated at USD 327.90. The 135 Max conversions cost USD 312.35. The matched Medium and High passes add USD 15.55. The [earlier 15-case ledger](paper/tables/earlier_calls.csv) records 185,707 tokens and USD 3.03 separately. All local reruns used saved interpretations and added zero API requests. The five studies spanned 35.2 minutes. [Stage durations](paper/tables/times.csv) overlap.

## Attribution

Keep the [clip manifest](paper/tables/manifest.csv), [media credits](docs/data/media-credits.csv), [film credits](docs/data/film-credits.csv) and license notices with the corresponding material. Model assets include MuJoCo Menagerie, robosuite and Ridgeback geometry. See the [asset record](ego2robot/assets/robots/provenance.json) and [third-party notices](ego2robot/README.md). Reproduction of reference-only cases requires authorized source copies. The [earlier gallery](https://spencerjlsun.github.io/ego2robot-sim/v6/) remains available.

## Citation

```bibtex
@techreport{sun2026ego2robot,
  title = {{Ego2Robot}: Object-Centric Replay of Human Video Across Robot Embodiments},
  author = {Sun, Jianli},
  institution = {Institute of Automation, Chinese Academy of Science},
  year = {2026},
  url = {https://spencerjlsun.github.io/ego2robot-sim/}
}
```
