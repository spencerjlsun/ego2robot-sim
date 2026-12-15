# Ego2Robot

**Selective Code-World Reconstruction and Embodiment-Aware Retargeting from Egocentric and Internet Video**

Jianli Sun · Institute of Automation, Chinese Academy of Science

[Project page](https://spencerjlsun.github.io/ego2robot-sim/) · [Paper](docs/Ego2Robot_Paper.pdf) · [Film](https://spencerjlsun.github.io/ego2robot-sim/#film) · [32 interactive examples](https://spencerjlsun.github.io/ego2robot-sim/#gallery) · [Experiment tables](paper/tables/) · [BibTeX](docs/citation.bib)

[![Ego2Robot research film](docs/assets/social.jpg)](https://spencerjlsun.github.io/ego2robot-sim/#film)

Ego2Robot converts a human video into a robot demonstration in MuJoCo. It models the objects, fixtures and obstacles that determine contact, while preserving a stabilized image of the environment. The target robot chooses a grasp and a path that reproduce the object interaction. A bounded critic can propose two rounds of repairs under fixed verification thresholds.

## Explore the results

- Compare [a tabletop transfer](https://spencerjlsun.github.io/ego2robot-sim/?case=hoyer_pick-03060#gallery), [a drawer pull](https://spencerjlsun.github.io/ego2robot-sim/?case=v6_open_drawer#gallery), [a moving dual-arm proxy](https://spencerjlsun.github.io/ego2robot-sim/?case=gridai_05-01290#gallery) and [a failed reach](https://spencerjlsun.github.io/ego2robot-sim/?case=galafinger_03-00000#gallery). Each example provides an end-effector trajectory, a human excerpt, a stabilized composite and a full physics view. The whisking example uses an external YouTube player for its human input.
- [Switch robots in a shared scene](https://spencerjlsun.github.io/ego2robot-sim/#transfer) and inspect physical outcomes, inverse kinematics and contact.
- [Inspect the results](https://spencerjlsun.github.io/ego2robot-sim/#results) or [download the API ledger](paper/tables/costs_v7.csv). The gallery is curated. The table below reports the full experiments.

| Study | Scope | Finding |
| --- | --- | --- |
| [Conversion](paper/tables/exp1_full_135.csv) | 135 clips, eight task families, seven robot families | Strict acceptance increased from 42.96% to 57.78% after repair. The final physical predicate passed in 101/135 cases. The mean observed photographic fraction was 56.90%. |
| [Transfer](paper/tables/exp2_cross_embodiment.csv) | 24 accepted source scenes, 88 target evaluations including baselines | Recompilation incurred $0.00 in additional inference fees. On 16 stationary scenes, Panda passed 16, iiwa14 passed 13 and Panda with Allegro passed eight. |
| [Contact mechanics](paper/tables/exp3_correction.csv) | Seven mechanisms, three variants per mechanism | Dual-pin pre-alignment achieved 9.96 mm engagement with 0.0 N rim load at 800 Hz. The cap used a controlled fixture. The oven was a reversed cabinet proxy. |
| [Inference cost](paper/tables/exp4_agent_ablation.csv) | Six strategies on 30 matched episodes | Cached single-pass High averaged $0.212 per episode with 6.7% strict acceptance. All-Max with a critic averaged $3.146 with 56.7% strict acceptance. |
| [Policy utility](paper/tables/exp5_policy.csv) | 720 open-loop perturbations and 3,000 held-out closed-loop MuJoCo rollouts | With 25 verified scene variants, behavior cloning reached 100% on dual-pin insertion, 33.3% on cup rotation and 31.3% on mobile tray transport. Policies used privileged simulator state. |

The primary 135-clip conversion used 10,893,382 reported tokens for an estimated $312.3548, or $2.3137 per episode. Including consultation, pilot and ablations, the ledger contains 12,176,471 reported tokens and $334.5200 in estimated API fees. Of 431 attempts, 398 returned usage. Charges for the remaining 33 are unknown.

## Run the offline checks

Use Python 3.10 on a POSIX system with a C++17 compiler. Run from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
python ego2robot/sim/test_embodiments.py
python ego2robot/corpus/verify_corpus.py --manifest-only
python paper/source/verify_paper_numbers.py
```

The first command checks eight robot configurations. The two mobile layouts share a family. The second checks the 135-entry manifest without downloading recordings. The third recomputes the reported statistics from published tables and the [offline audit extract](paper/checks/).

## Convert a clip

[Implementation guide](ego2robot/README.md) · [Data acquisition](ego2robot/corpus/README.md) · [Agent](ego2robot/agent/) · [Simulator](ego2robot/sim/) · [Five experiments](ego2robot/experiments/)

```sh
python ego2robot/corpus/build_corpus.py --episode gridai_04-00720
python ego2robot/run_episode.py --episode gridai_04-00720
```

This downloads one open example and runs local keyframe selection. For live conversion, supply `OPENAI_API_KEY` and `ASTRA_BASE_URL` through the process environment and use `--live --render` with a compatible Responses endpoint. See [.env.example](.env.example). Live calls incur provider fees. Keep credentials outside version control.

The [paper sources](paper/source/) include vector figures, LaTeX, BibTeX and portable figure scripts. The [project website](docs/) is a static GitHub Pages site. Serve that directory with an HTTP server supporting range requests to test media seeking. The [earlier gallery](https://spencerjlsun.github.io/ego2robot-sim/v6/) remains available.

## Data and attribution

The [manifest](paper/tables/manifest.csv) records 130 openly licensed clips under Apache 2.0 or CC BY 4.0, three academic references and two external YouTube references. Recreate the open subset with the corpus builder. The full benchmark additionally requires authorized local copies of the five references.

Credit for source imagery remains with the named creators. The [gallery credits](docs/data/media-credits.csv) and [film credits](docs/data/film-credits.csv) list sources, licenses and edits. The film retimes, crops and composites excerpts and adds original simulation footage, graphics and music. Robot geometry draws on [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [robosuite](https://github.com/ARISE-Initiative/robosuite) and Clearpath Ridgeback. Preserve [model provenance](ego2robot/assets/robots/provenance.json) and the [third-party notices](ego2robot/README.md) when redistributing assets. Font licenses accompany the [web fonts](docs/assets/fonts/).

## Citation

```bibtex
@techreport{sun2026ego2robot,
  title = {{Ego2Robot}: Selective Code-World Reconstruction and Embodiment-Aware Retargeting from Egocentric and Internet Video},
  author = {Sun, Jianli},
  institution = {Institute of Automation, Chinese Academy of Science},
  year = {2026},
  url = {https://spencerjlsun.github.io/ego2robot-sim/}
}
```
