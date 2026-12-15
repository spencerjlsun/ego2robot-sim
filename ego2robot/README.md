# Ego2Robot implementation

The pipeline samples a human video, identifies objects and task constraints, builds a compact MuJoCo scene, then replays robot commands under a physics critic. Human and simulated views share the source timeline through a frame mapping. The paper reports simulation outcomes.

## Environment

Run all commands at the repository root. The reference setup uses CPython 3.10, a POSIX system, a C++17 compiler available as `c++`, and curl for downloading authorized datasets. The CPU renderer does not require an OpenGL context.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Checks that run offline

```sh
python ego2robot/sim/test_embodiments.py
python ego2robot/corpus/verify_corpus.py --manifest-only
python paper/source/verify_paper_numbers.py
python -m unittest -v ego2robot.agent.test_transport ego2robot.agent.test_physics
```

The first command simulates the eight registered configurations spanning seven robot families and writes QA images and per-configuration metrics to `ego2robot/sim/qa/`. The two Ridgeback layouts share a family. The manifest audit compares all 135 entries against the reviewed source plan. The paper audit checks seven tables and the API ledger against the published numbers, including the distinction between the physics predicate and the stricter acceptance criteria. The unit tests mock HTTP and simulate controller fixtures locally.

## Run one episode

Start with a short open example from the Grid AI kitchen footage. The first command downloads a source recording, verifies its checksum and encodes the selected window. The second runs local motion analysis and writes a five-frame strip and measurements to `ego2robot/results/examples/`.

```sh
python ego2robot/corpus/build_corpus.py --episode gridai_04-00720
python ego2robot/run_episode.py --episode gridai_04-00720
```

A local RGB clip can also be distilled directly. Use a single interaction, ideally 5–30 seconds at 15–30 Hz. The family names and robot keys appear in the [manifest](../paper/tables/manifest.csv).

```sh
python ego2robot/run_episode.py --video demo.mp4 --family articulated --label "Slide the drawer open" --robot iiwa
```

### Optional live conversion

Provide `OPENAI_API_KEY` and `ASTRA_BASE_URL` in the process environment via a secret manager. The [environment template](../.env.example) lists the variable names. The Python client reads the environment directly. Use a trusted HTTPS Responses API origin or base path ending in `/v1` that supports the paper's model, `gpt-6.3-astra`, and its reported reasoning effort and usage fields. Access depends on the provider.

```sh
python ego2robot/run_episode.py --episode gridai_04-00720 --live --render
```

The live option sends visual evidence and task metadata to the configured provider and may incur charges. The default effort is `max`. The critic allows up to two repair rounds. The paper's price assumptions are embedded in the ledger calculation. Check the provider's current charges separately. Generated ledgers, caches, source videos, and experiment outputs are excluded by `.gitignore`.

Review `result.json`, `history.json`, `trace.npz`, and the final world specification together. A saved simulation may still fail a task predicate or a critic check. Rendering also produces comparison, stabilized composite and wide-view MP4 files. The [agent documentation](agent/README.md) describes constraints and failure interpretation. The [simulation guide](sim/README.md) describes units, proxies and robot-specific adapters.

## Reproduction scope

The [corpus guide](corpus/README.md) explains acquisition and decoding. The default build covers the 130 open clips. Five additional local reference recordings are required for the exact 135-episode benchmark. The published tables and figure inputs support offline analysis without those raw recordings. Live model outputs and costs can vary.

For the full benchmark, first obtain all inputs and run the full verification in the corpus guide. Run the scripts below in numerical order. Experiments 1 and 4 issue API requests. Experiments 2, 3 and 5 reuse outputs produced in Experiment 1. Experiment 5 runs behavior cloning and evaluates it in closed-loop simulation. The controlled cap and oven tests are separate from the primary video conversion rate.

```sh
python ego2robot/experiments/run_exp1_scale.py
python ego2robot/experiments/verify_exp1.py
python ego2robot/experiments/run_exp2_cross_embodiment.py
python ego2robot/experiments/run_exp3_correction.py
python ego2robot/experiments/run_exp4_agent_ablation.py
python ego2robot/experiments/run_exp5_robustness_policy.py
python ego2robot/experiments/verify_exp2345.py
```

See [experiment protocols](experiments/EXP2345.md) for cohort selection, controls and policy evaluation.

## Attribution

The [source catalog and media credits](corpus/README.md) list HoyerChou under Apache 2.0, and Galafinger Labs, SmartDeer, Humyn Labs, AxonData and Grid AI under CC BY 4.0. Credit for source recordings remains with the respective creators. Derived figures and videos include excerpts, cropping, resampling, background compositing, robot overlays and simulated views. The three project recordings and two external YouCook2 references retain separate terms.

Robot assets use [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [robosuite](https://github.com/ARISE-Initiative/robosuite) and Clearpath Ridgeback geometry. The [model provenance](assets/robots/provenance.json) records mesh substitutions. The robot tree includes notices for [Panda](assets/robots/panda/LICENSE), [iiwa14](assets/robots/iiwa14/LICENSE), [UR5e](assets/robots/universal_robots_ur5e/LICENSE), [Robotiq](assets/robots/robotiq_2f85/LICENSE), [Allegro](assets/robots/wonik_allegro/LICENSE), [Ridgeback](assets/robots/ridgeback/assets/LICENSE) and [robosuite](assets/robots/LICENSE_robosuite). Modifications include end-effector mounting, mobile and dual-arm composition, fitted gripper pads and proxy Allegro geometry. Keep these notices with redistributed assets.
