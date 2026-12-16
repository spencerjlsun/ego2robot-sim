# Agent interface

`run_episode.py` accepts a row from the [source manifest](../corpus/manifest.csv) or a local RGB clip. The default mode extracts motion evidence locally. With `--live`, the pipeline sends selected visual evidence, the task label and robot metadata to a configured Responses endpoint. It requests `gpt-6.3-astra` with Max reasoning effort by default.

## Evidence and scene compilation

`keyframe_distiller.py` measures optical flow and camera motion, identifies likely changes of contact, and selects five indexed observations. The perception contract in `response_format.py` associates event ranges and object roles with visual evidence. `perception_agent.py` validates each returned interpretation before passing it to `scene_compiler.py`. The compiler converts primitive geometry, camera estimates and control plans into a MuJoCo model and a 25 Hz action sequence.

`agent.pipeline.process_episode` accepts a manifest row, an optional `embodiment_id`, an `effort`, a `max_repairs` limit and an output directory. Use separate output directories for independent runs. `baseline_mode` selects `astra_corrected`, `direct_1to1` or `gaussian_smooth`. To compare trajectories on the same scene, compile the same selected specification under each mode.

## Feedback and visibility

The verifier tests the object-state predicate, IK coverage, robot contacts, workspace bounds, rim loads, camera residuals and orientation. The critic receives measured diagnostics. A revised proposal must improve the verifier ranking without introducing a new failure. A single live episode permits two repair rounds by default. The archive replays each recorded proposal against the current simulator.

`world_spec.json` records object approximations and omissions. `commands.json`, `history.json` and `trace.npz` link the selected action sequence to measured states. The live renderer composites a compact scene on a registered background. The 32 calibrated replays use the dedicated [native scene plans](../native/plans) and their own 20 Hz timing. Both paths retain visible robot geometry even when a foreground link occludes the object.

## Live transport and accounting

Configure `ASTRA_BASE_URL` and `OPENAI_API_KEY` through the process environment. The client accepts a trusted HTTPS origin or base path and sends Responses requests to one host. The [example](../../.env.example) lists the available variables. `MAX_CONCURRENCY` controls the per-process request limit. The adapter accepts JSON or server-sent events and validates returned effort, model and usage fields.

Each live attempt receives a local ledger row. `ledger/live_costs.csv`, `ledger/raw_calls/` and `api_cache/` belong to the local run. The benchmark reads the frozen `ledger/costs.csv` and `experiments/exp4_costs.csv`. It can run entirely offline once the input clips are available.
