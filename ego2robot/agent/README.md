# Ego2Robot-Agent

The pilot requires the open subset and a configured Responses endpoint. The consultation and pilot commands can incur charges. For offline tests, run the unittest command alone.

```sh
python ego2robot/agent/consult_astra.py
python ego2robot/agent/run_pilot.py
python -m unittest -v ego2robot.agent.test_physics ego2robot.agent.test_transport
python -m ego2robot.agent.verify_pilot
```

The pilot first obtains the design review or reuses its validated disk entry. The published review is preserved in `agent/astra_design_notes.json`. New consultations use `api_cache/reviews/` and retain their own response provenance. The immutable developer prefix includes the reviewed instructions for all seven topics, the perception contract and eight family guides. If the review fails, the pilot saves clip analyses and an incomplete report and exits nonzero. Rerunning the pilot resumes from cached JSON. No alternate model is selected automatically.

## Live transport and review

The client admits six requests per process by default, configurable via MAX_CONCURRENCY. Perception and repair send max effort without an output cap. A 429 or 503 pauses new starts for 10–15 seconds across threads. Socket and transient HTTP/SSE failures get up to ten attempts with randomized exponential backoff. The timeout applies to socket inactivity during streaming. Invalid structured outputs are limited to three failed validations. Each attempt has an independent ledger row. Never infer a zero charge from missing usage. If perception was started in a separate process, the optional environment variable `EGO_PREFETCH_WAIT_S` lets the pilot wait for the matching atomic cache entry before sending an identical request. The default is zero.

The review is matched to its original cached response and successful max-effort ledger row. This allows the shared prompt to incorporate the recommendations without recursively commissioning another review. The extended perception contract records frame evidence, contact status, support transitions, mask ownership, scale assumptions and landmark provenance. A camera-only diagnostic supplies signed residuals and a bounded least-squares suggestion using fixed observations. The critic can accept, modify or reject this suggestion.

## Episode processing

Import `process_episode` from `ego2robot.agent.pipeline` and pass a manifest row. The default model is `gpt-6.3-astra`, with max effort and up to two critic rounds. Use `effort`, `enable_critic`, `max_repairs`, `render_video`, and a distinct `out_dir` for each experiment. Use `baseline_mode` with `astra_corrected`, `direct_1to1`, or `gaussian_smooth`. For motion comparisons, disable the critic on the corrected run. Both baselines use linear interpolation of the same five estimated hand samples, the latter with a three-sample Gaussian filter. They retain the initial MuJoCo world, start configuration and number of commands. To compare against a repaired world, pass the selected saved spec directly to all three `compile_scene` calls.

Each episode folder holds the five-tile strip, motion data, specs, compiled proxies, commands, qpos trace, call IDs, verification history and selected result. Motion array columns are mean flow, mean residual, skin residual RMS, mean squared camera displacement and mean squared non-skin residual in analysis pixels. Summary RMS values are converted back to source pixels. The index badges are sampling hints. Video uses the event graph's source interval resampled to the servo trace. The exporter decodes all three videos and checks three double-resolution images per view.

## Interpretation

* Each rollout models one interaction. A box can represent a sponge, a hollow cup uses upright yaw reorientation, the precision tool is integrated, and a loaded tray moves as a single body. When a receiving basket is provided, the stationary tray ends seated inside a widened basket with the grippers still engaged. Without a basket it ends supported on the table. The mobile task starts with the tray between both grippers. Additional activities, such as loading a glass, are outside that predicate. Inspect `world_spec.json` for clamping, proxy assumptions and omitted entities.
* The underlying pick/place predicate tests position. The agent additionally checks yaw and tilt from the final MuJoCo pose. The default camera threshold is 40 source pixels. Landmarks and scale are monocular estimates, so reprojection measures internal consistency. Masks are approximate rectangles plus skin detection. Fixed views use a stabilized plate around tile zero. The mobile view updates the plate in temporal windows and uses a virtual robot camera following base translation and yaw to keep the tray in view. The mobile calibration refers to the earlier source reference frame and is evaluated separately from this render camera. The precision ego view cuts away proximal links 0 through 6 where the forearm would block the calibrated overhead camera. Wide views and physics retain the entire arm. A diagnostic time is a servo sample, while the reported aggregate loads and collision counts include physics substeps.
* A proposal cannot change goals, observations, tolerances or physics settings. One intervention is allowed per attempt, with cumulative bounds measured from the original baseline. The critic may abstain. The history preserves rejected candidates and the host rolls back newly failing checks. The final selected pass prioritizes task success, collision avoidance, and fewer failed checks. Execution errors and unresolved verifier checks remain distinct.
* Disk hits preserve the original call ID and incur no new request. Only provider usage can establish server caching. Unknown cost and usage stay blank in the ledger. The summary checks that successful calls have usage and that at least one reports cached input. The linked cost covers selected successful responses including consultation. Lifetime ledger totals include previous and failed attempts with available usage. Cache reuse is reported as observed only from provider telemetry on an episode call. A nonzero exit indicates incomplete processing or unverified accounting.
* The offline regression cases use local fixture geometry and real MuJoCo. They never populate pilot results, the API cache or the ledger.


## Independent verification

`verify_pilot` checks the fixed cohort, extended specs, review, response-cache linkage, ledger fields, immutable landmarks and selected repair history. It rebuilds each scene from the stored world, replays the stored commands with the original start state, compares the full sampled trajectory and verifier outputs, and decodes every MP4 and PNG. It writes media hashes, replay results and the summary hash to `verification.json`. The summary separates pipeline completion from physical success and additional checks. A completed pilot can contain a failed task. Read `task_successes`, `all_checks_passed`, and each episode’s `remaining_issues` together.


## Full conversion benchmark

After building the full corpus with authorized local inputs, run `python ego2robot/experiments/run_exp1_scale.py` from the project root. The first manifest episode runs before the six-worker pool. A restart checks the clip hashes, committed results, live call provenance, histories, traces and plate measurements before skipping work. The shared ledger includes unrelated pilot calls. Follow each episode's call_ids.json to isolate this experiment. Unmetered requests remain unpriced.

A successful CSV row requires the physical predicate and every critic check. The raw initial and final MuJoCo metrics remain in result.json. The cache rate is the fraction of input tokens reported cached by the provider. API time sums recorded request durations, excluding cooldown and backoff. Simulation time sums compilation and rollouts, including rejected proposals. When no obstacle exists, the raw null distance becomes positive infinity in the CSV (the infimum of an empty set). Never average those entries with measured distances.

The preservation ratio counts observed plate pixels outside the rendered foreground at every saved servo sample, excluding inpainting. Fixed views register a spread of frames across the clip. Mobile views use local windows. Registration rejects large viewpoint shifts or inconsistent overlaps. The showcase prioritizes full passes then dataset, task and strategy diversity. Failed verification remains labeled in the grid. Run `python ego2robot/experiments/verify_exp1.py` for an independent replay and ledger and media audit.

The response format in `response_format.py` derives its enums from the static developer contract. The transport requests strict structured decoding for perception, while retaining local schema and evidence validation. The run uses a shared six-slot gateway pool. Creating `ego2robot/results/.pause` lets the active pool finish its current work before exiting. Remove that marker before restarting. Episode call IDs include earlier attempts. When present, `current_call_ids` identifies the attempts used on the resumed pass. The summary distinguishes metered attempts, unmetered IDs, and verified responses.

For a calibrated view that starts almost entirely inside the iiwa arm, the renderer hides proximal links through link 6 for the entire ego view, as for precision. Wide views always show the full model. Temporal recovery can still leave visible seams or residual human pixels. The preservation fraction quantifies the contribution of observed background pixels.

A mobile reach or pickup uses a separate base-stop speed and pose check. If an obstacle overlaps the initial chassis, the compiler searches for a nearby free initial position while retaining obstacle and goal coordinates. A tray or hand starting inside a receiver wall requires a separate loading position. These adjustments are recorded in the episode's proxy notes. The drawer, vertical cabinet door, downward oven hinge and horizontal flap use different contact paths. An instrumented collar tests insertion and, when polishing, contact with the inner wall under the load limit. A precision cap uses the jaw configuration. A rigid aggregate can represent a two-hand load or a folding subtask. These checks apply to the selected physical interaction and cannot establish fidelity to every action in the source.
