# V8 transfer and routing studies

Run from the study root after the 135-episode simulation and the 32 native V8 scene exports. Every command uses local inputs.

```sh
python experiments/run_exp2_cross_embodiment.py --workers 2
python experiments/run_exp2_native_transfer.py --workers 2
python experiments/run_exp4_agent_ablation.py --workers 2
python experiments/verify_exp24.py
```

## Controlled transfer

The source IDs and target sets in `run_exp2_cross_embodiment.py` freeze the original cohort. Group A crosses 16 source scenes with four arms. Group B crosses eight scenes with three configurations. Task success uses the terminal object-state predicate of each compiled scene. The 12 controlled insertion trials use the original two-pin gauge. A matched tray station moves vertically by 0.75 m for a parked mobile platform. Transferring a mobile task to a fixed mount retains the world goal and drops the chassis stopping condition. Four additional cap trials and one visual reference run separately. The reference contributes only to the image gallery. Every view retains all robot links.

`exp2_cross_embodiment.csv` and `exp2_cap_supplement.csv` give trial-level metrics. The per-trial verification and state trajectories live under `exp2_runs`. Clearance is infinite for scenes with no obstacles. The timing in `exp2_runtime.json` includes rendering all 34 stills.

## Native transfer

All 20 fixed-base single-arm registrations cross four native targets. The Panda with a precision task uses the same standard jaws as the Panda reference. The 20 source-platform replays and 60 platform changes are reported separately in `exp2_native_summary.json`. Target positions, object poses, base, camera and source timing remain fixed. The algorithm starts with a fixed platform-specific wrist convention. A parallel-jaw target can exchange pads with a constant 180° roll if the initial track fails. Selection prefers a full pass, then fewer IK misses, fewer penetrating frames, fewer failed checks and lower peak normalized speed. Every track has its own IK solve from the robot home configuration, followed by a complete FK readback. Per-frame target and FK poses, joint states, speed traces and errors live in `exp2_native_runs`.

The motion test requires every frame to reach 1 mm and 0.01 rad, stay within joint limits, maintain radius 0.25–0.80 m and height at least 0.01 m, and keep self or table penetration at or below 1 mm. Peak limits are 0.60 m/s, 1.50 rad/s and 2.175 rad/s per arm joint. Object motion is prescribed for this kinematic test. The controlled transfer block above measures object-state outcomes under simulated contact. `exp2_native_stills` uses the same instant across arms. For the whisk task this is early retreat, when the fixed camera clears the iiwa forearm.

## Six matched policies

The 30 source IDs in `exp4_inputs.json` preserve the original sample, including five pilot cases. Each family contributes three or four clips. The file supplies 60 frozen Medium and High interpretations. Experiment 1 supplies the corresponding Max perceptions and candidate repairs. Each simulation receives the corresponding robot and source resolution. The same strict predicates govern all routes. Compilation failures count as failures. Each adaptive route uses the full Max result only when its own first pass fails.

`exp4_per_episode.csv` includes all 180 policy outcomes. `exp4_agent_ablation.csv` reports means for the six paired policies. `exp4_summary.json` reports the union of historical request IDs, including retries. The 81 calls in `experiments/exp4_costs.csv` are the additional historical requests beyond `ledger/costs.csv`. The model tariff recorded in these ledgers is USD 8 per million uncached input tokens, USD 0.40 per million cached input tokens and USD 40 per million output tokens. Summed request latency includes unmetered attempts. Reuse across policies means policy-level estimates overlap. The rerun makes zero additional API requests. `exp4_runtime.json` separates local simulation from reporting. The two stages can be scheduled independently with `--collect-only` and `--report-only`.
