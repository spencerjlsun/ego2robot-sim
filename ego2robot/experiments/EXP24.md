# Transfer and paired policy studies

Run these commands from the code directory once the current registration jobs, experiment 1 and native exports finish. The paired policies share the same input images. The source cohorts were selected before simulation.

```sh
python -B experiments/run_exp1_scale.py --matched
python -B experiments/run_exp2_cross_embodiment.py --workers 2
python -B experiments/run_exp2_native_transfer.py --workers 2
python -B experiments/run_exp4_agent_ablation.py --workers 2
python -B experiments/verify_exp24.py
```

## Controlled transfer

The first 16 IDs in [matched.json](../inputs/matched.json) under `exp2` cross four single-arm targets. The next eight cross three fixed or mobile configurations. The last ID provides a separate cap diagnostic. All trials use the current Max interpretation and selected repaired scene of their source. Every target runs an independent MuJoCo rollout. The primary score counts the terminal object predicate with workspace and clearance checks. An intersecting start or unstable simulation counts as a failure. The rate columns for IK and contact use completed simulations.

Of the 88 trials, 12 insertion trials use the controlled dual-pin gauge. The summary reports this block and the standard-hand block separately. In a mobile tray transfer, a rigid translation maps the fixed-arm mounting center to the parked chassis center at a height of 0.75 m. The objects, camera, landmarks, goal and all commands undergo the same translation. This preserves their placement relative to a source bench whose mounts were set back for loading clearance. A transfer from a mobile platform to a fixed mount retains the world goal and drops the chassis stopping condition. The four cap trials and one image reference are separate. The reference contributes only to visualization.

The episode and target columns link each row of `results/exp2_cross_embodiment.csv` and `results/exp2_cap_supplement.csv` to `results/exp2_runs/<episode>/<target>`. The stored verification file and servo trajectory contain the terminal metrics and states. Infinite clearance indicates a scene with no obstacles. The source file digests and a digest of the physics fields in each source result live in `exp2_input_sha256.json`.

## Native transfer

The [20 matched fixed-base, single-arm cases](../inputs/exp2_native_ids.json) cross four native platforms. A precision Panda uses standard Panda fingers. The 20 source-platform runs and 60 platform changes appear separately in `results/exp2_native_summary.json`. The solver preserves target positions, object tracks, camera, base and source timing. Each parallel-jaw target starts with a fixed platform convention. It can try exchanging the two contact pads with one constant 180° roll if the first track fails. Selection prefers a complete pass, then fewer IK misses, fewer penetrating frames, fewer failed checks and lower peak normalized speed. Each run starts at the home pose. No gauge is present. Each of the paired stills uses the same source instant across platforms and retains all visible geometry.

Every frame must meet the TCP tolerance of 1 mm and 0.01 rad. The motion check also requires joint limits, radius 0.25–0.80 m, height at least 0.01 m, and self or table penetration at most 1 mm. The peak speed limits are 0.60 m/s, 1.50 rad/s and 2.175 rad/s per arm joint. This is a kinematic test with prescribed object motion. The controlled transfer block measures object outcomes under simulated contact. The archives in `results/exp2_native_runs` contain target and FK poses, joint states, speeds and errors.

## Six paired policies

The 30 IDs under `exp4` in [matched.json](../inputs/matched.json) include three or four clips from each of eight families. The current run produces a Medium, High and Max registration from the same image of each clip. Experiment 1 supplies the Max initial simulation and verifier-guided local repair. Each adaptive route uses the full Max branch if its first pass fails the strict checks. A rejected compilation counts as a failure. Thus 90 registrations supply 180 paired outcomes. The adaptive policies are evaluated by combining measured branches. No additional inference is necessary to compute those routes.

`results/exp4_per_episode.csv` records every policy outcome, charge and call ID. `results/exp4_agent_ablation.csv` reports policy-level means. In `results/exp4_summary.json`, the field `live_audit` covers the additional Medium and High requests. The field `unique_audit` also includes Max and deduplicates shared attempts. Policy totals overlap. Costs include every metered attempt at USD 8, 0.40 and 40 per million uncached input, cached input and output tokens respectively. The ledger identifies attempts without token counts. Summed API latency uses reported request durations and can exceed elapsed time under concurrency. Local simulation and report construction times appear separately in `results/exp4_runtime.json`. The ten-use rate is an amortization scenario.

## Readback

[exp4_pairs.py](exp4_pairs.py) writes `results/exp4_paired.json` from the paired outcome rows. The file includes all policy comparisons for both the strict and the physical predicates. The two-sided exact McNemar test counts discordant clips. A second exact test groups clips by source video SHA-256 and swaps all policy labels together within each recording. It compares the absolute total score difference to its sign-flip distribution. The reported p values are exploratory and unadjusted.

[verify_exp24.py](verify_exp24.py) checks the paired cohorts, metrics, stills, ledger and FK of every transferred frame. [paired_evidence.py](paired_evidence.py) checks each selected contact sheet against its digest and each registration against its input signature, model output and ledger linkage. The 30 matched triples must each use one identical image and three distinct effort signatures. The independent historical cap transfer in [legacy_transfer](../legacy_transfer/README.md) does not supply any scene, command or observation to these studies.
