"""Pool matched transfer trials and report source-cluster uncertainty."""

from run import Path, read, write, argparse, np, ROBOTS, HANDS
from verify import rows, yes, bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = args.out
    transfer = rows(d / "transfer.csv")
    poses = rows(d / "hand_motion.csv")
    summary, station, bottles, objects, hand, verified = [
        read(d / (s + ".json"))
        for s in ["summary", "station", "bottles", "objects", "hand_motion", "verification"]
    ]
    groups = verified["source_groups"]
    keys = sum(groups, [])
    assert verified["verified"] and len(set(keys)) == len(keys) == 64
    new = {r["id"] for r in rows(d / "objects.csv")}

    def motion_table(keys):
        table = {}
        for target, robots in [(r, [r]) for r in ROBOTS] + [
            ("changed_original_three", ROBOTS[1:-1]),
            ("changed", ROBOTS[1:]),
        ]:
            select = [r for r in transfer if r["robot"] in robots and r["id"] in keys]
            fixed, rp = [[x for x in select if x["protocol"] == label] for label in ("fixed", "replan")]
            assert len(fixed) == len(rp) == len(keys) * len(robots)
            table[target] = dict(
                n=len(fixed),
                ik=sum(yes(r["all_ik"]) for r in fixed),
                motion=sum(yes(r["motion_pass"]) for r in fixed),
                replan=sum(yes(r["motion_pass"]) for r in rp),
            )
        return table

    def hand_table(robots):
        samples = {}
        for k in keys:
            dif = []
            for robot in robots:
                direct, tripod = [
                    next(r for r in poses if r["robot"] == robot and r["id"] == k and r["method"] == m)
                    for m in ("direct", "tripod")
                ]
                prior = next(
                    r for r in transfer if r["robot"] == robot and r["id"] == k and r["protocol"] == "fixed"
                )
                assert all(prior[s] == direct[s] for s in ["motion_pass", "failures", "all_ik"])
                dif.append(int(yes(tripod["motion_pass"])) - int(yes(direct["motion_pass"])))
            samples[k] = dif
        counts = {}
        for name, batch in [("all", keys), ("additional", new)]:
            x = np.array([samples[k] for k in batch])
            counts[name] = dict(
                n=x.size,
                gains=int((x > 0).sum()),
                losses=int((x < 0).sum()),
                **{
                    m: sum(
                        yes(r["motion_pass"])
                        for r in poses
                        if r["id"] in batch and r["robot"] in robots and r["method"] == m
                    )
                    for m in ("direct", "tripod")
                },
            )
            assert counts[name]["tripod"] - counts[name]["direct"] == int(x.sum())
        counts["gain_pp"] = bootstrap(groups, samples)
        return counts

    pooled = []
    for a, b in zip(bottles["cases"], objects["cases"]):
        assert (a["robot"], a["setback_m"]) == (b["robot"], b["setback_m"])
        pooled.append(
            dict(
                robot=a["robot"],
                setback_m=a["setback_m"],
                **{
                    h: a[h] + b[h]
                    for h in ["n", "motion_pass", "terminal_pass", "physics_pass", "task_and_motion"]
                },
            )
        )
    seconds = {
        k: x["wall_s"]
        for k, x in zip(
            (
                "motion_registration_station",
                "bottle_16",
                "additional_5",
                "hand_motion",
                "independent_checks",
            ),
            (summary, bottles, objects, hand, verified),
        )
    }
    result = dict(
        trajectories=len(keys),
        recording_groups=len(groups),
        frames=summary["fixed"]["panda"]["frames"],
        arm_samples=summary["fixed"]["panda"]["arm_samples"],
        additional_ids=sorted(new),
        fixed_clock=motion_table(keys),
        additional=motion_table(new),
        registration=dict(
            pairs=summary["sensitivity"]["fixed"]["n"],
            fixed=summary["sensitivity"]["fixed"]["passed"],
            retarget=summary["sensitivity"]["retarget"]["passed"],
            fixed_median_rms_mm=summary["sensitivity"]["fixed"]["median_rms_mm"],
            retarget_median_rms_mm=summary["sensitivity"]["retarget"]["median_rms_mm"],
            gain_pp=verified["registration_gain_pp"],
        ),
        station_motion=[{h: x[h] for h in ("setback_m", "n", "ik", "passed")} for x in station["stations"]],
        station_gain_100mm_pp=verified["iiwa_100mm_gain_pp"],
        motion_and_contact=dict(
            bottles=[v["task_and_motion"] for v in bottles["cases"]],
            additional=[v["task_and_motion"] for v in objects["cases"]],
            pooled=pooled,
            substeps=bottles["substeps"] + objects["substeps"],
            trial_count=verified["dynamic_trials"],
            rule="Common motion limits plus each group’s original free-body checks. The first row is the Panda control, followed by five iiwa setbacks in ascending order.",
        ),
        dexterous_motion={
            **{robot: hand_table([robot]) for robot in HANDS},
            "both": hand_table(HANDS),
            "iiwa_thumb_cap_passes": hand["iiwa_allegro_thumb_cap"]["passed"],
            "direct_iiwa_peak_flange_thumb_mm": [
                hand["iiwa_allegro_direct"][x] for x in ("flange_thumb_min_mm", "flange_thumb_max_mm")
            ],
            "scope": "Each arm uses its original static base. The calibrated three-digit opposition frame follows the same path and clock. These tests evaluate joint kinematics and collision geometry.",
        },
        conditions="Translation error at most 1 mm, angular error at most 0.01 rad for every arm at every frame. Arm joint speed at most 2.175 rad/s, TCP speed at most 0.6 m/s, angular speed at most 1.5 rad/s. Radius 0.25–0.80 m, height at least 0.01 m, model joint limits, maximum self, inter-arm and support penetration 1 mm.",
        seconds=seconds,
        wall_s=sum(seconds.values()),
        timing_definition="Sum of completed experiment wall times, including independent readback. The five programs ran in disjoint intervals.",
        api_tokens=0,
        api_cost_usd=0.0,
    )
    write(d / "summary14.json", result)
    print(result["wall_s"], result["fixed_clock"]["changed"], result["dexterous_motion"]["both"])


if __name__ == "__main__":
    main()
