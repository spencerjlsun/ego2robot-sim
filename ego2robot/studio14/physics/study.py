"""Reconstruct the disturbance panel, with deterministic paired clip bootstrap."""

import argparse
import csv
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from studio14.physics.run import IDS, ROOT, evaluate, load, mj, np, stress, score

draws, now, table, write, read = stress.draws, stress.now, stress.table, stress.write, stress.read


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--baseline",
        type=Path,
        default=ROOT.parent / "paper/tables",
        help="Published tables, original or merged",
    )
    p.add_argument("--dest", type=Path, default=ROOT / "results/study14/tables")
    p.add_argument("--raw", type=Path, default=ROOT / "results/study14/physics")
    return p


def replay(id, raw):
    s, align = load(id)
    seed = 5024 + IDS.index(id)
    p = raw / id
    p.mkdir(parents=True, exist_ok=True)
    x = s.roll([[0.0, 0.0]], 1.0, 1.0)
    check = evaluate(s, x)
    changes = dict(
        id=id,
        sha256=s.digest,
        qpos_max_delta=abs(x["q"] - s.z["qpos"]).max(),
        qvel_max_delta=abs(x["v"] - s.z["qvel"]).max(),
        peak_overlap_mm=check["peak_overlap_mm"],
        steps=s.steps,
        n=s.n,
        nominal_pass=check["task"],
        nominal_strict=check["strict"],
    )
    assert changes["qpos_max_delta"] < 1e-5 and changes["nominal_strict"] == 1
    np.savez(p / "nominal.npz", **x)
    rows = []
    for mode in ("fixed", "shifted"):
        for i, (delta, m, f) in enumerate(draws(s, seed)):
            if mode == "shifted" and i >= 5:
                break
            cmd, extra = (s.cmd, {}) if mode == "fixed" else align.adjust(delta)
            t = time.perf_counter()
            item = s.roll(delta, m, f, cmd)
            elapsed = time.perf_counter() - t
            result = evaluate(s, {**item, **extra})
            np.savez(p / f"{mode}{i:02}.npz", dx=delta, mass=m, friction=f, **item, **extra)
            rows.append(
                dict(
                    id=id,
                    family=s.family,
                    mode=mode,
                    seed=seed,
                    draw=i,
                    dx_mm=1000 * delta[0, 0],
                    dy_mm=1000 * delta[0, 1],
                    second_dx_mm=None,
                    second_dy_mm=None,
                    mass_scale=m,
                    friction_scale=f,
                    **result,
                    rollout_s=elapsed,
                    max_fk_error_mm=extra.get("max_fk_error_mm", 0.0),
                    max_fk_error_rad=extra.get("max_fk_error_rad", 0.0),
                    max_joint_rad_s=abs(cmd[1][:, :7]).max(),
                )
            )
    print(id, changes["qpos_max_delta"], score.summarize(rows), flush=True)
    return rows, changes


def restored_rows(file):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["id"] in IDS:
            continue
        for k, v in row.items():
            if k in ("id", "family", "mode", "failure"):
                continue
            if k in ("draw", "seed", "task", "strict", "continuous", "unexpected_robot_contacts"):
                row[k] = int(v)
            else:
                row[k] = float(v) if v else None
        yield row


def combine(baseline, dest, data):
    dest.mkdir(parents=True, exist_ok=True)
    score.FAMILIES = ["pick", "reorient", "tray", "single"]
    previous = read(baseline / "stress_summary.json")
    trial = "exp5_stress_trials.csv"
    prior = list(restored_rows(baseline / trial))
    assert len(prior) == 840
    fresh = [r for rows, _ in data for r in rows]
    rows = prior + fresh
    table(dest / trial, rows)
    with (dest / trial).open() as f:
        stored = list(csv.DictReader(f))
    with (baseline / trial).open() as f:
        original = [r for r in csv.DictReader(f) if r["id"] not in IDS]
    assert stored[: len(original)] == original
    parity = [x for x in previous["parity"] if x["id"] not in IDS] + [x for _, x in data]
    shifted_parity = [x for x in previous["shifted_parity"] if x["id"] not in IDS] + [x for _, x in data]
    summary = dict(
        parity=parity,
        comparison=score.paired(rows),
        shifted_parity=shifted_parity,
        groups=score.summarize(rows),
    )
    table(dest / "exp5_robustness.csv", summary["groups"])
    table(dest / "stress_paired.csv", summary["comparison"])
    write(dest / "stress_summary.json", summary)
    assert len(rows) == 1015 and len(parity) == len(shifted_parity) == 29
    assert len({(r["id"], r["mode"], r["draw"]) for r in rows}) == len(rows)
    assert all(r["strict"] == int(not r["failure"]) for r in rows)
    grouped = []
    for h in parity:
        k = h["id"]
        for mode, n in (("fixed", 30), ("fixed_paired", 5), ("shifted", 5)):
            tests = [
                r
                for r in rows
                if r["id"] == k and r["mode"] == mode.removesuffix("_paired") and r["draw"] < n
            ]
            assert len(tests) == n and [r["draw"] for r in tests] == list(range(n))
            fields = ("seed", "draw", "dx_mm", "dy_mm", "mass_scale", "friction_scale")
            if mode == "fixed_paired":
                matched = [tuple(r[key] for key in fields) for r in tests]
            elif mode == "shifted":
                assert matched == [tuple(r[key] for key in fields) for r in tests]
            grouped.append(
                dict(
                    id=k,
                    mode=mode,
                    n=n,
                    **{key: sum(r[key] for r in tests) for key in ("task", "strict", "continuous")},
                    physics_steps=h["steps"] * n,
                    mean_contact_fraction=np.mean([r["loaded_contact_fraction"] for r in tests]),
                )
            )
    table(dest / "stress_by_clip.csv", grouped)
    verification = read(baseline / "verification.json")
    fixed = [r for r in rows if r["mode"] == "fixed"]
    shifted = [r for r in rows if r["mode"] == "shifted"]
    verification.update(
        nominal_pass=sum(p["nominal_strict"] for p in parity),
        max_qpos_difference=max(p["qpos_max_delta"] for p in parity),
        fixed_trials=len(fixed),
        fixed_steps=sum(p["steps"] * 30 for p in parity),
        shifted_trials=len(shifted),
        shifted_steps=sum(p["steps"] * 5 for p in parity),
        max_shifted_ik_position_residual_mm=max(v["max_fk_error_mm"] for v in shifted),
        max_shifted_ik_angle_residual_rad=max(v["max_fk_error_rad"] for v in shifted),
    )
    write(dest / "verification.json", verification)
    return dict(
        additions=score.summarize(fresh),
        paired_additions=score.paired(fresh),
        combined=summary["groups"],
        paired_combined=summary["comparison"],
        verification=verification,
        disturbance_failures={
            mode: dict(
                Counter(
                    label
                    for r in fresh
                    if r["mode"] == mode
                    for label in r["failure"].split("|")
                    if label
                )
            )
            for mode in ("fixed", "shifted")
        },
    )


if __name__ == "__main__":
    args = parser().parse_args()
    base = args.baseline / "robust"
    dest = args.dest / "robust"
    start = now()
    data = [replay(k, args.raw / "disturbance") for k in IDS]
    summary = combine(base, dest, data)
    end = now()
    timing = dict(
        start_utc=start,
        end_utc=end,
        wall_s=(datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(),
    )
    summary.update(
        timing=timing,
        mujoco=mj.__version__,
        numpy=np.__version__,
        panel="Single free payload with a 9 mm goal radius. Requires lift above 50 mm, tilt under 5 degrees, drift under 0.6 mm over the last 12 samples, final support and release.",
        protocol="Each new scene has 30 disturbance draws at 960 Hz. The first five replay with the true initial translation supplied to the grasp planner. Mass and friction remain unknown.",
        strict="Task, uninterrupted opposed pad force above 0.01 N during transfer, no unexpected robot contacts, overlap at most 3 mm and valid kinematics.",
    )
    write(dest / "summary14.json", summary)
    print(read(dest / "summary14.json"))
