"""Reproduce the paired dexterous transfer and ablations without network calls."""

import argparse
import csv
import functools
import json
import operator
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dynamics import run
from experiment import D, keys
from settings import settings


def paired(arg):
    i, robot, save = arg
    return [
        run(i, policy=policy, save=save / robot if save else None, **settings(i, robot))
        for policy in ("no_preload", "fixed_span", "tripod")
    ]


def aggregate(sub):
    return {
        "trials": len(sub),
        "frames": sum(v["frames"] for v in sub),
        "substeps": sum(v["substeps"] for v in sub),
        "lifted": sum(v["peak_height_mm"] > 50 for v in sub),
        "tripod_loaded": sum(v["weak_substeps"] == 0 for v in sub),
        "task_pass": sum(v["task_pass"] for v in sub),
        "strict_pass": sum(v["strict_pass"] for v in sub),
        "peak_drift_mm": max(v["drift_mm"] for v in sub),
        "peak_offset_mm": max(v["offset_mm"] for v in sub),
        "peak_overlap_mm": max(v["peak_overlap_mm"] for v in sub),
        "max_torque_Nm": max(v["peak_torque_Nm"] for v in sub),
        "weakest_finger_N": min(v["min_tripod_N"] for v in sub),
        "carry_substeps": sum(v["carry_substeps"] for v in sub),
        "weak_substeps": sum(v["weak_substeps"] for v in sub),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=D.parents[1] / "results/study14/hand")
    parser.add_argument("--save", type=Path, help="Optional destination for all joint and force records.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    t = time.time()
    arms = ["panda", "iiwa"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trials = functools.reduce(
            operator.iadd,
            pool.map(paired, [(i, robot, args.save) for i in range(len(keys)) for robot in arms]),
            [],
        )
    clock = time.time()
    with (args.out / "trials.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(trials[0]))
        w.writeheader()
        w.writerows(trials)
    summary = {
        "start_epoch": t,
        "end_epoch": clock,
        "wall_s": clock - t,
        "workers": args.workers,
        "all_trials": aggregate(trials),
    }
    for policy in ["no_preload", "fixed_span", "tripod"]:
        rows = [r for r in trials if r["policy"] == policy]
        summary[policy] = dict(
            aggregate(rows),
            by_arm={arm: aggregate([r for r in rows if r["robot"] == arm]) for arm in arms},
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
