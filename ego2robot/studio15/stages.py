"""Audit the 56 accepted conversion timers from released files (Python 3.9+).

Run with --root PATH_TO_RELEASE. The default checks both published stage
tables. Use --write to regenerate only paper/tables/timing/stages.{csv,json}.
"""

import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


# A separate camera pass followed the accepted pass for this one bottle.
SECOND_PASS = "hoyer_reorient-04140"
COUNTS = {"Bottle": 16, "Two objects": 18, "Loaded tray": 14, "Whisking": 3, "Additional Ego": 5}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def index(items):
    by_id = {}
    for row in items:
        k = row["id"]
        check(k and k not in by_id, f"Invalid or repeated trajectory ID {k!r}")
        by_id[k] = row
    return by_id


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return index(csv.DictReader(f))


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-8)


def stages(k, category, archive, worker):
    def read(name):
        return json.loads(archive.read(f"{k}/{name}.json"))

    gate = read("gate")
    check(gate["passed"], f"{k}: conversion checks failed")
    readback = later = plan = physics = inner_solve = inner_render = None
    if worker:
        solve, render = worker["simulation_s"], worker["render_s"]
        total = solve + render
        method = "worker"
        # Ego5.zip measures inside the simulation call and render subprocess.
        # The released batch table retains both surrounding worker intervals.
        inner_solve = gate["elapsed_s"]
        inner_render = read("render")["elapsed_s"]
        check(0 < inner_solve <= solve and 0 < inner_render <= render, f"{k}: nested timers")
    else:
        total = read("summary")["elapsed_s"]
        if category == "Bottle":
            solve = read("waypoints")["elapsed_s"]
        elif category == "Two objects":
            solve = gate["elapsed_s"]
        elif category == "Loaded tray":
            solve = read("plan")["solve_s"]
            readback = gate["readback_seconds"]
            check(0 < readback < total, f"{k}: encoded readback")
        elif category == "Whisking":
            times = gate["timing"]
            check(set(times) == {"plan_and_ik_s", "physics_and_measurements_s"}, f"{k}: solve fields")
            plan, physics = times["plan_and_ik_s"], times["physics_and_measurements_s"]
            check(min(plan, physics) > 0, f"{k}: solve timer")
            solve = plan + physics
        else:
            raise ValueError(f"{k}: unknown task {category}")

        view = read("view_fit")
        if category == "Whisking":
            check("render_seconds" not in view, f"{k}: unexpected render clock")
            render, method = total - solve, "whisk_difference"
        elif k == SECOND_PASS:
            later = view["render_seconds"]
            render, method = total - solve, "first_pass_difference"
            check(later > 0 and not close(later, render), f"{k}: check second pass")
        else:
            render, method = view["render_seconds"], "view_fit"

    check(0 < solve < total and 0 < render < total, f"{k}: solve or render")
    check(close(solve + render + (readback or 0), total), f"{k}: stage sum differs from total")
    return dict(
        solve_s=solve,
        render_s=render,
        readback_s=readback,
        total_s=total,
        render_percent=100 * render / total,
        render_method=method,
        later_render_s=later,
        whisk_plan_ik_s=plan,
        whisk_physics_measurements_s=physics,
        ego5_inner_solve_s=inner_solve,
        ego5_inner_render_s=inner_render,
    )


def audit(root):
    tab = root / "paper/tables"
    episodes = read_csv(tab / "scale/episodes.csv")
    processing = read_csv(tab / "scale/processing.csv")
    clocks = read_csv(tab / "timing/conversion_time.csv")
    workers = index(json.loads((tab / "supplement/timing.json").read_text())["by_episode"])
    check(episodes.keys() == processing.keys() == clocks.keys() and len(clocks) == 64, "Episode index")
    records = []
    with ZipFile(root / "docs/Motion.zip") as motion, ZipFile(root / "docs/Ego5.zip") as ego:
        old = index(csv.DictReader(io.StringIO(motion.read("audit/processing.csv").decode("utf-8"))))
        new = {k for k, row in episodes.items() if row["mode"] == "New"}
        check(set(old) == set(clocks) - set(workers), "Initial inventory")
        check(new - set(old) == set(workers) and len(workers) == 5, "Ego5 inventory")
        for archive, filename, keys in [
            (motion, "summary.json", new & set(old)),
            (ego, "render.json", set(workers)),
        ]:
            found = [f.split("/")[0] for f in archive.namelist() if f.endswith("/" + filename)]
            check(set(found) == keys and len(found) == len(keys), f"{filename} inventory")

        for k, clock in clocks.items():
            ep, proc = episodes[k], processing[k]
            check(ep["mode"] == proc["mode"] == clock["mode"], f"{k}: mode")
            if k not in new:
                check(clock["solve_render_s"] == "", f"{k}: replay marked as fresh")
                continue
            cat = ep["category"]
            batch = "Ego5" if k in workers else "initial"
            check(cat == clock["category"] and batch == clock["batch"], f"{k}: group")
            check((cat == "Additional Ego") == (k in workers), f"{k}: inventory")
            check(proc["scope"] == clock["scope"] == "accepted solve and render", f"{k}: scope")
            duration = int(ep["n"]) / float(ep["hz"])
            check(round(duration, 6) == float(clock["output_s"]), f"{k}: output duration")
            data = stages(k, cat, ego if k in workers else motion, workers.get(k))
            total = data["total_s"]
            check(close(total, float(proc["accepted_processing_s"])), f"{k}: processing time")
            check(round(total, 6) == float(clock["solve_render_s"]), f"{k}: conversion time")
            if k in old:
                check(close(total, float(old[k]["accepted_processing_s"])), f"{k}: archived total")
            else:
                for key, name in [("simulation_s", "solve_s"), ("render_s", "render_s")]:
                    check(close(data[name], float(clock[key])), f"{k}: worker {key}")
            records.append(dict(id=k, batch=batch, category=cat, output_s=round(duration, 6), **data))
    check(Counter(r["category"] for r in records) == COUNTS, "Unexpected task distribution")
    return records


def distribution(values):
    a = sorted(values)
    if not a:
        return None

    def q(p):
        x = p * (len(a) - 1)
        i = int(x)
        return round(a[i] + (x - i) * (a[math.ceil(x)] - a[i]), 4)

    return dict(n=len(a), median=q(0.5), iqr=[q(0.25), q(0.75)], p90=q(0.9))


def stats(rows):
    fields = ["solve_s", "render_s", "readback_s", "total_s"]
    result = {key: distribution(r[key] for r in rows if r[key] is not None)
              for key in fields + ["render_percent"]}
    sums = {key: math.fsum(r[key] or 0 for r in rows) for key in fields}
    result["summed_worker_seconds"] = {key: round(x, 4) for key, x in sums.items() if x}
    result["render_percent_of_summed_worker_seconds"] = round(100 * sums["render_s"] / sums["total_s"], 4)
    return result


def summary(records):
    item = next(r for r in records if r["id"] == SECOND_PASS)
    later = item["later_render_s"]
    new_total = item["solve_s"] + later
    replacement = dict(item, render_s=later, total_s=new_total, render_percent=100 * later / new_total)
    sensitivity = [replacement if r is item else r for r in records]
    return dict(
        scope="Accepted local trajectory generation and image production for 56 of 64 trajectories. "
              "The four reference and four archive replays have different timing boundaries.",
        overall=stats(records),
        categories={k: stats([r for r in records if r["category"] == k]) for k in sorted(COUNTS)},
        render_method_counts=dict(Counter(r["render_method"] for r in records)),
        sources={
            "inventory": "paper/tables/scale/episodes.csv and processing.csv, checked against "
                         "paper/tables/timing/conversion_time.csv and docs/Motion.zip audit/processing.csv.",
            "initial": "In docs/Motion.zip each path starts with the trajectory ID. "
                       "summary.json elapsed_s supplies the accepted total for 51 trajectories.",
            "Bottle": "Solve from waypoints.json elapsed_s.",
            "Two objects": "Solve from gate.json elapsed_s.",
            "Loaded tray": "Solve from plan.json solve_s. Encoded video readback and contact checks "
                           "from gate.json readback_seconds are a third separate interval.",
            "Whisking": "Solve is the sum of gate.json timing.plan_and_ik_s and "
                        "timing.physics_and_measurements_s. Both appear as whisk_* columns.",
            "Additional Ego": "The outer simulation_s and render_s intervals from "
                              "paper/tables/supplement/timing.json by_episode sum to the total. "
                              "The ego5_inner_* columns are nested gate.json and render.json elapsed_s "
                              "from docs/Ego5.zip and serve as lower bounds. The worker also loads and "
                              "checks states and starts and waits for the rendering process.",
        },
        render_methods={
            "view_fit": "Direct view_fit.json render_seconds. The stage sum matches the archived total.",
            "worker": "Direct Ego5 worker interval including process overhead.",
            "whisk_difference": "The rendering program added its elapsed time to the two solve timers. "
                                "Recover the image interval as total_s minus solve_s, including source remapping.",
            "first_pass_difference": "Recover the first accepted image interval as total_s minus "
                                     "solve_s. The archived view_fit.json measures a later rendering pass.",
        },
        sensitivity={
            "id": SECOND_PASS,
            "comparison": "Replace only this trajectory's first image interval by later_render_s from "
                          "view_fit.json. The main table keeps the original accepted total in summary.json.",
            "first_render_s": item["render_s"],
            "first_total_s": item["total_s"],
            "later_render_s": later,
            "later_total_s": new_total,
            "overall_with_replacement": stats(sensitivity),
        },
        interpretation=[
            "All times are elapsed seconds. Each total is solve + render + separately timed readback "
            "where available. A blank cell denotes an interval outside the breakdown or without a "
            "separate timer. Nested and alternate intervals are never added to the total.",
            "Solve includes task-specific planning, inverse kinematics, dynamics and checks. Image "
            "production includes composition, the aligned source stream and encoding. The initial "
            "batch renders one robot view and Ego5 renders two. The timers cover different workloads.",
            "These intervals exclude API requests, candidate search, retries and subsequent experiments, "
            "camera exports and film production. Concurrent workers overlap. Summed worker seconds "
            "measure aggregate elapsed work across accepted episodes and cannot give batch wall time.",
            "Per-trajectory render_percent equals 100 times render_s divided by total_s. The pooled "
            "fraction weights episodes by their total duration. Each reported quantile uses linear "
            "interpolation across unrounded trajectory values. Component medians need not add to the "
            "median total. Readback quantiles use the 14 loaded trays only.",
            "The four difference estimates lack independent render timers for the accepted pass. "
            "The other 52 render intervals are directly recorded. The released archives and tables "
            "supply all inputs to this calculation.",
        ],
    )


def run(root, write):
    out = root / "paper/tables/timing"
    records = audit(root)
    report = summary(records)
    reference = json.loads((out / "summary.json").read_text())
    for key, stats0 in [("per_episode", report["overall"]), *report["categories"].items()]:
        source = reference[key] if key == "per_episode" else reference["groups"][key]
        for stat in ("median", "iqr", "p90"):
            check(stats0["total_s"][stat] == source[stat + "_s"], f"{key}: {stat} total")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    for name, text in [("stages.csv", buf.getvalue()), ("stages.json", json.dumps(report, indent=2) + "\n")]:
        path = out / name
        if write:
            path.write_bytes(text.encode("utf-8"))
        else:
            check(path.read_text(encoding="utf-8") == text, f"{name} differs from released inputs")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--write", action="store_true", help="Replace only the two stages tables.")
    args = parser.parse_args()
    run(args.root, args.write)
