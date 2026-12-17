"""Reconcile the physical, photographic, inference and transfer tables across archives."""

import csv, json, os, hashlib, shutil, time
from pathlib import Path
import numpy as np, cv2 as cv

R = Path(__file__).resolve().parents[1]
L = R / "lab14"
O = Path(os.getenv("E2R_BUILD", R.parents[1] / "outputs/Ego2Robot_Study14"))
OLD = Path(os.getenv("E2R_OLD", R.parents[1] / "outputs/Ego2Robot_Study13/paper/tables"))
E = Path(os.getenv("E2R_EGO5", R / "lab13/Ego5"))
I = Path(os.getenv("E2R_INPUT", R / "lab13/videos"))
D = O / "docs"
T = O / "paper/tables"
S = T / "scale"


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")


def rows(p):
    return list(csv.DictReader(p.open()))


def table(p, a):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(a[0]))
        w.writeheader()
        w.writerows(a)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def catalog():
    baseline = OLD / "scale"
    m = read(baseline / "manifest.json")
    survey = read(baseline / "survey.json")
    eps = rows(D / "episodes.csv")
    checks = rows(D / "checks.csv")
    tasks = {x["id"]: x for x in eps}
    trial = {x["id"]: x for x in rows(D / "supplement.csv")}
    screen = rows(baseline / "screening.csv")
    photo = rows(baseline / "photographic_area.csv")
    work = rows(baseline / "processing.csv")
    ref = read(baseline / "verification.json")
    tm = read(T / "supplement/timing.json")
    for src, times in zip(read(D / "source_manifest.json"), tm["by_episode"]):
        k = src["id"]
        ep = tasks[k]
        v = trial[k]
        n = src["frames"]
        p = E / k
        trace = rows(p / "eef_trajectory.csv")
        assert times["id"] == k and sha(I / (k + ".mp4")) == src["sha256"]
        c = cv.VideoCapture(str(I / (k + ".mp4")))
        f = []
        last = None
        while True:
            ok, im = c.read()
            if not ok:
                break
            small = cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (160, 90), interpolation=cv.INTER_AREA)
            if last is not None:
                f.append([len(f) + 1, float(cv.absdiff(small, last).mean())])
            last = small
        c.release()
        assert len(f) + 1 == n
        survey.append(
            dict(
                id=k,
                frames=n,
                hash_ok=True,
                top_changes=sorted(f, key=lambda x: -x[1])[:6],
                median_change=np.median([x[1] for x in f]),
                fps=src["fps"],
                metric="mean absolute grayscale difference at 160x90",
            )
        )
        screen.append(
            dict(
                id=k,
                group="Public Ego",
                status="New",
                outputs=k,
                selected_local_frames="0-" + str(n - 1),
                reason_code="continuous_window",
                reason=ep["scope"],
                task=ep["goal"],
                decoded_frames=n,
                source_fps=src["fps"],
                sha256=src["sha256"],
                hash_ok=True,
                program_generated=True,
                source=src["dataset"],
                archive_start=0,
                archive_end=n - 1,
                license=src["license"],
                url=src["url"],
            )
        )
        ep["mode"] = "New"
        hz = 30
        marks = [
            i
            for i, a in enumerate(trace)
            if a["contact_flag"] == "True" and (i == 0 or trace[i - 1]["contact_flag"] == "False")
        ]
        m["tasks"].append(
            dict(
                id=k,
                family=ep["category"],
                mode="New",
                sources=[k],
                first=0,
                last=n - 1,
                frames=len(trace),
                hz=hz,
                poster=read(p / "render.json")["poster"],
                arms=["arm"],
                objects=["obj_load"],
                title=v["title"],
                goal=ep["goal"],
                notes=ep["scope"],
                contact_frames=sum(a["contact_flag"] == "True" for a in trace),
                correction=trace[0]["correction_tag"],
                segment_fields=list(read(p / "task_analysis.json")["segments"][0]),
                max_overlap_mm=float(v["overlap_mm"]),
                speed=float(v["peak_tcp_m_s"]),
                time_s=len(trace) / hz,
                contact_marks=marks,
            )
        )
        row = next(a for a in checks if a["id"] == k)
        ref.append(
            {
                b: (
                    val
                    if b in ("id", "joint_hash")
                    else (val == "True")
                    if b == "passed"
                    else int(val)
                    if b in ("frames", "hz", "arms", "arm_samples")
                    else float(val)
                    if val
                    else None
                )
                for b, val in row.items()
            }
        )
        photo.append(
            dict(
                id=k,
                family="Ego5",
                frames=len(trace),
                source_pct=v["unmasked_source_pct"],
                view_fit_sha256=sha(p / "fit.json"),
            )
        )
        work.append(
            dict(
                id=k,
                mode="New",
                video_s=len(trace) / hz,
                accepted_processing_s=times["simulation_s"] + times["render_s"],
                scope="accepted solve and render",
                program_keys=k,
                shared_source=False,
            )
        )
    m.update(
        input_clips=len(screen),
        input_frames=sum(int(x["decoded_frames"]) for x in screen),
        trajectories=len(eps),
        frames=sum(int(x["n"]) for x in eps),
        arm_samples=sum(int(x["arm_samples"]) for x in checks),
        seconds=round(sum(int(x["n"]) / float(x["hz"]) for x in eps), 4),
        solver_steps=m["solver_steps"] + sum(int(a["substeps"]) for a in trial.values()),
    )
    m["by_category"]["Additional Ego"] = 5
    m["production"]["New"] += 5
    m["accepted_by_collection"]["Public Ego"] += 5
    m["accepted_source_clips"] += 5
    for a, fn in [("peak", max), ("minimum", min)]:
        for k in m[a]:
            m[a][k] = fn(x[k] for x in ref if x[k] is not None)
    assert all(x["passed"] for x in ref) and m["frames"] == 23056 and m["arm_samples"] == 37550
    save(S / "manifest.json", m)
    save(S / "survey.json", survey)
    save(S / "verification.json", ref)
    table(S / "processing.csv", work)
    for name, data in zip(
        ("photographic_area", "screening", "episodes", "checks"), (photo, screen, eps, checks)
    ):
        for path in [S, D]:
            table(path / (name + ".csv"), data)

    def stat(a):
        n = [int(r["frames"]) for r in a]
        v = [float(r["source_pct"]) for r in a]
        return dict(
            trajectories=len(a),
            frames=sum(n),
            mean_pct=np.mean(v),
            frame_weighted_pct=np.average(v, weights=n),
            min_pct=min(v),
            median_pct=np.median(v),
            max_pct=max(v),
        )

    z = read(baseline / "photographic_area.json")
    z.update(
        scope="53 registered views with foreground, shadow and repair masks. Eight archived and three cooking views lack comparable masks.",
        all=stat(photo),
        groups={
            g: stat([a for a in photo if a["family"] == g]) for g in dict.fromkeys(a["family"] for a in photo)
        },
    )
    save(S / "photographic_area.json", z)
    print(
        "coverage",
        m["input_clips"],
        m["input_frames"],
        m["solver_steps"],
        m["seconds"],
        z["all"],
        z["groups"]["Ego5"],
    )


def accounting():
    u = read(OLD / "usage.json")
    p = T / "inference"
    a = rows(OLD / "scale/generation_receipts.csv")
    b = rows(T / "supplement/receipts.csv")
    c = rows(p / "receipts.csv")
    new = rows(p / "receipts14.csv")

    def stats(rows):
        met = [r for r in rows if r["total_tokens"]]
        v = {
            k: sum(int(x[k]) for x in met)
            for k in ["uncached_input_tokens", "cached_input_tokens", "output_tokens", "total_tokens"]
        }
        assert v["total_tokens"] == sum(list(v.values())[:3])
        cost = sum(m * n for m, n in zip(v.values(), [8, 0.4, 40])) / 1e6
        assert abs(cost - sum(float(x["est_cost_usd"]) for x in met)) < 1e-6
        return dict(**v, est_cost_usd=cost, metered=len(met), attempts=len(rows))

    initial = u["conversion"]
    add = u["supplement"]
    u.pop("initial_combined", None)
    u.update(
        initial_conversion=stats(a),
        conversion=stats(a + b),
        matched=stats(c),
        combined=stats(a + b + c),
        added_matched=stats(new),
    )
    u["conversion"]["production_wall_s"] = u["production_wall_s"] + add["production_wall_s"]
    u["initial_production_wall_s"] = u.pop("production_wall_s")
    u["production_wall_s"] = u["conversion"]["production_wall_s"]
    for k in ["study_wall_s", "study_start_utc", "last_simulation_utc"]:
        u["initial_" + k] = u.pop(k)
    u["added_matched"]["inference_wall_s"] = sum(
        read(f)["seconds"] for f in (L / "inference").glob("elapsed_*.json")
    )
    u["added_matched"]["simulation_s"] = (
        read(p / "summary.json")["simulation_seconds"]
        - read(OLD / "inference/summary.json")["simulation_seconds"]
    )
    u["experiment_clock"] = read(L / "timing.json")
    u["study_wall_s"] = round(u["initial_study_wall_s"] + u["experiment_clock"]["wall_s"], 3)
    u["scope"] = (
        "Combined = conversion + matched. Conversion counts the initial and five additional programs once, including metered screened proposals. Matched includes the additional 15 visual programs. Routers and local fitting reuse calls. Unmetered attempts have no usage receipt. Wall times for conversion sum two disjoint production batches. Parallel experiment timers overlap."
    )
    save(T / "usage.json", u)
    save(D / "usage.json", u)
    old = read(OLD / "scale/generation.json")
    old["initial_cohort"] = dict(old)
    old.update(
        u["conversion"],
        programs=old["programs"] + 5,
        covered_proposals=old["covered_proposals"] + 5,
        scope="Two conversion batches. Costs include metered screened proposals. The initial subset retains its original clock.",
        elapsed_s=round(sum(float(x["elapsed_s"]) for x in a + b if x["total_tokens"]), 3),
    )
    for k in ["start", "last_render_or_source_remap"]:
        old.pop(k)
    save(S / "generation.json", old)
    table(S / "generation_receipts.csv", a + [{key: x[key] for key in a[0]} for x in b])
    print("usage", u["conversion"], u["added_matched"], u["combined"])


if __name__ == "__main__":
    shutil.copytree(L / "tables", T, dirs_exist_ok=True)
    catalog()
    accounting()
