"""Audit study and presentation parity. Run from a checkout without model access."""

from pathlib import Path
import csv, json, hashlib, statistics, sys, math, argparse

here = Path(__file__).resolve().parents[2]


def audit(root, write=False):
    d = root / "docs"
    t = root / "paper/tables"

    def load(p):
        return json.loads(p.read_text())

    def rows(path):
        return list(csv.DictReader((t / path).open()))

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def same(*paths):
        assert len(set(sha(x) for x in paths)) == 1, paths

    same(
        d / "Ego2Robot_Paper.pdf",
        root / "paper/Ego2Robot_Paper.pdf",
        root / "paper/source/Ego2Robot_Paper.pdf",
    )
    same(t / "usage.json", d / "usage.json")
    for p in ("photographic_area", "checks", "episodes", "screening"):
        same(t / "scale" / (p + ".csv"), d / (p + ".csv"))
    for p in ("signals.csv", "summary.json", "trials.csv", "forces_960hz.npz"):
        same(t / "hand" / p, d / "hand" / p)
    m = load(t / "scale/manifest.json")
    c = rows("scale/checks.csv")
    ids = {x["id"] for x in c}
    assert len(ids) == len(c) == m["trajectories"] == 64 and all(x["passed"] == "True" for x in c)
    assert sum(int(x["frames"]) for x in c) == m["frames"] == 23056
    assert sum(int(x["arm_samples"]) for x in c) == m["arm_samples"] == 37550
    assert len(rows("scale/screening.csv")) == m["input_clips"] == 140
    a = rows("scale/points.csv")
    v = [x for x in a if x["eligible"] == "True"]
    assert len(a) == 4058 and len(v) == 3005 and len(set(x["id"] for x in v)) == 39
    assert round(statistics.median(float(x["error_pct_diag"]) for x in v), 2) == 4.98
    assert round(statistics.median(float(x["frozen_pct_diag"]) for x in v), 2) == 11.11
    assert (
        round(statistics.mean(float(x["source_pct"]) for x in rows("scale/photographic_area.csv")), 2)
        == 64.77
    )
    tr = rows("transfer/transfer.csv")
    f = [x for x in tr if x["robot"] != "panda" and x["protocol"] == "fixed"]
    assert len(f) == 256 and sum(x["all_ik"] == "True" for x in f) == 159
    assert [
        sum(x["motion_pass"] == "True" for x in tr if x["robot"] != "panda" and x["protocol"] == k)
        for k in ("fixed", "replan")
    ] == [81, 83]
    hm = rows("transfer/hand_motion.csv")
    assert [
        sum(x["motion_pass"] == "True" for x in hm if x["method"] == k) for k in ("direct", "tripod")
    ] == [13, 45]
    trials = rows("hand/trials.csv")
    assert [
        sum(x["strict_pass"] == "True" for x in trials if x["policy"] == k)
        for k in ("no_preload", "fixed_span", "tripod")
    ] == [0, 7, 10]
    for x in load(t / "hand/media.json"):
        assert sha(d / "hand" / (x["robot"] + "_" + x["id"] + ".mp4")) == x["sha256"]
    assert len(rows("hand/signals.csv")) == 2552 and len(trials) == 30
    assert len(rows("control/grip_intervals.csv")) == 125
    inf = rows("inference/exp4.csv")
    rc = rows("inference/receipts.csv")
    assert len(inf) == 210 and sum(x["parsed"] == "True" for x in rc) == 105
    for item in rows("inference/policies.csv"):
        a1 = [x for x in inf if x["method"] == item["method"]]
        assert len(a1) == 35
        for key in ("routed", "label", "task", "strict", "tokens", "usd"):
            assert math.isclose(sum(float(x[key]) for x in a1), float(item[key]))
    st = rows("robust/exp5_stress_trials.csv")
    for mode, nt, task, strict in [("fixed", 870, 607, 415), ("shifted", 145, 143, 130)]:
        v1 = [x for x in st if x["mode"] == mode]
        assert (
            len(v1) == nt
            and sum(int(x["task"]) for x in v1) == task
            and sum(int(x["strict"]) for x in v1) == strict
        )
    coverage = []
    for item in rows("supplement/supplement.csv"):
        i = item["id"]

        def subset(r, key="id"):
            return [x for x in r if x[key] == i]

        assert i in ids
        z = dict(
            id=i,
            image_pairs=len(subset(a)),
            visible=len(subset(v)),
            substitutions=len(subset(f)),
            hand_trials=len(subset(trials)),
            grip_intervals=len(subset(rows("control/grip_intervals.csv"), "episode")),
            control_trials=len(subset(rows("control/single_trials.csv"))),
            model_programs=sum(x["parsed"] == "True" for x in subset(rc, "episode_id")),
            inference_rows=len(subset(inf)),
            fixed=sum(x["mode"] == "fixed" for x in subset(st)),
            recentered=sum(x["mode"] == "shifted" for x in subset(st)),
        )
        assert list(z.values())[3:] == [4, 6, 1, 10, 3, 6, 30, 5] and z["visible"] > 0
        coverage.append(z)
    u = load(t / "usage.json")
    batch = rows("scale/generation_receipts.csv") + rc
    metered = [x for x in batch if x["total_tokens"]]
    assert len(metered) == 172 and len(batch) == 248
    for key in [
        "total_tokens",
        "cached_input_tokens",
        "uncached_input_tokens",
        "output_tokens",
        "est_cost_usd",
    ]:
        assert math.isclose(sum(float(x[key]) for x in metered), u["combined"][key], abs_tol=1e-7)
    assert u["combined"]["total_tokens"] == 1141714 and round(u["combined"]["est_cost_usd"], 2) == 13.97
    film = load(d / "film_check.json")
    assert sha(d / "film.mp4") == film["sha256"] and film["decoded"] == 3420
    assert film["chapters"] == len(load(d / "film_chapters.json")) == 20
    assert film["duration_s"] * film["fps"] == film["decoded"]
    assert film["measurements"]["frames"] == sum(int(x["n"]) for x in rows("scale/episodes.csv"))
    assert film["measurements"]["trajectories"] == len(ids)
    assert film["measurements"]["tripod_trials"] == film["measurements"]["tripod_strict"] == 10
    assert film["measurements"]["comparisons"][0][1] == f"{load(t / 'scale/visual.json')['total']['visible']:,} visible pairs"
    cases = json.loads((d / "cases.js").read_text().split("=", 1)[1].strip().rstrip(";"))
    assert {x["id"] for x in cases} == ids
    for x in cases:
        assert (d / "data" / (x["id"] + ".npz")).is_file()
    if write:
        with (t / "coverage.csv").open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(coverage[0]))
            w.writeheader()
            w.writerows(coverage)
    assert rows("coverage.csv") == [{k: str(v) for k, v in r.items()} for r in coverage]
    print(
        "Verified 64 episodes, five studies, 10 synchronized hand replays, film, paper copies and receipts."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=here)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    audit(args.root, args.write)
