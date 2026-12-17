"""Extend the 30 matched episodes with five object-specific programs."""

from matched14 import *
import os, math

sys.path[:0] = [str(R), str(R / "studio14/scale")]
from agree import candidates, table, OLD as scale
from studio14.physics.run import simulate, DATA
from scipy.stats import binomtest

old = scale.parent / "inference"
out = R / "lab14/tables/inference"


def rows(p):
    return list(csv.DictReader(p.open()))


def receipts():
    base = R / "lab14/inference/ledger/raw_calls"
    if not base.exists():
        return rows(out / "receipts14.csv")
    fields = list(rows(old / "receipts.csv")[0])
    calls = sorted([read(p) for p in base.glob("*.json")], key=lambda x: x["start"])
    table(out / "receipts14.csv", [{a: r.get(a) for a in fields} for r in calls])
    return rows(out / "receipts14.csv")


def score(k, i, met):
    obj = query["schema"]["primitive"][i]
    gt = (
        obj,
        ["right", "right", "left", "right", "horizontal"][i],
        ["inside_container", "on_plate", "inside_container", "inside_container", "on_table"][i],
    )
    target = np.array([(720, 360), (611, 376), (555, 461), (639, 366), (502, 195)][i])
    fit = read(DATA / k / "fit.json")
    K, A, t = [np.array(fit[key]) for key in ("K", "R", "t")]
    org = -A.T @ t
    z = [0.0135, 0.0235, 0.021, 0.0295, 0.0305][i]

    def xy(u):
        ray = A.T @ np.linalg.solve(K, [*u, 1])
        return (org + ray * (z - org[2]) / ray[2])[:2]

    def route(p):
        return p["confidence"] < 0.9 or (p["primitive"] == "stand_bottle") != (
            p["initial_attribute"] in ("horizontal", "upright")
        )

    program = {e: read(out / "programs14" / f"{k}_{e}.json") for e in ["medium", "high", "max"]}
    assert all(v["image_sha256"] == program["max"]["image_sha256"] for v in program.values())
    programs = {e: v["program"] for e, v in program.items()}
    # Local refinement uses the predicted class, never the reference center or the annotated image guides.
    ref = R / "lab14/inference" / (k + "_reference.jpg")
    if not ref.exists():
        img = get_frames(Path(os.getenv("E2R_INPUT", R / "lab13/videos")), k)[0][0]
        ref.parent.mkdir(exist_ok=True, parents=True)
        cv.imwrite(str(ref), img, [1, 94])
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == program["max"]["image_sha256"][0]
    cls = query["schema"]["primitive"].index(programs["max"]["primitive"])
    cand = [x for a, x, _ in candidates(cv.imread(str(ref)), cls) if 800 <= a <= 18000] if cls != 4 else []
    cache = {}
    trials = []
    for mode in ["medium", "high", "max", "medium_router", "high_router", "local"]:
        calls = ["max" if mode == "local" else mode.split("_")[0]]
        if "router" in mode and route(programs[calls[0]]):
            calls.append("max")
        p = programs[calls[-1]]
        pt = np.array(p["anchor_xy_px"], float)
        if mode == "local" and cand:
            near = min(cand, key=lambda q: np.linalg.norm(q - pt))
            if np.linalg.norm(near - pt) <= 72:
                pt = near
        label = int(tuple(p[k] for k in ["primitive", "initial_attribute", "goal"]) == gt)
        error = np.linalg.norm(pt - target)
        delta = tuple(xy(pt) - xy(target))
        if delta not in cache:
            cache[delta] = simulate(k, *delta)
        r = cache[delta].copy()
        if not label:
            r["reason"] = "semantic_mismatch"
        a = [x for x in met if x["episode_id"] == k and x["requested_effort"] in calls]
        assert sum(x["parsed"] == "True" for x in a) == len(calls)
        trials.append(
            dict(
                id=k,
                method=mode,
                requested="+".join(calls),
                routed=len(calls) - 1,
                anchor_u=pt[0],
                anchor_v=pt[1],
                error_px=error,
                dx=delta[0],
                dy=delta[1],
                label=label,
                within24=int(label and error <= 24),
                **r,
                task=label * r["physical_task"],
                strict=label * r["physical_strict"],
                tokens=sum(int(x["total_tokens"]) for x in a),
                usd=sum(float(x["est_cost_usd"]) for x in a),
            )
        )
    return trials, dict(id=k, semantic=gt, xy=target, height=z, local_candidates=cand), len(cache)


def main():
    start = time.time()
    out.mkdir(exist_ok=True, parents=True)
    new = receipts()
    rc = rows(old / "receipts.csv") + new
    table(out / "receipts.csv", rc)
    met = [v for v in rc if v["total_tokens"]]
    orig = read(old / "summary.json")
    data = rows(old / "exp4.csv")
    refs = read(old / "references.json")
    extra = 0
    for i, k in enumerate(keys):
        v, refs[k], n = score(k, i, met)
        data.extend(v)
        extra += n
        print(k, [(x["method"], x["task"], x["strict"], x["reason"]) for x in v])
    save(out / "references.json", refs)
    table(out / "exp4.csv", data)
    design = read(old / "design.json")
    d14 = read(out / "design14.json")
    design["extension"] = d14
    design["selection"].extend(d14["selection"])
    save(out / "design.json", design)
    totals = []
    for method in dict.fromkeys(r["method"] for r in data):
        a = [r for r in data if r["method"] == method]
        totals.append(
            dict(
                method=method,
                n=len(a),
                **{
                    k: sum(int(x[k]) for x in a)
                    for k in ("routed", "label", "within24", "task", "strict", "tokens")
                },
                usd=sum(float(x["usd"]) for x in a),
                median_px=np.median([float(x["error_px"]) for x in a]),
                usd_each=sum(float(x["usd"]) for x in a) / len(a),
            )
        )
    table(out / "policies.csv", totals)
    pairs = []
    groups = {r["id"]: r["family"] for r in design["selection"]}
    for a, b in itertools.combinations([r["method"] for r in totals], 2):
        for metric in ("task", "strict"):
            for fam in list(dict.fromkeys(groups.values())) + ["all"]:
                ids = [k for k in groups if fam == "all" or groups[k] == fam]
                rec = {k: (k if k in keys else groups[k]) for k in ids}
                values = [
                    {x["id"]: int(x[metric]) for x in data if x["method"] == m and x["id"] in ids}
                    for m in (a, b)
                ]
                u, v = values
                g = [k for k in ids if v[k] > u[k]]
                l = [k for k in ids if v[k] < u[k]]
                signs = [sum(v[k] - u[k] for k in ids if rec[k] == s) for s in set(rec.values())]
                p = (
                    binomtest(sum(t > 0 for t in signs), sum(t != 0 for t in signs)).pvalue
                    if any(signs)
                    else None
                )
                pairs.append(
                    dict(
                        zip(
                            rows(old / "paired.csv")[0],
                            [
                                a,
                                b,
                                metric,
                                fam,
                                len(signs),
                                len(ids),
                                sum(u.values()),
                                sum(v.values()),
                                len(g),
                                len(l),
                                len(g) - len(l),
                                round(100 * (len(g) - len(l)) / len(ids), 4),
                                p,
                                "|".join(g),
                                "|".join(l),
                            ],
                        )
                    )
                )
    table(out / "paired.csv", pairs)
    stats = dict(
        attempts=len(rc),
        metered=len(met),
        successful=sum(x["parsed"] == "True" for x in rc),
        **{
            k: sum(float(x[k]) for x in met)
            for k in (
                "total_tokens",
                "uncached_input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "est_cost_usd",
            )
        },
        policies=totals,
        distinct=orig["distinct"] + extra,
        evaluations=len(data),
        simulation_seconds=orig["simulation_seconds"] + time.time() - start,
    )
    assert len(data) == 210 and stats["successful"] == 105
    save(out / "summary.json", stats)


if __name__ == "__main__":
    main()
