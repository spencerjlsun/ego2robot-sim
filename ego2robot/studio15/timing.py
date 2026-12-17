"""Recompute the conversion timing panel from the release's measured intervals."""

import argparse, csv, json
from pathlib import Path
import numpy as np


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def run(root, write):
    tab = root / "paper/tables"
    src = tab / "scale"
    dst = tab / "timing"
    prod = json.loads((tab / "usage.json").read_text())
    ego = json.loads((tab / "supplement/timing.json").read_text())
    episodes = {r["id"]: r for r in rows(src / "episodes.csv")}
    extra = {r["id"]: r for r in ego["by_episode"]}
    # Each of these calls generated one Ego5 proposal. Earlier calls may cover
    # multiple shots or candidates, so we leave their per-episode fields empty.
    calls = {r["episode_id"]: float(r["elapsed_s"]) for r in rows(tab / "supplement/receipts.csv")}
    assert set(extra) == set(calls)
    out = []
    for r in rows(src / "processing.csv"):
        k = r["id"]
        m = episodes[k]
        assert m["mode"] == r["mode"]
        secs = int(m["n"]) / float(m["hz"])
        assert abs(secs - float(r["video_s"])) < 0.0001
        fresh = m["mode"] == "New"
        assert fresh == (r["scope"] == "accepted solve and render")
        t = float(r["accepted_processing_s"]) if fresh else None
        if k in extra:
            assert abs(t - extra[k]["simulation_s"] - extra[k]["render_s"]) < 1e-7
        out.append(
            dict(
                id=k,
                batch="Ego5" if k in extra else "initial",
                category=m["category"],
                mode=m["mode"],
                output_s=round(secs, 6),
                solve_render_s=round(t, 6) if fresh else None,
                seconds_per_output_second=round(t / secs, 6) if fresh else None,
                request_s=calls.get(k),
                simulation_s=extra.get(k, {}).get("simulation_s"),
                render_s=extra.get(k, {}).get("render_s"),
                replay_only_s=None if fresh else r["accepted_processing_s"],
                scope=r["scope"],
            )
        )
    fresh = [r for r in out if r["solve_render_s"]]
    assert len(episodes) == len(out) == len(set(r["id"] for r in out)) == 64 and len(fresh) == 56

    def stats(a):
        def q(key, p=0.5):
            return round(float(np.quantile([r[key] for r in a], p)), 4)

        return dict(
            n=len(a),
            output_median_s=q("output_s"),
            median_s=q("solve_render_s"),
            iqr_s=[q("solve_render_s", x) for x in [0.25, 0.75]],
            p90_s=q("solve_render_s", 0.9),
            median_seconds_per_output_second=q("seconds_per_output_second"),
        )

    overall = stats(fresh)
    by = {
        k: stats([r for r in fresh if r["category"] == k]) for k in sorted(set(r["category"] for r in fresh))
    }
    windows = dict(
        initial=prod["initial_production_wall_s"],
        Ego5=ego["production_wall_s"],
        total=prod["conversion"]["production_wall_s"],
    )
    assert abs(windows["initial"] + windows["Ego5"] - windows["total"]) < 0.001
    summary = dict(
        processor="Apple M5",
        memory_GiB=32,
        per_episode=overall,
        groups=by,
        production_windows_s=windows,
        ego5_intervals_within_batch_s=dict(
            request_window=ego["inference_wall_s"], parallel_final_pass=ego["final_simulation_render_wall_s"]
        ),
        ego5_per_episode_median_s={
            k: round(float(np.median([r[k + "_s"] for r in fresh if r["id"] in extra])), 4)
            for k in ("request", "simulation", "render")
        },
        definitions=[
            "Per-episode samples cover the accepted solve and image generation. Tray timers include encoded readback. Whisk timers include source remapping. Some intervals overlap across workers.",
            "Eight archived or reference sequences do not have comparable generation clocks. Six have separate replay-only timers. Blank cells denote unmeasured or inapplicable fields.",
            "Production uses two disjoint wall-clock windows, including parallel runs, retries, screening and review. The first runs from batch setup through the last retained render or source remap. Ego5 runs from the first request to the final render.",
            "The new camera exports, film edit and evaluation runs are outside the two original conversion windows. Quantiles use linear interpolation. Ratios use output duration, frames divided by frame rate.",
        ],
    )
    if write:
        dst.mkdir(parents=True, exist_ok=True)
        with (dst / "conversion_time.csv").open("w", newline="") as file:
            w = csv.DictWriter(file, list(out[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        (dst / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        for p, q in [
            ("conversion_time.csv", "conversion_time.csv"),
            ("summary.json", "conversion_time.json"),
        ]:
            (root / "docs" / q).write_bytes((dst / p).read_bytes())
    else:
        assert summary == json.loads((dst / "summary.json").read_text())
        assert rows(dst / "conversion_time.csv") == [
            {k: str(v) if v is not None else "" for k, v in r.items()} for r in out
        ]
        assert (root / "docs/conversion_time.csv").read_bytes() == (dst / "conversion_time.csv").read_bytes()
        assert (root / "docs/conversion_time.json").read_bytes() == (dst / "summary.json").read_bytes()
    print(windows, overall, summary["ego5_per_episode_median_s"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    run(a.root, a.write)
