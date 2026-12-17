"""Rebuild the interactive three-camera comparison from the public telemetry and gallery."""

import argparse
import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TASKS = {
    "block-27082": ("Block", "Place the block in the bowl", 68),
    "dice-15494": ("Die", "Move the green die onto the plate", 74),
    "stapler-8135": ("Stapler", "Align the stapler with the tray", 80),
    "tape_measure-15517": ("Tape measure", "Clear the lid of the case", 86),
    "suz_011": ("Bottle", "Stand the bottle upright", 92),
}
CHAPTERS = [(10, "Dual arms"), (35, "Board wipe"), (55, "Mobile grasp"), (68, "Dexterous hands")]


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def traces(docs):
    signals = table(docs / "hand/signals.csv")
    counts = {row["id"]: int(row["robot_frames"]) for row in table(docs / "supplement.csv")}
    data = {}
    for key, (name, goal, chapter) in TASKS.items():
        frames = []
        for arm in ["panda", "iiwa"]:
            series = [s for s in signals if s["id"] == key and s["robot"] == arm]
            assert len(series) == counts[key]
            for i, row in enumerate(series):
                assert int(row["frame_idx"]) == i and abs(float(row["timestamp_s"]) - i / 30) < 1.0e-4
                if arm == "panda":
                    frames.append([row["phase"]])
                assert frames[i][0] == row["phase"]
                frames[i].extend(float(row[digit + "_N"]) for digit in ["thumb", "index", "middle"])
        data[key] = dict(
            name=name, goal=goal, chapter=chapter, frames=frames, preview=123 if key == "suz_011" else 105
        )
    return data


def js(key, x):
    return "window." + key + "=" + json.dumps(x, separators=(",", ":"), allow_nan=False) + ";\n"


def production(d):
    timing = json.loads((d / "conversion_time.json").read_text())
    usage = json.loads((d / "usage.json").read_text())
    stages = json.loads((d / "conversion_stages.json").read_text())["overall"]
    per = timing["per_episode"]
    assert stages["total_s"]["n"] == per["n"] and stages["total_s"]["median"] == per["median_s"]
    lo, hi = per["iqr_s"]
    windows = timing["production_windows_s"]

    def duration(name):
        m, s = divmod(round(windows[name]), 60)
        return f"{m} min {s} s"

    base, matched, extra, total = [usage[n] for n in ("conversion", "matched", "added_matched", "combined")]
    assert base["total_tokens"] + matched["total_tokens"] == total["total_tokens"]
    assert abs(windows["total"] - usage["production_wall_s"]) < 0.01
    markup = (
        (HERE / "timing.html")
        .read_text()
        .replace("{SHARE}", f"{stages['render_percent']['median']:.2f}%")
        .replace("{TIME}", f"{per['median_s']:.2f} s")
        .replace("{BILL}", f"${total['est_cost_usd']:.2f}")
    )
    text = [
        f"Across {per['n']} newly generated trajectories, solve-and-render runtime spans an IQR of {lo:.2f}–{hi:.2f} s "
        f"(median {per['median_seconds_per_output_second']:.2f} s per second of robot video).",
        f"Batch execution finished in {duration('total')} total ({duration('initial')} initial batch; {duration('Ego5')} Ego5), including parallel inference and verification.",
        f"All {base['metered']} primary scene proposals consumed {base['total_tokens']:,} tokens (USD {base['est_cost_usd']:.2f}); "
        f"matched ablations used {matched['total_tokens']:,} tokens (USD {matched['est_cost_usd']:.2f}, including {extra['metered']} Ego5 calls at USD {extra['est_cost_usd']:.2f}).",
        f"Total metered spend across 171 programs is {total['total_tokens']:,} tokens (USD {total['est_cost_usd']:.2f}); local color fitting adds zero extra API cost.",
    ]
    return markup, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=HERE.parents[2] / "docs")
    args = parser.parse_args()
    d = args.docs
    markup, cost = production(d)
    target = d / "index.html"
    html = target.read_text().replace("?v=14", "?v=15")
    html = re.sub(
        r'<section id="dexterity".*?</section>',
        (HERE / "hand.html").read_text().strip(),
        html,
        count=1,
        flags=re.S,
    )
    html = html.replace("Watch film <small>02:48", "Watch film <small>01:54")
    html = html.replace('src="film.vtt"', 'src="film.vtt?v=15"')
    html = html.replace(
        "Explore 64 synchronized robot replays with source and workcell cameras, downloadable motion and five controlled studies by Jianli Sun.",
        "Explore 64 robot replays, two arms with four-finger hands, three synchronized camera views and five controlled studies by Jianli Sun.",
    )
    chapters = '<div class="chapters"><span>Film chapters</span>'
    for t, label in CHAPTERS:
        chapters += f'<button data-clip="{t}"><b>{t // 60:02d}:{t % 60:02d}</b> {label}</button>'
    chapters += '<a href="#dexterity">Compare hands ↓</a></div>'
    html = re.sub(r'<div class="chapters">.*?</div>', chapters, html, count=1)
    html = html.replace(
        "Earlier mobile benchmarks · navigation and manipulation",
        "Mobile robots · navigation and manipulation",
    )
    html = html.replace(
        "Two archived demonstrations from the separate mobile protocol. The base traces and camera checks were recomputed alongside this study.",
        "Follow a TurtleBot3 around a coffee table and a Ridgeback carrying a Panda between tables. Play any view to synchronize the human recording, robot camera and workcell overview.",
    )
    html = re.sub(
        r'<div class="callout".*?(?=<details id="mobile")',
        markup,
        html,
        count=1,
        flags=re.S,
    )
    assert html.count('id="production"') == 1
    assert html.count('id="dexterity"') == html.count('id="dexcamera"') == 1 and "01:54" in html
    target.write_text(html)
    css = d / "site.css"
    css.write_text(
        css.read_text().split("#dexterity{")[0].rstrip() + "\n\n" + (HERE / "hand.css").read_text()
    )
    site = d / "site.js"
    script = site.read_text().replace("?v=14", "?v=15").replace("Math.min(141,", "Math.min(113.9,")
    script = re.sub(
        r"function showFilm\(t\)\{.*?\n\}",
        (HERE / "film.js").read_text().strip(),
        script,
        count=1,
        flags=re.S,
    )
    script = script.replace(
        "$('movie').onclose=()=>$('film').pause()",
        "$('movie').onclose=()=>{$('film').onloadedmetadata=null;$('film').pause()}",
    )
    site.write_text(script)
    (d / "hand.js").write_text(js("handTraces", traces(d)) + (HERE / "hand.js").read_text())
    metrics = json.loads((d / "results.js").read_text().split("=", 1)[1].strip().rstrip(";"))
    metrics["studies"][1]["copy"] = (
        "Across 256 embodiment transfers, 159 satisfy full-trajectory IK and 81 clear strict motion bounds "
        "(83 after IK replanning). Shifting the iiwa14 base back 200 mm raises free-object passes from 5 to 19/21, "
        "and three-finger opposition fitting lifts Allegro motion passes from 13 to 45/128."
    )
    metrics["cost"] = cost
    (d / "results.js").write_text(js("results", metrics))


if __name__ == "__main__":
    main()
