"""Publish the hand data, paired player and study summaries using the archived study site as a template."""

from pathlib import Path
import sys, os, json, shutil

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
from aggregate import *

base = OLD.parents[1] / "docs"


def js(path, field, x):
    path.write_text(
        "window."
        + field
        + "="
        + json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        + ";"
    )


def source(f):
    return json.loads((base / f).read_text().split("=", 1)[1].strip().rstrip(";"))


def main():
    d = D / "hand"
    d.mkdir(exist_ok=True)
    traces = rows(T / "hand/signals.csv")
    for file in ["signals.csv", "trials.csv", "forces_960hz.npz", "summary.json"]:
        shutil.copyfile(T / "hand" / file, d / file)
    names = ["Block", "Die", "Stapler", "Tape measure", "Bottle"]
    items = {}
    for n, x in enumerate(rows(D / "supplement.csv")):
        k = x["id"]
        f = int(x["robot_frames"])
        arr = []
        for bot in ("panda", "iiwa"):
            path = d / (bot + "_" + k + ".mp4")
            if (L / "hand" / path.name).exists():
                shutil.copyfile(L / "hand" / path.name, path)
            assert path.exists()
            a = [z for z in traces if z["robot"] == bot and z["id"] == k]
            assert len(a) == f
            for i, z in enumerate(a):
                if bot == "panda":
                    arr.append([z["phase"]])
                assert arr[i][0] == z["phase"] and int(z["frame_idx"]) == i
                arr[i].extend(round(float(z[col + "_N"]), 3) for col in ["thumb", "index", "middle"])
        items[k] = dict(name=names[n], frames=arr, preview=123 if n == 4 else 105)
    js(D / "hand.js", "handTraces", items)
    (D / "hand.js").write_text((D / "hand.js").read_text() + "\n" + (H / "hand.js").read_text())
    h = (
        (base / "index.html")
        .read_text()
        .replace("?v=13", "?v=14")
        .replace("02:22", "02:48")
        .replace(
            "Five more demonstrations</button>",
            'Five objects</button><button data-clip="135.54"><b>02:15</b> Dexterous hands</button>',
        )
        .replace('<a href="#data">Data', '<a href="#dexterity">Hands</a><a href="#data">Data')
    )
    h = (
        h.replace("65.64%", "64.77%")
        .replace("Across 48 new", "Across 53")
        .replace("135 records", "140 records")
        .replace("135</strong>clips in the initial screen", "140</strong>candidate clips")
        .replace("59</strong>original study trajectories", "64</strong>verified trajectories")
        .replace("5</strong>additional Ego trajectories", "37,550</strong>arm samples")
        .replace("robot frames in the gallery", "robot frames")
        .replace(
            "Additional experiment &nbsp; / &nbsp; 05 videos", "Ego5 &nbsp; / &nbsp; Single-object tasks"
        )
        .replace(
            "The original five studies retain their original cohorts.",
            "All five studies include these recordings. They contribute 280 visible pairs and 150 perturbation trials.",
        )
        .replace('supplement.csv">Inspect individual results', 'supplement.csv">Inspect nominal results')
        .replace("Five new conversions ↓", "Ego5 motion data ↓")
        .replace('<article class="newtrials"', (H / "hand.html").read_text() + '\n<article class="newtrials"')
        .replace(
            '<script src="site.js?v=14"></script>',
            '<script src="site.js?v=14"></script><script src="hand.js?v=14"></script>',
        )
    )
    h = (
        h.replace(
            '<a href="citation.bib">',
            '<a href="hand/signals.csv"><strong>Dexterous trajectories ↓</strong><span>23 joint angles, object poses and finger forces</span></a>\n<a href="hand/trials.csv"><strong>Grasp comparisons ↓</strong><span>Ten arm and object pairs under three controls</span></a>\n<a href="citation.bib">',
        )
        .replace("Original conversion code ↓", "Base conversion code ↓")
        .replace("What does a conversion cost?", "Generation time and API cost")
    )
    for nm in ["method.png", "extension.png", "hero.png"]:
        h = h.replace("assets/" + nm + '"', "assets/" + nm + '?v=14"')
    (D / "index.html").write_text(h)
    (D / "site.css").write_text((base / "site.css").read_text() + "\n" + (H / "hand.css").read_text())
    (D / "site.js").write_text((base / "site.js").read_text().replace("+(i+1)+'.png'", "+(i+1)+'.png?v=14'"))
    cases = source("cases.js")
    for c in cases:
        if c["id"] in items:
            c["mode"] = "New"
    js(D / "cases.js", "cases", cases)
    r = source("results.js")
    r["photo"] = {x["id"]: round(float(x["source_pct"]), 1) for x in rows(D / "photographic_area.csv")}
    r["studies"] = [
        dict(title=t, copy=b, caption=c)
        for t, b, c in [
            (
                "Source agreement",
                "Across 3,005 visible pairs from 39 trajectories, the median error between human and robot object centers fell from 11.11% of the image diagonal for a stationary reference to 4.98% for replay. Mean error fell on 36 trajectories.",
                "Both views need 1,200 visible target pixels. The original 34 trajectories track a sponge. Ego5 tracks the five individual objects using guided source masks and rendered silhouettes.",
            ),
            (
                "Robot transfer",
                "Across 256 robot substitutions, 159 tracked every pose and 81 met motion and geometry limits. Alternative IK seeds and pad assignments raised that count to 83. With the Allegro hand, three-finger fitting separately improved motion passes from 13 to 45 of 128.",
                "Left, 64 trajectories per configuration at the original mount. Right, moving the iiwa base back 200 mm improved free-object motion and contact passes from 5 to 19 of 21 with the Panda hand.",
            ),
            (
                "Contact and timing",
                "Delaying the object by one frame raised median grasp error from 0.451 to 2.281 mm across 60 replays. In Ego5 both planned and fixed 65 mm clearances passed all five tasks. All 15 early releases placed the object but broke continuous contact.",
                "Seven mechanism tests compare control strategies. Grasp consistency covers 17,225 samples in 125 intervals. Separate dual-arm tests kept contact on 14 trays and seated both objects in 18 packing trials.",
            ),
            (
                "Visual inference",
                "Medium, High and Max each generated programs for the same 35 clips. Max achieved 31 strict passes. A local image fit raised this to 34 without extra model calls. It recovered the tape measure and two packing cases.",
                "The six inference rules share 105 programs. The plot shows three effort levels and the local fit. The two confidence routers each escalated one case.",
            ),
            (
                "Robustness",
                "Across 870 perturbations of position, mass and friction, 607 runs reached their goal and 415 passed all checks. On 145 paired draws, recentering the grasp with the known initial offset raised strict passes from 71 to 130.",
                "Ego5 contributes 150 perturbations, including 112 strict passes. The other groups have 240 each. The paired gain was 40.69 percentage points with a 95% bootstrap interval of 28.28 to 53.10 points.",
            ),
        ]
    ]
    r["cost"] = [
        "Two conversion batches produced 66 Astra Max proposals in 29 min 51 s, including reviewed and screened proposals. The batches used 677,366 tokens at an estimated USD 10.16.",
        "The matched inference study used 464,348 tokens for an estimated USD 3.80. This includes 15 calls for Ego5, which took 142.4 s and used 135,378 tokens for USD 1.07. Routing and local fitting reuse the same calls.",
        "Combined generation cost was an estimated USD 13.97 for 1,141,714 metered tokens. Each call counts once. Totals use unrounded rates.",
    ]
    js(D / "results.js", "results", r)


if __name__ == "__main__":
    main()
