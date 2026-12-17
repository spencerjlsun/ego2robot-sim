"""Rebuild the multi-view and processing time figures from public media and tables."""

from pathlib import Path
import csv, json
import cv2 as cv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

base = Path(__file__).resolve().parent
D, T, F = base.parents[1] / "docs", base.parent / "tables", base / "figures"
ink, soft, teal, orange, grid = "#102835", "#3D5461", "#00786D", "#C75023", "#D4DEDF"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.6,
        "text.color": ink,
        "axes.labelcolor": soft,
        "xtick.color": soft,
        "ytick.color": soft,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": grid,
        "pdf.fonttype": 42,
        "savefig.dpi": 360,
    }
)


def save(fig, name):
    fig.savefig(F / (name + ".pdf"))
    fig.savefig(D / "assets" / (name + ".png"), dpi=305)
    plt.close(fig)


def timing():
    data = list(csv.DictReader((T / "timing/conversion_time.csv").open()))
    groups = ["Two objects", "Bottle", "Loaded tray", "Whisking", "Additional Ego"]
    stat = json.loads((T / "timing/summary.json").read_text())
    fig = plt.figure(figsize=(3.42, 1.69))
    ax = fig.add_axes([0.278, 0.224, 0.587, 0.66])
    ax.set(xlim=(0, 99), ylim=(4.6, -0.6), xticks=[0, 20, 40, 60, 80], yticks=[])
    ax.tick_params(axis="x", length=2, pad=2, labelsize=7.0)
    ax.grid(axis="x", color=grid, linewidth=0.55)
    ax.axvline(stat["per_episode"]["median_s"], lw=0.86, ls=(0, (2, 2)), color="#697D80", zorder=1)
    for pos, (x, s) in enumerate([(-45, "Group"), (-7, "n"), (0, "Solve and render (s)"), (120, "Median (s)")]):
        ax.text(
            x,
            -0.97,
            s,
            ha="right" if pos in (1, 3) else "left",
            va="center",
            weight="bold",
            size=7.4,
        )
    for i, k in enumerate(groups):
        v = sorted(float(r["solve_render_s"]) for r in data if r["solve_render_s"] and r["category"] == k)
        ax.text(
            -45,
            i,
            {"Additional Ego": "Ego5", "Two objects": "Packing", "Loaded tray": "Tray"}.get(k, k),
            size=7.35,
            va="center",
        )
        ax.text(-7, i, str(len(v)), size=7.3, va="center", ha="right", color=soft)
        ax.text(
            119, i, f"{np.median(v):.2f}", size=7.35, va="center", ha="right", color=orange, weight="bold"
        )
        assert abs(stat["groups"][k]["median_s"] - np.median(v)) < 0.0001
        jitter = [0, -0.20, 0.20, -0.35, 0.35]
        ypos = []
        for j, x in enumerate(v):
            offsets = [
                a for a in jitter if all(abs(a - y) > 0.16 or x - x0 > 2.3 for y, x0 in zip(ypos, v[:j]))
            ]
            ypos.append(offsets[0] if offsets else jitter[j % 5])
        ax.scatter(v, np.array(ypos) + i, edgecolors="white", linewidth=0.28, color=teal, s=10, zorder=3)
        ax.vlines(np.median(v), i - 0.35, i + 0.35, color=orange, lw=1.4, zorder=4)
    fig.text(0.278, 0.023, "56 new trajectories", color=soft, size=7.1)
    fig.text(0.985, 0.023, "Pooled median: 31.13 s", color=ink, weight="bold", size=7.1, ha="right")
    save(fig, "timing")


def get(path, idx):
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    cap.set(cv.CAP_PROP_POS_FRAMES, idx)
    ok, im = cap.read()
    cap.release()
    assert ok, path
    return cv.cvtColor(im, cv.COLOR_BGR2RGB)


def views():
    # The shipped human clips have already been retimed with the frame map.
    tasks = [
        ("block-27082", "iiwa", "Block", 107),
        ("dice-15494", "panda", "Die", 99),
        ("stapler-8135", "panda", "Stapler", 110),
        ("tape_measure-15517", "panda", "Tape", 145),
        ("suz_011", "iiwa", "Bottle", 114),
    ]
    w = 112
    h = w * 9 / 16
    W, H = 512, 14 + 5 * (h + 2) - 2
    fig = plt.figure(figsize=(W / 72, H / 72))

    def label(x, y, t, **kw):
        fig.text(x / W, 1 - y / H, t, va="center", **kw)

    for j, name in enumerate(["Human observation", "Registered camera", "Workcell camera", "Contact camera"]):
        label(58 + j * (w + 2), 6, name, weight="bold", size=8.05)
    for i, (k, arm, name, idx) in enumerate(tasks):
        y = 14 + i * (h + 2)
        tag = arm + "_" + k
        for j, path in enumerate(
            [D / "media" / k / "human.mp4"] + [D / "hand" / (tag + v + ".mp4") for v in ["_ego", "_wide", ""]]
        ):
            pic = get(path, idx)
            ax = fig.add_axes([(58 + j * (w + 2)) / W, 1 - (y + h) / H, w / W, h / H])
            ax.imshow(pic, aspect="equal", interpolation="lanczos")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_edgecolor("#C9D6DA"); sp.set_linewidth(0.45)
        label(0, y + h / 2 - 10, name, weight="bold", size=8.25)
        label(0, y + h / 2 + 0.5, {"panda": "Panda", "iiwa": "iiwa 14"}[arm], color=teal, size=7.9)
        label(0, y + h / 2 + 11.2, f"{idx / 30:.2f} s", color=soft, size=7.4)
    save(fig, "views")


def installation():
    fig = plt.figure(figsize=(3.42, 0.952))
    badges = ["(a) Original mount (occluded)", "(b) Relocated + rotated grasp (clear)"]
    for i, folder in enumerate([D / "hand", D / "hand/diagnostic"]):
        ax = fig.add_axes([i * 0.505, 0, 0.495, 1])
        ax.imshow(get(folder / "iiwa_dice-15494_ego.mp4", 100), interpolation="lanczos")
        ax.text(0.03, 0.93, badges[i], transform=ax.transAxes, fontsize=5.2, weight="bold",
                color="white", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="#102835", ec="none", alpha=0.82))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#C9D6DA"); sp.set_linewidth(0.45)
    save(fig, "installation")


if __name__ == "__main__":
    installation()
    timing()
    views()
