"""Create the Ego2Robot project film using the public replays and state traces.

All shots use their published frame maps. The close-up of the wipe is explicitly
marked as a fourfold slow replay. Music is synthesized locally at 120 bpm.
"""

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
import wave

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, HZ = 1600, 900, 30
CV_THREADS = [cv.CAP_PROP_N_THREADS, 1] if hasattr(cv, "CAP_PROP_N_THREADS") else []
cv.setNumThreads(1)
INK, DARK, WHITE, MINT = "#0D2828", "#0D2223", "#F7F7F1", "#93F0C9"
TEAL, AMBER, ORANGE = "#007664", "#FFC783", "#D75B31"
MUTED, SUB, FAINT = "#AFCDC3", "#48635E", "#31504D"
HERE = Path(__file__).resolve().parent
AUTHOR = "Jianli Sun"
INSTITUTE = "Institute of Automation, Chinese Academy of Science"
TITLE = "Ego2Robot"
PROJECT = "spencerjlsun.github.io/ego2robot-sim"


def load(p):
    return Path(p).read_text(encoding="utf8")


def read(p):
    return json.loads(load(p))


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def capture(path):
    c = cv.VideoCapture(str(path), cv.CAP_FFMPEG, CV_THREADS)
    if not c.isOpened():
        raise ValueError(f"Could not open {path}")
    return c


def rgb(html):
    return tuple(bytes.fromhex(html[1:]))


@lru_cache(None)
def font(size, style):
    font_dir = Path("/System/Library/Fonts")
    name, index, fallback = {
        "normal": ("HelveticaNeue.ttc", 0, "DejaVuSans"),
        "bold": ("HelveticaNeue.ttc", 1, "DejaVuSans-Bold"),
        "medium": ("HelveticaNeue.ttc", 10, "DejaVuSans"),
        "serif": ("Supplemental/Georgia.ttf", 0, "DejaVuSerif"),
        "mono": ("Supplemental/Andale Mono.ttf", 0, "DejaVuSansMono"),
    }[style]
    try:
        return ImageFont.truetype(str(font_dir / name), size, index=index)
    except OSError:
        return ImageFont.truetype(fallback + ".ttf", size)


def text(im, x, y, words, size, color=WHITE, style="normal", right=False, width=None):
    width = width if width is not None else x if right else im.width - x
    f = font(size, style)
    while f.getlength(words) > width and size > 12:
        size -= 1
        f = font(size, style)
    d = ImageDraw.Draw(im)
    d.text((x, y), words, font=f, anchor="rt" if right else "lt", fill=color)


def para(im, x, y, words, size, width, color=WHITE, style="normal", leading=1.3):
    f = font(size, style)
    line = ""
    for token in words.split():
        if f.getlength(line + " " + token) > width and line:
            text(im, x, y, line, size, color, style)
            y += round(size * leading)
            line = ""
        line += (" " if line else "") + token
    if line:
        text(im, x, y, line, size, color, style)
    return y + round(size * leading)


def title(im, x, y, size):
    f = font(size, "bold")
    for s, color in [("Ego", INK), ("2", TEAL), ("Robot", INK)]:
        ImageDraw.Draw(im).text((x, y), s, font=f, anchor="ls", fill=color)
        x += round(f.getlength(s))


def card(label, section, headline, light=False):
    im = Image.new("RGB", (W, H), WHITE if light else DARK)
    accent, ink, quiet = (TEAL, INK, SUB) if light else (MINT, WHITE, MUTED)
    text(im, 56, 36, label.upper(), 21, accent, "mono")
    text(im, W - 56, 36, section.upper(), 21, quiet, "mono", True)
    text(im, 53, 91, headline, 62, ink, "serif", width=W - 105)
    return im


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def crop(im, width, height, x0=0.5, y0=0.5, zoom=1):
    """Fill a presentation window with a fixed crop, preserving aspect ratio."""
    hh, ww = im.shape[:2]
    scale = min(ww / width, hh / height) / zoom
    cw, ch = round(width * scale), round(height * scale)
    ax = min(ww - cw, max(0, round(ww * x0 - cw / 2)))
    ay = min(hh - ch, max(0, round(hh * y0 - ch / 2)))
    return cv.resize(
        im[ay : ay + ch, ax : ax + cw],
        (width, height),
        interpolation=cv.INTER_AREA if scale > 1 else cv.INTER_CUBIC,
    )


def insert(bg, x, y, image):
    bg[y : y + image.shape[0], x : x + image.shape[1]] = image


@lru_cache(800)
def label(words, size, color, bg, style):
    f = font(size, style)
    im = Image.new("RGB", (math.ceil(f.getlength(words)) + 4, size + 10), bg)
    text(im, 1, 2, words, size, color, style)
    return np.array(im)


def variable(bg, x, y, words, size=21, color=MINT, base=DARK, style="mono", right=False):
    patch = label(words, size, color, base, style)
    insert(bg, x - patch.shape[1] if right else x, y, patch)


@dataclass
class Shot:
    kind: str
    seconds: float
    episode: str
    start: int
    title: str
    line: str
    views: tuple = ("human", "ego")
    speed: float = 1.0
    category: str = "Demonstration"
    labels: tuple = ("HUMAN VIDEO", "ROBOT   /   SOURCE VIEW")

    @property
    def frames(self):
        return round(self.seconds * HZ)


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def edit(tables, cases, extra):
    source = read(tables / "scale/visual.json")["total"]
    area = {r["id"]: float(r["source_pct"]) for r in rows(tables / "scale/photographic_area.csv")}
    for row in rows(tables / "supplement/supplement.csv"):
        area.setdefault(row["id"], float(row["unmasked_source_pct"]))
    assert len(area) == 53
    transfer = read(tables / "transfer/bottles.json")["cases"]
    grip = read(tables / "control/grip_summary.json")["overall"]
    tray = read(tables / "scale/tray_wrist_feedback.json")
    motion = read(tables / "transfer/hand_motion.json")
    forces = read(tables / "hand/summary.json")
    fit = {r["method"]: r for r in read(tables / "inference/summary.json")["policies"]}
    robust = read(tables / "robust/stress_summary.json")
    perturb = next(r for r in robust["groups"] if r["mode"] == "fixed" and r["family"] == "all")
    paired = next(r for r in robust["comparison"] if r["metric"] == "strict")
    arms = ["dexterous_allegro", "iiwa_allegro"]
    direct, tripod = [sum(motion[a + "_" + v]["passed"] for a in arms) for v in ("direct", "tripod")]
    sample = sum(motion[a + "_direct"]["n"] for a in arms)
    n = len(cases)
    frames = sum(c["n"] for c in cases.values())
    arm_samples = sum(c["arms"] * c["n"] for c in cases.values())
    assert (n, frames, arm_samples) == (64, 23056, 37550)
    assert source["episodes"] == 39 and grip["episodes"] == 60
    assert sample == 2 * n and fit["max"]["n"] == fit["local"]["n"] == 35
    assert perturb["trials"] == 870 and paired["draws"] == 145
    assert forces["tripod"]["weak_substeps"] == 0
    stats = dict(
        source=source,
        retained=dict(trajectories=len(area), mean_pct=np.mean(list(area.values()))),
        grip=grip,
        count=n,
        frames=frames,
        arm_samples=arm_samples,
        perturb=perturb,
        comparisons=[
            [
                "Visual inference",
                "Add local image fitting to Astra Max",
                fit["max"]["strict"],
                fit["local"]["strict"],
                fit["max"]["n"],
            ],
            ["Allegro motion", "Plan a three-finger grasp", direct, tripod, sample],
            [
                "Allegro grasp",
                "Fit finger spacing to the object",
                forces["fixed_span"]["strict_pass"],
                forces["tripod"]["strict_pass"],
                forces["tripod"]["trials"],
            ],
            [
                "Perturbed objects",
                "Replan for the known pickup offset",
                paired["fixed"],
                paired["shifted"],
                paired["draws"],
            ],
        ],
    )
    signals = rows(tables / "hand/signals.csv")
    stats["signals"] = {}
    for robot, k in [("panda", "dice-15494"), ("iiwa", "suz_011")]:
        block = [r for r in signals if r["robot"] == robot and r["id"] == k]
        assert [int(r["frame_idx"]) for r in block] == list(range(cases[k]["n"]))
        f = np.array([[float(r[x + "_N"]) for x in ("index", "middle", "thumb")] for r in block])
        assert np.isfinite(f).all() and f.min() >= 0 and f.max() < 2.5
        stats["signals"][k] = (f, [r["phase"] for r in block])
    roll = [
        Shot(
            "intro",
            6,
            "hoyer_reorient-03060",
            55,
            TITLE,
            "Object-centric robot replay from human video. A bottle turns upright and lands in a basket.",
        ),
        Shot(
            "method",
            8,
            "hoyer_tray-03690",
            0,
            "From a video to a robot program",
            "The tray and its contents travel together. Both wrists follow the same tray rotation.",
            ("human", "ego", "wide"),
        ),
        Shot(
            "motion",
            7,
            "hoyer_tray-03300",
            15,
            "Export the motion and contact states",
            f"Independent wrists lost contact in {tray['independent']['missing_pad_force']} of {tray['n']} trials. "
            f"Coupled rotation kept contact in all {tray['coupled']['passing']}.",
            ("ego", "wide"),
        ),
        Shot(
            "pair",
            11,
            "hoyer_pick-03810",
            34,
            "Two objects, two release times",
            "The right hand places the tube first. The left hand turns the sponge onto its edge.",
            category="Bimanual manipulation",
        ),
        Shot(
            "pair",
            10,
            "erase",
            0,
            "Wipe the board",
            "Pick up the eraser, press the felt against the board, sweep once and put the tool down.",
            category="Surface contact",
        ),
        Shot(
            "stroke",
            6,
            "erase",
            137,
            "How hard does the eraser press?",
            "Quarter-speed close-up. The trace measures simulated force normal to the board.",
            speed=0.25,
        ),
        Shot(
            "pair",
            10,
            "drawer",
            14,
            "Open the drawer and stow the block",
            "The gripper pulls along the rail, releases the handle and returns for the block.",
            category="Joint constraint",
        ),
        Shot(
            "pair",
            7,
            "tallcap",
            364,
            "Brace the bottle and turn the cap",
            "One arm holds the bottle while the other releases, regrips and lifts the cap.",
            category="Bimanual manipulation",
        ),
        Shot(
            "pair",
            6,
            "polish",
            275,
            "Guide the tool along the bore",
            "Six industrial clips describe a continuous operation with two loaded passes.",
            ("human", "wide"),
            category="Industrial footage",
            labels=("HUMAN VIDEO", "ROBOT   /   WORKCELL"),
        ),
        Shot(
            "pair",
            6,
            "batter_out",
            103,
            "Recover a stirring motion",
            "A YouCook2 excerpt supplies the motion. The whisk moves simulated particles around the bowl.",
            ("ego", "wide"),
            category="Internet video",
            labels=("ROBOT   /   TOOL VIEW", "ROBOT   /   WORKCELL"),
        ),
        Shot(
            "pair",
            8,
            "hoyer_reorient-03060",
            26,
            "Transfer the task to another arm",
            f"Moving the iiwa mount back 200 mm raised strict passes from {transfer[1]['task_and_motion']} to "
            f"{transfer[-1]['task_and_motion']} across 16 bottle trials.",
            ("wide", "iiwa"),
            category="Robot transfer",
            labels=("PANDA", "KUKA IIWA   /   200 MM SETBACK"),
        ),
        Shot(
            "evidence",
            8,
            "hoyer_pick-02340",
            97,
            "Measure the replay",
            f"Median object-center error fell from {source['fixed_pct']:.2f}% to {source['median_pct']:.2f}% "
            "of the image diagonal.",
            ("ego", "wide"),
        ),
    ]
    for j, row in enumerate(extra):
        k = row["id"]
        assert k in cases
        hz, frames = cases[k]["hz"], cases[k]["n"]
        assert hz == HZ and frames > 0
        roll.append(
            Shot(
                "pair",
                frames / hz,
                k,
                0,
                row["title"],
                row["line"],
                tuple(row.get("views", ["human", "ego"])),
                category=f"Egocentric transfers    {j + 1:02d} / {len(extra):02d}",
                labels=tuple(row.get("labels", ["HUMAN VIDEO", "ROBOT   /   SOURCE VIEW"])),
            )
        )
    roll.extend(
        [
            Shot(
                "hand",
                cases["dice-15494"]["n"] / HZ,
                "dice-15494",
                0,
                "Pick up a die with three fingers",
                f"Without preload, the hands lifted {forces['no_preload']['lifted']} of {forces['tripod']['trials']} loads. With fitted spacing and preload, they lifted all {forces['tripod']['lifted']}.",
                ("human", "panda"),
                category="Panda + Allegro",
            ),
            Shot(
                "hand",
                cases["suz_011"]["n"] / HZ,
                "suz_011",
                0,
                "Turn a bottle without losing contact",
                f"Three fingers stayed in contact through {forces['tripod']['carry_substeps']:,} carry steps across five objects and two arms.",
                ("human", "iiwa"),
                category="KUKA iiwa 14 + Allegro",
            ),
            Shot(
                "summary",
                8,
                "hoyer_pick-02340",
                97,
                "How many trials passed?",
                f"Local fitting raised strict passes from {fit['max']['strict']} to {fit['local']['strict']} of {fit['max']['n']}. Replanning for known offsets raised them from {paired['fixed']} to {paired['shifted']} of {paired['draws']}.",
                ("ego", "wide"),
            ),
        ]
    )
    # End on a whole second without changing the replay clocks.
    length = (math.ceil(sum(s.frames for s in roll) / HZ + 6.1) * HZ - sum(s.frames for s in roll)) / HZ
    roll.append(
        Shot(
            "end",
            length,
            "hoyer_tray-03690",
            36,
            TITLE,
            "Browse the paired videos, robot trajectories and evaluation data at " + PROJECT + ".",
            ("ego", "wide"),
        )
    )
    return roll, stats


class Scene:
    def __init__(self, docs, shot, index, cases, stats, extra):
        self.shot, self.count = shot, shot.frames
        self.index = index
        self.stats, self.extra = stats, extra
        self.key, self.labels = shot.episode, shot.labels
        self.case = cases[shot.episode]
        self.hz, self.n = self.case["hz"], self.case["n"]
        self.paths = [docs / "media" / self.key / (v + ".mp4") for v in shot.views]
        if shot.kind == "hand":
            self.paths[1] = docs / "hand" / (shot.views[1] + "_" + self.key + ".mp4")
        self.caps = [capture(p) for p in self.paths]
        self.indices = shot.start + np.floor(np.arange(shot.frames) * self.hz * shot.speed / HZ).astype(int)
        if self.key == "erase" and shot.kind == "pair":
            # The source is 9.9 seconds. Hold the final pose three frames.
            self.indices = np.minimum(self.indices, self.n - 1)
        if self.key in [r["id"] for r in extra]:
            assert np.array_equal(self.indices, np.arange(self.n))
        assert 0 <= shot.start <= self.indices[-1] < self.n, (self.key, self.n, self.indices[-1])
        for cap in self.caps:
            assert int(cap.get(cv.CAP_PROP_FRAME_COUNT)) == self.n
            assert abs(cap.get(cv.CAP_PROP_FPS) - self.hz) < 0.02
            cap.set(1, shot.start)
        self.traces = {}
        keys = {
            "stroke": ["board_normal_N", "eef_xyz_base_m", "tool_board_contact"],
            "method": ["eef_uv_px"],
            "motion": ["eef_xyz_base_m", "joints_rad", "contact_flag", "gripper_width_m"],
        }
        if shot.kind in keys:
            with np.load(docs / "data" / (self.key + ".npz")) as z:
                self.traces = {k: z[k] for k in keys[shot.kind]}
        self.bg = np.asarray(self.background())
        self.previous = shot.start - 1

    def close(self):
        for cap in self.caps:
            cap.release()

    def background(self):
        s = self.shot
        if s.kind in ("intro", "end"):
            im = Image.new("RGB", (W, H), WHITE)
            txt = (
                "HUMAN VIDEO    /    ROBOT REPLAY"
                if s.kind == "intro"
                else "OPEN DATA    /    REPRODUCIBLE STUDIES"
            )
            text(im, 66, 57, txt, 20, TEAL, "mono")
            title(im, 59, 282 if s.kind == "intro" else 221, 109)
            if s.kind == "intro":
                text(im, 64, 357, "Object-centric robot", 47, INK, "serif")
                text(im, 64, 422, "replay from human video", 47, INK, "serif")
                ImageDraw.Draw(im).line((66, 541, 649, 541), "#CDDDDA", 4)
                text(im, 66, 659, AUTHOR, 34, INK, "medium")
                text(im, 66, 714, "Institute of Automation,", 27, SUB)
                text(im, 66, 751, "Chinese Academy of Science", 27, SUB)
            else:
                text(im, 65, 307, f"{self.stats['count']} robot trajectories", 42, INK, "serif", width=617)
                if self.extra:
                    text(im, 65, 369, f"{self.stats['frames']:,} robot frames", 42, TEAL, "serif", width=617)
                text(im, 64, 492, AUTHOR, 31, INK, "medium")
                text(im, 65, 548, INSTITUTE, 23, SUB, width=633)
                text(im, 65, 752, PROJECT, 26, TEAL, "mono", width=622)
            return im
        if s.kind == "method":
            im = card("01    /    Method", "Coupled motion", s.title, True)
            for j, (head, title_, body) in enumerate(
                [
                    (
                        "01   HUMAN VIDEO",
                        "Read the event",
                        "Astra Max proposes the load, grasp order and destination.",
                    ),
                    (
                        "02   REGISTERED VIEW",
                        "Fit the interaction",
                        "Keep the photographed table. Align the tray and the two wrist paths.",
                    ),
                    (
                        "03   WORKCELL",
                        "Check the grasp",
                        "Simulate contact in MuJoCo. Revise the motion if a gripper slips.",
                    ),
                ]
            ):
                left = 56 + j * 501
                text(im, left, 227, head, 20, TEAL, "mono")
                text(im, left, 584, title_, 35, INK, "medium")
                para(im, left, 641, body, 25, 463, SUB)
            ImageDraw.Draw(im).line((56, 772, 1544, 772), "#CDDDD9", 2)
            text(im, 55, 807, s.line, 27, INK, "medium")
            return im
        if s.kind == "motion":
            im = card("02    /    Robot data", "Dual Panda", s.title)
            text(im, 56, 203, "WORKCELL   /   30 Hz", 19, MINT, "mono")
            text(im, 1006, 203, "TWO ARMS   /   14 JOINTS", 19, MINT, "mono")
            for j, s_ in enumerate(["Left hand", "Right hand"]):
                yy = 258 + j * 211
                text(im, 1006, yy, s_, 31, WHITE, "medium")
                text(im, 1006, yy + 53, "ANGLES", 18, MUTED, "mono")
                text(im, 1006, yy + 124, "TCP XYZ (mm)", 18, MUTED, "mono")
                ImageDraw.Draw(im).line((1006, yy + 185, 1544, yy + 185), FAINT, 1)
            text(im, 1005, 704, "Each trace shows one joint’s range.", 21, MUTED)
            text(im, 55, 803, s.line, 28, WHITE, width=W - 116)
            return im
        if s.kind == "stroke":
            im = card("Surface contact    /    Detail", "Quarter speed", s.title, True)
            text(im, 56, 208, "HUMAN VIDEO   /   DETAIL", 19, TEAL, "mono")
            text(im, 561, 208, "ROBOT   /   DETAIL", 19, TEAL, "mono")
            text(im, 1077, 208, "BOARD FORCE   /   SIMULATED", 19, TEAL, "mono")
            trace = self.traces["board_normal_N"]
            contact = np.where(self.traces["tool_board_contact"])[0]
            pts = self.traces["eef_xyz_base_m"][contact, 0, :2]
            length = round(1000 * np.linalg.norm(pts[-1] - pts[0]))
            text(im, 1077, 377, "Normal force", 25, SUB)
            d = ImageDraw.Draw(im)
            for y, v in [(455, 4), (545, 2), (635, 0)]:
                text(im, 1077, y - 10, str(v), 19, SUB, "mono")
                d.line((1111, y, 1542, y), "#BCD4CE", 2)
            for off, t in enumerate([0, 0.5, 1.0]):
                text(im, 1111 + off * 147, 651, f"{t:.1f}", 17, SUB, "mono")
            text(im, 1543, 651, "1.47 s", 17, SUB, "mono", True)
            text(im, 1078, 713, "ROBOT TIME FROM DETAIL START", 18, SUB, "mono")
            text(
                im,
                56,
                805,
                f"The tool travels {length} mm along the board. Simulated normal force peaks at {trace.max():.2f} N.",
                28,
                INK,
            )
            return im
        if s.kind == "evidence":
            im = card("Image agreement", f"{self.stats['count']} trajectories", s.title)
            a, v = self.stats["retained"], self.stats["source"]
            for j, (value, detail) in enumerate(
                [
                    (
                        f"{v['fixed_pct']:.2f}% to {v['median_pct']:.2f}%",
                        "Median error, fixed center vs. robot replay",
                    ),
                    (f"{a['mean_pct']:.2f}%", f"Mean source area in {a['trajectories']} replays"),
                    (f"{self.stats['frames']:,}", f"Robot frames across {self.stats['count']} trajectories"),
                ]
            ):
                y = 230 + 170 * j
                text(im, 56, y, value, 52, MINT, "medium")
                text(im, 56, y + 75, detail, 25, WHITE, width=535)
            text(im, 645, 198, "ROBOT   /   REGISTERED CAMERA", 19, MUTED, "mono")
            para(
                im,
                56,
                790,
                f"Object-center error as a fraction of the image diagonal. We scored {v['visible']:,} visible frame pairs from {v['episodes']} trajectories.",
                24,
                W - 118,
                MUTED,
            )
            return im
        if s.kind == "hand":
            im = card("Dexterous transfer", s.category, s.title)
            text(im, 56, 197, "SIMULATED GRASP", 20, MINT, "mono")
            text(im, 1072, 197, "HUMAN VIDEO", 20, MUTED, "mono")
            text(im, 1072, 534, "CONTACT FORCE   /   NEWTONS", 19, MINT, "mono")
            for j, name in enumerate(["Index", "Middle", "Thumb"]):
                y = 596 + 63 * j
                text(im, 1072, y, name, 25, WHITE, "medium")
                ImageDraw.Draw(im).rectangle((1195, y + 6, 1423, y + 18), fill=FAINT)
            text(im, 56, 817, s.line, 28, WHITE, width=W - 112)
            return im
        if s.kind == "summary":
            im = card("Evaluation", "Paired comparisons", s.title, True)
            text(im, 56, 211, "EXPERIMENT", 20, TEAL, "mono")
            text(im, 467, 211, "CHANGE", 20, TEAL, "mono")
            text(im, 1168, 211, "BEFORE", 20, SUB, "mono", right=True)
            text(im, 1543, 211, "AFTER", 20, TEAL, "mono", right=True)
            d = ImageDraw.Draw(im)
            for j, (name, description, a, b, n) in enumerate(self.stats["comparisons"]):
                top = 263 + j * 119
                d.line((56, top, 1544, top), "#C9DAD5", 2)
                text(im, 56, top + 31, name, 33, INK, "medium", width=393)
                text(im, 467, top + 36, description, 26, SUB, width=510)
                text(im, 1168, top + 29, f"{a} / {n}", 34, SUB, "medium", right=True)
                text(im, 1543, top + 29, f"{b} / {n}", 34, TEAL, "bold", right=True)
                d.line((1196, top + 43, 1330, top + 43), "#A9C6BC", 3)
                d.line((1318, top + 35, 1330, top + 43, 1318, top + 51), "#A9C6BC", 3)
                d.rectangle((56, top + 91, 1544, top + 97), "#E2EAE6")
            p = self.stats["perturb"]
            text(
                im,
                56,
                780,
                f"With fixed commands, {p['strict']} of {p['trials']} perturbed trials passed every check. The paired test replays the first five draws per scene.",
                26,
                INK,
                width=W - 112,
            )
            text(
                im,
                56,
                836,
                "Allegro motion counts feasible trajectories. The other comparisons require both task completion and valid motion.",
                21,
                SUB,
                width=W - 112,
            )
            return im
        additional = s.category.startswith("Egocentric")
        ink, accent, quiet = (INK, TEAL, SUB) if additional else (WHITE, MINT, MUTED)
        im = card("Ego2Robot", s.category, s.title, additional)
        for j, name in enumerate(s.labels):
            x = 52 + j * (503 if len(s.views) == 3 else 755)
            text(im, x, 208, name, 21, accent if j else quiet, "mono")
        text(im, 54, 759, s.line, 29, ink, width=W - 110)
        id_ = self.case.get("source", "Human video").split(" · ")[0]
        text(im, 54, 831, f"{id_}    /    {self.hz} Hz replay".upper(), 18, quiet, "mono", width=820)
        return im

    def frame(self, i):
        s, key = self.shot, self.key
        idx = int(self.indices[i])
        if idx != self.previous:
            for cap in self.caps:
                if idx > self.previous + 1:
                    cap.set(1, idx)
            self.images = []
            for cap in self.caps:
                ok, img = cap.read()
                if not ok:
                    raise ValueError(f"Frame {idx} missing in {key}")
                self.images.append(cv.cvtColor(img, cv.COLOR_BGR2RGB))
            self.previous = idx
        out = self.bg.copy()
        a, b = self.images[:2]
        if s.kind == "intro":
            # The wipe changes only the camera image, never the kinematic state.
            half = W - 721
            first, second = [crop(arr, half, H, 0.52, 0.5) for arr in [a, b]]
            c = round((1 - ease((i / HZ - 1.20) / 1.35)) * half)
            out[:, 721 : 721 + c] = first[:, :c]
            out[:, 721 + c :] = second[:, c:]
            if 2 <= c <= half - 2:
                out[:, 721 + c - 2 : 721 + c + 2] = rgb(WHITE)
            out[539:544, 66 : 66 + round(583 * i / self.count)] = rgb(ORANGE)
        elif s.kind == "method":
            for j, image in enumerate(self.images):
                panel = crop(image, 486, 273)
                if j == 1:
                    uv = self.traces["eef_uv_px"][: idx + 1] * [486 / image.shape[1], 273 / image.shape[0]]
                    for g, track in enumerate(uv.transpose(1, 0, 2)):
                        route = np.int32(track.round())
                        for col, thick in [(rgb(INK), 5), (rgb(AMBER), 3)]:
                            cv.polylines(panel, [route], False, col, thick, cv.LINE_AA)
                        cv.circle(panel, route[-1], 9, rgb(INK), -1, cv.LINE_AA)
                        cv.circle(panel, route[-1], 6, rgb(AMBER), -1, cv.LINE_AA)
                insert(out, 56 + j * 501, 266, panel)
        elif s.kind == "motion":
            insert(out, 56, 244, crop(b, 900, 506))
            nrm = self.traces
            for j in range(2):
                y = 258 + 211 * j
                closed = nrm["contact_flag"][idx, j]
                width = round(nrm["gripper_width_m"][idx, j] * 1000)
                state = ("CONTACT" if closed else "CLEAR") + f"   /   WIDTH {width} mm"
                variable(out, 1544, y + 7, state, 20, MINT if closed else MUTED, right=True)
                xyz = nrm["eef_xyz_base_m"][idx, j]
                variable(out, 1544, y + 119, " ".join(f"{v:>5.0f}" for v in xyz * 1000), 23, WHITE, right=True)
                angles = nrm["joints_rad"][self.indices[: i + 1], j, :]
                for h in range(7):
                    x = 1152 + h * 56
                    span = 48
                    q = angles[:, h]
                    q0 = nrm["joints_rad"][self.indices, j, h]
                    amp = max(0.21, np.ptp(q0))
                    ys = y + 64 - (q - (q0.min() + q0.max()) / 2) * 48 / amp
                    xs = np.arange(i + 1) * span / (self.count - 1) + x
                    pts = np.rint(16 * np.stack([xs, ys], -1)).astype("int32")
                    cv.line(out, (x, y + 94), (x + span, y + 94), rgb(FAINT), 1)
                    cv.polylines(out, [pts], False, rgb(MINT if j == 0 else AMBER), 2, cv.LINE_AA, 4)
                    cv.circle(out, pts[-1], 48, rgb(WHITE), -1, cv.LINE_AA, 4)
        elif s.kind == "stroke":
            # Fixed crops locate the eraser at the board, with no warping.
            for j, (image, x, y, zoom) in enumerate([(a, 0.49, 0.61, 1.95), (b, 0.414, 0.606, 2.43)]):
                insert(out, 56 + 505 * j, 258, crop(image, 485, 485, x, y, zoom))
            force = self.traces["board_normal_N"]
            variable(out, 1075, 281, f"{force[idx]:.2f} N", 64, TEAL, WHITE, "medium")
            sample = np.arange(self.indices[0], idx + 1)
            xp = 1111 + 431 * (sample - self.indices[0]) / (self.indices[-1] - self.indices[0])
            yy = 635 - 45 * force[sample]
            pts = np.rint(np.column_stack([xp, yy])).astype("int32")
            cv.polylines(out, [pts], False, rgb(TEAL), 4, cv.LINE_AA)
            cv.circle(out, pts[-1], 8, rgb(ORANGE), -1, cv.LINE_AA)
        elif s.kind == "evidence":
            insert(out, 644, 238, crop(a, 900, 506))
        elif s.kind == "hand":
            insert(out, 56, 234, crop(b, 976, 549))
            # Retain the full extent of each human frame including the 4:3 source.
            h, w = a.shape[:2]
            scale = min(472 / w, 266 / h)
            dw, dh = round(w * scale), round(h * scale)
            insert(
                out,
                1072 + (472 - dw) // 2,
                234 + (266 - dh) // 2,
                cv.resize(a, (dw, dh), interpolation=cv.INTER_AREA),
            )
            f, phase = self.stats["signals"][key]
            variable(out, 1032, 195, phase[idx].upper(), 20, MINT, DARK, right=True)
            for j, value in enumerate(f[idx]):
                y = 596 + 63 * j
                col = AMBER if j == 2 else MINT
                out[y + 6 : y + 19, 1195 : 1195 + round(value / 2.5 * 229)] = rgb(col)
                variable(out, 1544, y - 1, f"{value:.2f}", 25, col, DARK, right=True)
            out[783:787, 56 : 56 + round(976 * (i + 1) / self.count)] = rgb(MINT)
        elif s.kind == "summary":
            for j, (_, _, a, b, n) in enumerate(self.stats["comparisons"]):
                y = 354 + j * 119
                progress = ease((i / HZ - 0.12 * j) / 0.87)
                out[y : y + 7, 56 : 56 + round(1488 * progress * b / n)] = rgb(TEAL)
                out[y : y + 7, 56 : 56 + round(1488 * progress * a / n)] = rgb("#9DBCB0")
        elif s.kind == "end":
            insert(out, 738, 0, crop(b, 862, 900))
        else:
            additional = s.category.startswith("Egocentric")
            quiet, accent, base = (SUB, TEAL, WHITE) if additional else (MUTED, MINT, DARK)
            xoff = 52
            for j, image in enumerate(self.images):
                three = len(s.views) == 3
                x = xoff + (503 if three else 755) * j
                if key == "erase":
                    center = [(0.516, 0.568, 1.04), (0.50, 0.57, 1.15)][j]
                elif key == "drawer":
                    center = [(0.52, 0.61, 1.19), (0.52, 0.62, 1.21)][j]
                elif key == "tallcap":
                    center = [(0.51, 0.664, 1.37), (0.503, 0.65, 1.35)][j]
                else:
                    center = (0.5, 0.5, 1.0)
                # Preserve 16:9 imagery and fill more of the screen with square views.
                w, h = (490, 368) if three else (741, 484 if image.shape[1] / image.shape[0] < 1.51 else 417)
                insert(out, x, 251 + (484 - h) // 2, crop(image, w, h, *center))
                stripe = rgb(accent if j else quiet)
                out[
                    251 + (484 - h) // 2 + h : 254 + (484 - h) // 2 + h,
                    x : x + round(w * (i + 1) / self.count),
                ] = stripe
            phase = next(p[2] for p in self.case["phase"] if p[0] <= idx <= p[1])
            variable(out, 1547, 828, phase.upper().replace("_", " "), 20, accent, base, right=True)
        return out


def soundtrack(path, sec):
    """A locally composed score with a four-bar motif, plucked keys and warm pads."""
    sr = 44100
    N = round(sec * sr)
    music = np.zeros((N, 2), np.float32)
    rng = np.random.default_rng(1306)

    def note(at, pitch, dur, amp, pan, kind):
        i = round(at * sr)
        j = min(N, i + round(dur * sr))
        if j <= i:
            return
        t = np.arange(j - i) / sr
        h = 2 * math.pi * 440 * 2 ** ((pitch - 69) / 12)
        env = np.exp(-t / dur * 4) * np.minimum(1, t * 170) * np.minimum(1, (dur - t) * 45)
        if kind == "keys":
            tone = env * (
                np.sin(h * t + 0.18 * np.sin(h * 2 * t))
                + 0.2 * np.sin(h * 2.002 * t)
                + 0.05 * np.sin(3 * h * t)
            )
        elif kind == "pad":
            tone = np.sin(np.pi * t / dur) ** 2 * (
                np.sin(h * t) + 0.47 * np.sin(0.998 * h * t) + 0.18 * np.sin(1.002 * h * 2 * t)
            )
        elif kind == "click":
            tone = rng.standard_normal(t.size) * env * 0.26
        elif kind == "beat":
            tone = np.sin(2 * np.pi * (49 * t + 1.66 * (1 - np.exp(-33 * t)))) * env
        else:
            tone = (np.sin(h * t) + 0.12 * np.sin(h * t * 2)) * env
        music[i:j] += tone[:, None] * np.array([1 - pan, 1 + pan]) * amp

    chords = [
        [50, 57, 61, 64, 66],
        [45, 52, 56, 59, 64],
        [47, 54, 57, 61, 66],
        [43, 50, 57, 59, 62],
        [50, 57, 61, 64, 66],
        [49, 56, 59, 64, 68],
        [47, 54, 57, 61, 66],
        [43, 50, 54, 59, 62],
    ]
    for j in range(math.ceil(sec / 4)):
        t = j * 4
        ch = chords[j % 8]
        quiet = t < 4 or 40 <= t < 48 or t > sec - 7
        for i, p in enumerate(ch):
            note(t, p, 4.8, 0.033, (i - 2) * 0.2, "pad")
        for z in [0, 4] if quiet else [0, 3, 4, 7]:
            note(t + z / 2, ch[0] - 12, 1.9, 0.13 if z in [0, 4] else 0.059, 0, "bass")
        motif = ([1, 3, 2, 4, 3, 1, 2, 4], [2, 1, 4, 3, 1, 3, 2, 4], [3, 2, 1, 2, 4, 1, 3, 1])[j // 4 % 3]
        for z, p in enumerate(motif):
            if (z % 3 == 1 and j % 2) or (quiet and z % 2):
                continue
            note(
                t + z / 2 + 0.008 * (z % 2),
                ch[p] + (12 if z in [1, 5, 7] else 0),
                1.65,
                0.094 if z % 2 == 0 else 0.058,
                (-1) ** z * 0.28,
                "keys",
            )
        if not quiet:
            for off in range(4):
                note(t + off, 45, 0.38, 0.157, 0, "beat")
            for h in range(8):
                note(t + 0.25 + h / 2, 40, 0.105, 0.05, 0.38, "click")
    m = round(sr * 0.75)
    music[:m] *= np.linspace(0, 1, m)[:, None]
    music[-4 * m :] *= np.linspace(1, 0, 4 * m)[:, None]
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, sr, 0, "NONE", "NONE"))
        f.writeframes(np.int16(np.tanh(music * 1.55) * 28700).tobytes())


def stamp(n):
    h, rem = divmod(round(1000 * n / HZ), 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def render(args):
    docs, tables, out = args.root / "docs", args.root / "paper/tables", args.out
    out.mkdir(exist_ok=True, parents=True)
    cases = {r["id"]: r for r in json.loads(load(docs / "cases.js").split("=", 1)[1].strip().rstrip(";"))}
    extra = read(args.extra) if args.extra else []
    if extra:
        assert len(set(r["id"] for r in extra)) == len(extra) == 5
    shots, stats = edit(tables, cases, extra)
    total = sum(s.frames for s in shots)
    print(f"{len(shots)} chapters   {total / HZ:.1f} s   {total} frames", flush=True)
    cards, checks, cues = [], [], []
    written = 0
    with tempfile.TemporaryDirectory(prefix="e2r-cut-") as tmp:
        tmp = Path(tmp)
        if not args.preview:
            picture = tmp / "picture.mp4"
            stream = ff.write_frames(
                str(picture),
                (W, H),
                fps=HZ,
                pix_fmt_in="rgb24",
                codec="libx264",
                quality=None,
                output_params=[
                    "-crf",
                    "17",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "3",
                    "-movflags",
                    "+faststart",
                ],
                macro_block_size=1,
            )
            stream.send(None)
        for i, s in enumerate(shots):
            begin = written
            scene = Scene(docs, s, i, cases, stats, extra)
            cards.append(
                dict(
                    title=s.title if s.kind != "end" else "Data and code",
                    kind=s.kind,
                    frame=begin,
                    episode=s.episode,
                    at=round(begin / HZ, 3),
                    speed=s.speed,
                    first_frame=int(scene.indices[0]),
                    last_frame=int(scene.indices[-1]),
                    cameras=s.views if s.kind != "summary" else [],
                )
            )
            if s.kind == "summary":
                cards[-1].update(episode=None, first_frame=None, last_frame=None)
            caption = (
                s.line
                if s.kind == "intro"
                else s.title.rstrip(".") + (" " if s.title.endswith("?") else ". ") + s.line
            )
            cues += [str(i + 1), f"{stamp(begin)} --> {stamp(begin + s.frames - 2)}", caption, ""]
            samples = [round(q * s.frames) for q in (0.17, 0.5, 0.80)]
            for j in samples if args.preview else range(s.frames):
                frame = scene.frame(j)
                if not args.preview:
                    fade = min(
                        1.0, (j + 1) / 15 if i == 0 else 1, (s.frames - j) / 30 if i == len(shots) - 1 else 1
                    )
                    if fade < 1:
                        frame = cv.convertScaleAbs(frame, alpha=fade)
                    stream.send(frame)
                if args.preview and j in samples:
                    cv.imwrite(str(out / f"{i:02d}-{samples.index(j)}.jpg"), frame[:, :, ::-1], [1, 96])
            scene.close()
            written += s.frames
            print(f"{i + 1:2}   {begin / HZ:5.1f} s   {s.title}", flush=True)
        if args.preview:
            return
        stream.close()
        music = tmp / "theme.wav"
        soundtrack(music, total / HZ)
        film = out / "film.mp4"
        metadata = tmp / "chapters.ffmeta"
        sections = [";FFMETADATA1"]
        for j, c in enumerate(cards):
            first, end = c["frame"], cards[j + 1]["frame"] if j + 1 < len(cards) else total
            chapter_title = c["title"]
            sections.extend(
                ["[CHAPTER]", f"TIMEBASE=1/{HZ}", f"START={first}", f"END={end}", "title=" + chapter_title]
            )
        metadata.write_text("\n".join(sections) + "\n", encoding="utf8")
        subprocess.run(
            [
                ff.get_ffmpeg_exe(),
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(picture),
                "-i",
                str(music),
                "-f",
                "ffmetadata",
                "-i",
                str(metadata),
                "-map_chapters",
                "2",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-metadata",
                "artist=" + AUTHOR,
                "-metadata",
                "title=" + TITLE,
                "-metadata",
                "comment=" + INSTITUTE,
                "-movflags",
                "+faststart",
                str(film),
            ],
            check=True,
        )
        save(out / "film_chapters.json", cards)
        (out / "film.vtt").write_text("WEBVTT\n\n" + "\n".join(cues), encoding="utf8")
        cap = capture(film)
        assert cap.get(3) == W and cap.get(4) == H and cap.get(5) == HZ
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % HZ == HZ // 2:
                checks.append(round(float(frame.std()), 2))
            n += 1
        cap.release()
        assert written == total == n and min(checks) > 5
        digest = hashlib.sha256(film.read_bytes()).hexdigest()
        save(
            out / "film_check.json",
            dict(
                sha256=digest,
                duration_s=n / HZ,
                decoded=n,
                fps=HZ,
                width=W,
                height=H,
                chapters=len(shots),
                extra_ids=[r["id"] for r in extra],
                sampled_frame_std_min=min(checks),
                measurements={k: v for k, v in stats.items() if k != "signals"},
            ),
        )
        print("Verified", n, "frames", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("E2R_BUILD", HERE.parents[2])),
        help="Release folder containing docs and paper/tables",
    )
    parser.add_argument("--extra", type=Path, default=HERE / "additional.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    render(parser.parse_args())
