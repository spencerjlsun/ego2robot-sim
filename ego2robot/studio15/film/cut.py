"""Ego2Robot short film. Render from public clocks, synchronized views, and measured contacts."""

from pathlib import Path
from functools import lru_cache
import argparse
import csv
import hashlib
import json
import math
import subprocess
import wave

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, HZ = 1920, 1080, 30
CV_THREADS = [cv.CAP_PROP_N_THREADS, 1] if hasattr(cv, "CAP_PROP_N_THREADS") else []
cv.setNumThreads(1)
INK, DARK, WHITE, MINT = "#0D2828", "#0D2223", "#F7F7F1", "#93F0C9"
TEAL, AMBER, ORANGE = "#007664", "#FFC783", "#D75B31"
MUTED, SUB, FAINT = "#AFCDC3", "#48635E", "#31504D"
HERE = Path(__file__).resolve().parent
AUTHORS = ("Jianli Sun", "Yonglin Tian")
BYLINE = " and ".join(AUTHORS)
INSTITUTE = "Institute of Automation, Chinese Academy of Science"
TITLE = "Ego2Robot: Generating Object-Centric Robot Demonstrations from Egocentric Videos with Astra"
SUBTITLE_LINES = (
    "Generating Object-Centric",
    "Robot Demonstrations",
    "from Egocentric Videos",
    "with Astra",
)
assert "Ego2Robot: " + " ".join(SUBTITLE_LINES) == TITLE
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
        quiet = t < 4 or 36 <= t < 40 or 60 <= t < 68 or t > sec - 7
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


from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass
class Shot:
    sec: int
    kind: str
    k: str
    title: str
    text: str
    start: int = 0
    speed: float = 1.0
    robot: str = ""

    @property
    def frames(self):
        return self.sec * HZ


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


class Study:
    def __init__(self, root):
        self.root = root
        self.docs = d = root / "docs"
        t = root / "paper/tables"
        self.cases = c = {
            x["id"]: x for x in json.loads(load(d / "cases.js").split("=", 1)[1].strip().rstrip(";"))
        }
        self.signals = rows(t / "hand/signals.csv")
        visual = read(t / "scale/visual.json")["total"]
        shift = next(
            v for v in read(t / "robust/stress_summary.json")["comparison"] if v["metric"] == "strict"
        )
        stat = read(t / "hand/summary.json")
        motion = read(t / "transfer/hand_motion.json")
        transfer = read(t / "transfer/bottles.json")["cases"]
        inference = {v["method"]: v for v in read(t / "inference/summary.json")["policies"]}
        self.meters = read(t / "control/legacy_mobile.json")
        self.mobile = {
            k: np.genfromtxt(t / "control" / ("legacy_mobile_" + name + ".csv"), delimiter=",", names=True)
            for k, name in [("nav", "route"), ("pick", "pickup")]
        }
        self.passed = stat["tripod"]["strict_pass"]
        self.n = stat["tripod"]["trials"]
        self.count = len(c)
        self.frames = sum(v["n"] for v in c.values())
        assert self.count == 64 and self.frames == 23056
        assert stat["no_preload"]["lifted"] == 0 and self.passed == self.n == 10
        direct, planned = [
            sum(motion[arm + "_allegro_" + method]["passed"] for arm in ("dexterous", "iiwa"))
            for method in ("direct", "tripod")
        ]
        self.comparisons = [
            [
                "Median image error",
                f"{visual['visible']:,} visible pairs",
                f"{visual['fixed_pct']:.2f}%",
                f"{visual['median_pct']:.2f}%",
            ],
            [
                "Allegro motion",
                "Fit a three-finger grasp",
                f"{direct} / {self.count * 2}",
                f"{planned} / {self.count * 2}",
            ],
            [
                "Astra Max",
                "Local image fitting",
                f"{inference['max']['strict']} / {inference['max']['n']}",
                f"{inference['local']['strict']} / {inference['local']['n']}",
            ],
            [
                "Shifted objects",
                "Known pickup offset",
                f"{shift['fixed']} / {shift['draws']}",
                f"{shift['shifted']} / {shift['draws']}",
            ],
        ]
        self.shots = [
            Shot(4, "intro", "fruit", TITLE, TITLE, 34),
            Shot(
                6,
                "method",
                "hoyer_reorient-03060",
                "One video, one robot program",
                "Astra Max reads the event. We fit the objects and simulate contact in MuJoCo.",
                45,
                1.2,
            ),
            Shot(
                7,
                "tray",
                "hoyer_tray-03690",
                "Two hands, one rigid tray",
                "Both wrists follow the same rotation to keep the tray level.",
                19,
            ),
            Shot(
                6,
                "pack",
                "hoyer_pick-03810",
                "Release the tube before the sponge",
                "The tube lands first. The sponge follows on its edge.",
                43,
                1.5,
            ),
            Shot(
                6,
                "cap",
                "redcap",
                "Regrasp before the next turn",
                "One hand holds the bottle while the other releases, resets and twists again.",
                77,
                1.5,
            ),
            Shot(
                6,
                "drawer",
                "drawer",
                "Follow the rail, then stow the block",
                "The robot releases the handle before reaching for the block.",
                34,
                1.5,
            ),
            Shot(
                6,
                "board",
                "erase",
                "Control pressure through a wipe",
                "The eraser slides 103 mm across the board. Simulated normal force peaks at 3.62 N.",
                49,
            ),
            Shot(
                5,
                "polish",
                "polish",
                "Guide a tool inside a bore",
                "Industrial footage supplies the tool axis and contact sequence.",
                491,
                1.5,
            ),
            Shot(
                4,
                "kitchen",
                "eggs",
                "Recover a stirring motion",
                "A YouCook2 demonstration drives a whisk through 144 simulated particles.",
                184,
                1.15,
            ),
            Shot(
                5,
                "nav",
                "nav",
                "Navigate around a coffee table",
                f"The TurtleBot3 follows a {self.meters['navigation']['path_m']:.2f} m route from Project Aria.",
                215,
                3,
            ),
            Shot(
                8,
                "pick",
                "pick",
                "Move between tables and collect glasses",
                "A Ridgeback carries a Panda arm and a tray. Three pickup events map to three placements.",
                112,
                2,
            ),
            Shot(
                5,
                "swap",
                "hoyer_reorient-03060",
                "Change arms, keep the goal",
                f"Moving the iiwa base back 200 mm raised strict passes from {transfer[1]['task_and_motion']} to {transfer[-1]['task_and_motion']} of {transfer[1]['n']} bottle trials.",
                108,
            ),
            Shot(
                6,
                "hand",
                "block-27082",
                "Lift a block over the rim",
                "A tripod grasp carries the studded block into a bowl.",
                27,
                1,
                "iiwa",
            ),
            Shot(
                6,
                "hand",
                "dice-15494",
                "Select the large green die",
                "The hand clears nearby toys and releases the die onto the yellow plate.",
                28,
                1,
                "panda",
            ),
            Shot(
                6,
                "hand",
                "stapler-8135",
                "Align the stapler with the tray",
                "The wrist turns the stapler parallel to the long edge.",
                26,
                1,
                "panda",
            ),
            Shot(
                6,
                "hand",
                "tape_measure-15517",
                "Clear the lid of the case",
                "The tape measure turns to fit in the open compartment.",
                29,
                1,
                "panda",
            ),
            Shot(
                7,
                "hand",
                "suz_011",
                "Stand the bottle upright",
                "The thumb opposes two fingers as the hand turns the bottle onto its base.",
                26,
                1,
                "iiwa",
            ),
            Shot(
                5,
                "compare",
                "dice-15494",
                "Why finger pressure matters",
                "Without preload the die stays on the table. With preload the hand lifts it and reaches the plate.",
                27,
                1,
                "panda",
            ),
            Shot(
                6,
                "results",
                "",
                "What changed in the replay?",
                f"Image error fell from {visual['fixed_pct']:.2f}% to {visual['median_pct']:.2f}%. Replanning for known offsets passed {shift['shifted']} of {shift['draws']} paired trials.",
            ),
            Shot(
                4,
                "end",
                "hoyer_tray-03300",
                "Data and code",
                f"{BYLINE}\n{INSTITUTE}",
                91,
            ),
        ]
        assert sum(x.sec for x in self.shots) == 114


def streams(d, s):
    root = d / "media" / s.k
    if s.kind == "results":
        return {}
    if s.kind in ("nav", "pick"):
        return {v: d / "v6" / (s.k + "-" + v + ".mp4") for v in ("human", "ego", "wide")}
    if s.kind == "hand":
        base = d / "hand"
        stem = s.robot + "_" + s.k
        return {
            "human": root / "human.mp4",
            "hand_ego": base / (stem + "_ego.mp4"),
            "hand_wide": base / (stem + "_wide.mp4"),
            "contact": base / (stem + ".mp4"),
        }
    if s.kind == "compare":
        return {
            view: d / "hand" / (s.robot + "_" + s.k + suffix + ".mp4")
            for view, suffix in [("no_preload", "_no_preload"), ("tripod", "")]
        }
    if s.kind == "kitchen":
        views = ("ego", "wide")
    elif s.kind in ("cap", "polish", "pack", "drawer", "board"):
        views = ("human", "ego")
    elif s.kind == "swap":
        views = ("wide", "iiwa")
    elif s.kind == "end":
        views = ("wide",)
    else:
        views = ("human", "ego", "wide")
    return {v: root / (v + ".mp4") for v in views}


def mapped(s, hz):
    if s.kind == "pick":
        return np.r_[
            np.arange(131, 191),
            np.arange(271, 316),
            np.arange(387, 462),
            np.arange(573, 618),
            np.arange(674, 689),
        ]
    return s.start + np.floor(np.arange(s.frames) * hz * s.speed / HZ).astype(int)


class Source:
    def __init__(self, path, expected, hz):
        self.v = capture(path)
        self.n = int(self.v.get(7))
        assert self.n == expected and abs(self.v.get(5) - hz) < 0.01, (path, self.n, expected)
        self.at = -1

    def __call__(self, i):
        if self.at != i:
            if i - self.at > 7 or i < self.at:
                self.v.set(1, int(i))
            else:
                for _ in range(self.at + 1, i):
                    assert self.v.grab()
            ok, value = self.v.read()
            assert ok, i
            self.img = cv.cvtColor(value, cv.COLOR_BGR2RGB)
            self.at = i
        return self.img


def wordmark(im, x, y, size):
    parts = [("Ego", INK), ("2", TEAL), ("Robot:", INK)]
    while sum(font(size, "bold").getlength(s) for s, _ in parts) > 813:
        size -= 1
    for s, col in parts:
        text(im, x, y, s, size, col, "bold")
        x += round(font(size, "bold").getlength(s))


def heading(scene):
    s = scene.s
    ink, accent, quiet, base = scene.tone
    im = Image.new("RGB", (W, H), base)
    d = ImageDraw.Draw(im)
    if s.kind in ("intro", "end"):
        text(
            im,
            69,
            68,
            "VIDEO TO ROBOTICS" if s.kind == "intro" else "TRAJECTORIES   /   VIDEO   /   CODE",
            26,
            TEAL,
            "mono",
        )
        opening = s.kind == "intro"
        wordmark(im, 60, 168 if opening else 142, 144 if opening else 122)
        size, y, leading = (66, 344, 79) if opening else (56, 287, 66)
        while any(font(size, "serif").getlength(line) > 798 for line in SUBTITLE_LINES):
            size -= 1
        for j, line in enumerate(SUBTITLE_LINES):
            color = TEAL if j == len(SUBTITLE_LINES) - 1 else INK
            text(im, 69, y + j * leading, line, size, color, "serif")
        if not opening:
            summary = f"{scene.study.count} robot trajectories   ·   {scene.study.frames:,} frames"
            text(im, 69, 595, summary, 43, INK, "medium", width=798)
        text(im, 69, 762, "   ·   ".join(AUTHORS), 47, INK, "medium", width=798)
        text(im, 69, 843, INSTITUTE, 32, SUB, width=798)
        text(im, 69, 976, PROJECT, 30, TEAL, "mono")
        return im
    group = {
        "method": "METHOD",
        "tray": "BIMANUAL MANIPULATION",
        "pack": "BIMANUAL MANIPULATION",
        "cap": "REGRASP",
        "drawer": "ARTICULATED OBJECT",
        "board": "TOOL CONTACT",
        "polish": "INDUSTRIAL VIDEO",
        "kitchen": "INTERNET VIDEO",
        "nav": "MOBILE NAVIGATION",
        "pick": "MOBILE MANIPULATION",
        "swap": "CROSS-ROBOT TRANSFER",
        "hand": "DEXTEROUS TRANSFER",
        "compare": "CONTACT CONTROL",
        "results": "EVALUATION",
    }[s.kind]
    badge = {
        "method": "ASTRA MAX  /  MUJOCO",
        "tray": "DUAL PANDA",
        "pack": "DUAL PANDA",
        "cap": "DUAL PANDA",
        "drawer": "FRANKA PANDA",
        "board": "FRANKA PANDA",
        "polish": "FRANKA PANDA",
        "kitchen": "YOUCOOK2",
        "nav": "PROJECT ARIA  /  TURTLEBOT3",
        "pick": "RIDGEBACK + PANDA",
        "swap": "PANDA  /  KUKA IIWA 14",
        "hand": ("PANDA" if s.robot == "panda" else "KUKA IIWA 14") + " + ALLEGRO",
        "compare": "PANDA + ALLEGRO",
        "results": "64 TRAJECTORIES",
    }[s.kind]
    if s.speed != 1:
        badge += f"    /    {s.speed:g}×"
    text(im, 62, 41, "EGO2ROBOT    /    " + group, 26, accent, "mono")
    text(im, 1858, 41, badge, 26, quiet, "mono", True)
    text(im, 58, 100, s.title, 75, ink, "serif", width=1806)

    def tag(x, y, t):
        text(im, x, y, t, 24, quiet, "mono")

    if s.kind == "method":
        for j, (name, verb, cap) in enumerate(
            [
                ("01   HUMAN VIDEO", "Read the goal", "Astra Max identifies the action."),
                ("02   SOURCE VIEW", "Fit the interaction", "Reuse the photographed table."),
                ("03   WORKCELL", "Check the motion", "Test contact in MuJoCo."),
            ]
        ):
            x = 62 + j * 606
            tag(x, 247, name)
            text(im, x, 782, verb, 43, ink, "medium")
            text(im, x, 856, cap, 30, quiet, width=570)
        tag(62, 987, "OUTPUT    /    IMAGES   +   JOINTS   +   OBJECT POSES   +   CONTACT FORCES")
    elif s.kind in ("hand", "tray", "nav", "pick"):
        tag(62, 212, "HUMAN VIDEO")
        if s.kind not in ("pick", "nav"):
            tag(62, 592, "ROBOT   /   SOURCE VIEW")
        if s.kind == "tray":
            tag(
                669,
                212,
                "WORKCELL"
                if s.kind == "tray"
                else "ROBOT   /   OVERHEAD"
                if s.kind == "nav"
                else "MOBILE PLATFORM",
            )
        if s.kind == "hand":
            tag(62, 982, "CONTACT FORCE  /  N")
            for j, t in enumerate(["INDEX", "MIDDLE", "THUMB"]):
                x = 551 + j * 447
                tag(x, 982, t)
                d.rectangle((x + 108, 992, x + 310, 1004), fill="#365350")
        elif s.kind == "tray":
            tag(62, 982, "MIN. PAD FORCE  /  N")
            for j, t in enumerate(["LEFT", "RIGHT"]):
                x = 552 + j * 668
                tag(x, 982, t)
                d.rectangle((x + 112, 992, x + 436, 1004), fill="#365350")
        else:
            text(im, 62, 977, "Route length" if s.kind == "nav" else "Glasses on tray", 33, ink, "medium")
            if s.kind == "nav":
                text(
                    im,
                    1858,
                    978,
                    f"{scene.study.meters['navigation']['path_m']:.2f} m",
                    33,
                    accent,
                    "mono",
                    True,
                )
    elif s.kind == "board":
        tag(62, 230, "HUMAN VIDEO")
        tag(710, 230, "ROBOT   /   SOURCE VIEW")
        tag(1374, 230, "NORMAL FORCE   /   N")
        for force in (0, 2, 4):
            y = 716 - 63 * force
            d.line((1421, y, 1857, y), "#B8C9C5", 2)
            text(im, 1373, y - 10, str(force), 24, SUB, "mono")
        text(im, 1373, 785, "103 mm stroke", 38, INK, "medium")
        text(im, 62, 953, s.text, 36, ink, width=1776)
    elif s.kind == "results":
        for x, t in [(62, "MEASURE"), (663, "COMPARISON"), (1212, "BASELINE"), (1602, "RESULT")]:
            tag(x, 246, t)
        for j, (key, scope, before, after) in enumerate(scene.study.comparisons):
            y = 316 + 145 * j
            d.line((62, y - 21, W - 62, y - 21), "#A3B8B5", 2)
            text(im, 62, y + 18, key, 43, INK, "medium")
            text(im, 663, y + 23, scope, 36, SUB, width=489)
            text(im, 1212, y + 16, before, 43, SUB, "medium")
            text(im, 1602, y + 16, after, 46, TEAL, "bold")
        text(
            im,
            62,
            949,
            "Image error is a fraction of the frame diagonal. Counts show passing trials.",
            34,
            SUB,
        )
    else:
        left, right = {
            "kitchen": ("SIMULATED WHISK   /   DETAIL", "WORKCELL"),
            "compare": ("NO PRELOAD", "THREE-FINGER PRELOAD"),
            "swap": ("PANDA", "KUKA IIWA   /   200 mm SETBACK"),
        }.get(s.kind, ("HUMAN VIDEO", "ROBOT   /   SOURCE VIEW"))
        tag(62, 225, left)
        tag(974, 225, right)
        if s.kind == "compare":
            text(im, 62, 933, "0 of 10 successful lifts", 39, quiet, "medium")
            text(im, 974, 933, "10 of 10 successful lifts", 39, accent, "medium")
        elif s.kind == "pack":
            tag(62, 962, "SPONGE   /   LEFT HAND")
            tag(974, 962, "TUBE   /   RIGHT HAND")
        else:
            text(im, 62, 957, s.text, 35, ink, width=1790)
    return im


class Scene:
    def __init__(self, study, s):
        self.study, self.s = study, s
        self.paths = streams(study.docs, s)
        if s.kind in ("nav", "pick"):
            self.n, self.hz = len(study.mobile[s.kind]), 15
        elif s.kind == "results":
            self.n, self.hz = s.frames, HZ
        else:
            case = study.cases[s.k]
            self.n, self.hz = case["n"], case["hz"]
        self.t = mapped(s, self.hz)
        assert len(self.t) == s.frames and 0 <= self.t[0] < self.t[-1] < self.n
        self.light = s.kind in ("intro", "end", "method", "board", "swap", "drawer", "kitchen", "results")
        self.tone = (INK, TEAL, SUB, WHITE) if self.light else (WHITE, MINT, MUTED, DARK)
        self.sources = {k: Source(v, self.n, self.hz) for k, v in self.paths.items()}
        self.base = np.array(heading(self))
        if s.kind in ("pack", "tray", "method", "board"):
            self.z = dict(np.load(study.docs / "data" / (s.k + ".npz")))
        if s.kind == "hand":
            self.trace = [r for r in study.signals if r["robot"] == s.robot and r["id"] == s.k]
            assert [int(r["frame_idx"]) for r in self.trace] == list(range(self.n))
            self.forces = np.array(
                [[float(r[k + "_N"]) for k in ["index", "middle", "thumb"]] for r in self.trace]
            )
            assert self.forces.max() < 3

    def close(self):
        for reader in self.sources.values():
            reader.v.release()

    def panels(self, i):
        s = self.s
        t = int(self.t[i])
        if s.kind == "results":
            return []
        if s.kind in ("intro", "end"):
            if s.kind == "end":
                return [("wide", 921, 0, 999, H, 0.53, 0.53, 1.0)]
            view = "human" if i < 39 else "ego" if i < 84 else "wide"
            x, y, z = {"human": (0.49, 0.57, 1.2), "ego": (0.49, 0.56, 1.14), "wide": (0.52, 0.5, 1.0)}[
                view
            ]
            return [(view, 921, 0, 999, H, x, y, z)]
        if s.kind == "method":
            return [
                (name, 62 + j * 606, 302, 584, 431, 0.51, 0.51, 1.0)
                for j, name in enumerate(["human", "ego", "wide"])
            ]
        if s.kind in ("hand", "tray", "nav", "pick"):
            dex = s.kind == "hand"
            # Three source windows share the same robot-clock frame index.
            hero = "wide"
            if dex:
                hero = "hand_wide" if 80 <= t < (154 if s.k == "suz_011" else 139) else "contact"
            elif s.kind == "pick" and (387 <= t <= 461 or 573 <= t <= 617):
                hero = "ego"
            elif s.kind == "nav" and t < 294:
                hero = "ego"
            secondary = "hand_ego" if dex else ("wide" if hero == "ego" else "ego")
            return [
                ("human", 62, 252, 576, 324, 0.5, 0.5, 1.0),
                (secondary, 62, 629, 576, 324, 0.5, 0.5, 1.0),
                (hero, 669, 252, 1189, 669, 0.5, 0.5, 1.0),
            ]
        if s.kind == "board":
            return [
                ("human", 62, 278, 625, 625, 0.515, 0.594, 1.3),
                ("ego", 710, 278, 625, 625, 0.468, 0.64, 1.84),
            ]
        left, right = list(self.paths)
        height = 634
        a, b = (0.5, 0.5, 1.0), (0.5, 0.5, 1.0)
        if s.kind == "cap":
            a, b = (0.514, 0.789, 1.81), (0.50, 0.701, 1.69)
        if s.kind == "drawer":
            a, b = (0.51, 0.64, 1.28), (0.506, 0.605, 1.25)
        if s.kind == "kitchen":
            a, b = (0.516, 0.517, 1.15), (0.55, 0.53, 1.04)
        if s.kind == "pack":
            a, b = (0.525, 0.50, 1.03), (0.514, 0.509, 1.02)
        if s.kind == "compare":
            height = 504
        top = 270 + (634 - height) // 2
        return [(left, 62, top, 884, height, *a), (right, 974, top, 884, height, *b)]

    def frame(self, i):
        out = self.base.copy()
        s = self.s
        t = int(self.t[i])
        ink, accent, quiet, base = self.tone
        panels = self.panels(i)
        for key, x, y, w, h, *region in panels:
            image = self.sources[key](t)
            buf = crop(image, w, h, *region)
            if s.kind == "method" and key == "ego":
                path = self.z["eef_uv_px"][s.start : t + 1, 0].copy()
                ih, iw = image.shape[:2]
                ratio = min(iw / w, ih / h)
                cw, ch = round(w * ratio), round(h * ratio)
                off = np.array(
                    [
                        max(0, min(iw - cw, round(0.51 * iw - cw / 2))),
                        max(0, min(ih - ch, round(0.51 * ih - ch / 2))),
                    ]
                )
                pts = np.rint((path - off) * np.array([w / cw, h / ch])).astype("int32")
                for col, size in ((INK, 8), (AMBER, 4)):
                    cv.polylines(buf, [pts], False, rgb(col), size, cv.LINE_AA)
                for col, size in ((INK, 11), (AMBER, 8)):
                    cv.circle(buf, pts[-1], size, rgb(col), -1, cv.LINE_AA)
            insert(out, x, y, buf)
        if s.kind in ("intro", "end"):
            out[690:695, 70:868] = rgb("#CBDBD5")
            out[690:695, 70 : 70 + round(798 * (i + 1) / s.frames)] = rgb(TEAL)
            if s.kind == "intro":
                word = {
                    "human": "HUMAN VIDEO",
                    "ego": "ROBOT   /   SOURCE VIEW",
                    "wide": "ROBOT   /   WORKCELL",
                }[panels[0][0]]
                variable(out, 1854, 979, word, 26, DARK, WHITE, right=True)
        elif s.kind in ("hand", "tray", "nav", "pick"):
            view = panels[-1][0]
            if s.kind == "hand":
                variable(
                    out,
                    669,
                    210,
                    "ALLEGRO   /   " + ("CONTACT DETAIL" if view == "contact" else "WORKCELL"),
                    24,
                    quiet,
                    base,
                )
                variable(out, 1859, 210, self.trace[t]["phase"].upper(), 24, accent, base, right=True)
                for j, f in enumerate(self.forces[t]):
                    col = AMBER if j == 2 else MINT
                    x = 659 + j * 447
                    out[992:1005, x : x + round(203 * f / 3)] = rgb(col)
                    variable(out, x + 300, 977, f"{f:.2f}", 29, col, base, right=True)
            elif s.kind == "tray":
                for j, f in enumerate(self.z["pad_normals_N"][t].min(axis=-1)):
                    x = 664 + j * 668
                    col = MINT if j == 0 else AMBER
                    out[992:1005, x : x + round(325 * f / 22.0)] = rgb(col)
                    variable(out, x + 468, 977, f"{f:.2f}", 29, col, base, right=True)
            elif s.kind in ("nav", "pick"):
                bot = "OVERHEAD" if s.kind == "nav" else "MOBILE PLATFORM"
                first = "SCENE VIEW" if s.kind == "nav" else "ROBOT CAMERA"
                variable(out, 669, 210, bot if view == "wide" else first, 24, quiet, base)
                variable(out, 62, 592, first if view == "wide" else bot, 24, quiet, base)
                arr = self.study.mobile[s.kind]
                if s.kind == "nav":
                    out[994:1000, 334:1651] = rgb(FAINT)
                    at = 334 + round(1317 * t / len(arr))
                    out[994:1000, 334:at] = rgb(MINT)
                    cv.circle(out, (at, 997), 9, rgb(WHITE), -1, cv.LINE_AA)
                else:
                    loaded = int(arr["cups_on_tray"][t])
                    for j in range(3):
                        cv.circle(
                            out, (385 + j * 69, 995), 18, rgb(MINT if j < loaded else FAINT), -1, cv.LINE_AA
                        )
                    variable(
                        out,
                        1858,
                        974,
                        f"BASE SPEED    {arr['speed_m_s'][t]:.2f} m/s",
                        31,
                        MINT,
                        base,
                        right=True,
                    )
        elif s.kind == "pack":
            for j, x in enumerate((931, 1843)):
                status = "GRIPPING" if self.z["bilateral_contact"][t, j] else "UNLOADED"
                variable(out, x, 953, status, 32, MINT if status == "GRIPPING" else MUTED, base, right=True)
        elif s.kind == "board":
            f = self.z["board_normal_N"]
            assert round(float(f.max()), 2) == 3.62
            variable(out, 1371, 313, f"{f[t]:.2f}", 82, TEAL, WHITE, "medium")
            pt = np.column_stack(
                (1422 + 433 * np.arange(i + 1) / (s.frames - 1), 716 - 63 * f[self.t[: i + 1]])
            )
            pts = np.rint(pt).astype("int32")
            cv.polylines(out, [pts], False, rgb(TEAL), 5, cv.LINE_AA)
            cv.circle(out, pts[-1], 9, rgb(ORANGE), -1, cv.LINE_AA)
        elif s.kind == "results":
            for j in range(4):
                y = 350 + j * 145
                x = 1437 + round(ease((i / HZ - 0.08 * j) * 1.8) * 98)
                cv.line(out, (1424, y), (x, y), rgb(TEAL), 3, cv.LINE_AA)
                cv.polylines(
                    out,
                    [np.int32([[x - 14, y - 10], [x, y], [x - 14, y + 10]])],
                    False,
                    rgb(TEAL),
                    3,
                    cv.LINE_AA,
                )
        if s.kind not in ("intro", "end"):
            out[1067:, 0 : round(W * (i + 1) / s.frames)] = rgb(accent)
        return out


def chapter_file(out, j):
    return out / "chapters" / f"{j:02}.mp4"


def render(job):
    study, out, j, preview = job
    shot = study.shots[j]
    scene = Scene(study, shot)
    if preview:
        for i in (0.09, 0.37, 0.56, 0.8, 0.97):
            frame = scene.frame(round(i * shot.frames))
            cv.imwrite(str(out / f"{j:02}-{i:.2f}.jpg"), frame[:, :, ::-1])
        scene.close()
        return
    filename = chapter_file(out, j)
    stream = ff.write_frames(
        str(filename),
        (W, H),
        fps=HZ,
        pix_fmt_in="rgb24",
        codec="libx264",
        quality=None,
        output_params=[
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-threads",
            "2",
            "-video_track_timescale",
            "30000",
        ],
        macro_block_size=1,
    )
    stream.send(None)
    for i in range(shot.frames):
        frame = scene.frame(i)
        fade = min(1.0, (i + 1) / 9 if j == 0 else 1, (shot.frames - i) / 21 if shot.kind == "end" else 1)
        if fade < 1:
            frame = cv.convertScaleAbs(frame, alpha=fade)
        stream.send(frame)
    stream.close()
    scene.close()
    c = capture(filename)
    assert int(c.get(7)) == shot.frames
    c.release()
    print(f"{j:02} {shot.title}", flush=True)


def merge(study, out):
    chapters = []
    cues = ["WEBVTT", ""]
    idx = 0
    meta = [";FFMETADATA1"]
    refs = []
    for j, shot in enumerate(study.shots):
        start = idx
        idx += shot.frames
        kind = shot.kind
        refs.append("file '" + chapter_file(out, j).name + "'")
        hz = 15 if kind in ("nav", "pick") else study.cases[shot.k]["hz"] if shot.k else HZ
        t = mapped(shot, hz)
        paths = streams(study.docs, shot)
        entry = dict(
            title=shot.title,
            kind=kind,
            frame=start,
            episode=shot.k or None,
            at=start / HZ,
            duration=shot.sec,
            first_frame=int(t[0]) if paths else None,
            last_frame=int(t[-1]) if paths else None,
            speed=shot.speed,
            cameras=list(paths),
            media={k: str(v.relative_to(study.docs)) for k, v in paths.items()},
        )
        if shot.robot:
            entry["arm"] = shot.robot
        if kind == "pick":
            entry["ranges"] = [
                [int(seg[0]), int(seg[-1])] for seg in np.split(t, np.flatnonzero(np.diff(t) > 1) + 1)
            ]
        chapters.append(entry)
        cues.extend([str(j + 1), f"{stamp(start)} --> {stamp(idx - 1)}", shot.text, ""])
        meta.extend(
            ["[CHAPTER]", f"TIMEBASE=1/{HZ}", f"START={start}", f"END={idx}", "title=" + shot.title]
        )
    (out / "film.vtt").write_text("\n".join(cues))
    save(out / "film_chapters.json", chapters)
    concat = out / "chapters/shots.txt"
    concat.write_text("\n".join(refs) + "\n")
    metadata = out / "chapters/chapters.ffmeta"
    metadata.write_text("\n".join(meta) + "\n")
    sound = out / "chapters/theme.wav"
    soundtrack(sound, idx / HZ)
    dest = out / "film.mp4"
    subprocess.run(
        [
            ff.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(concat),
            "-i",
            str(sound),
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
            "artist=" + BYLINE,
            "-metadata",
            "title=" + TITLE,
            "-metadata",
            "comment=" + INSTITUTE,
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )
    c = capture(dest)
    assert (int(c.get(7)), int(c.get(3)), int(c.get(4))) == (idx, W, H)
    assert abs(c.get(5) - HZ) < 0.01
    c.release()
    save(
        out / "film_check.json",
        dict(
            title=TITLE,
            authors=list(AUTHORS),
            affiliation=INSTITUTE,
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            duration_s=idx / HZ,
            decoded=idx,
            fps=HZ,
            width=W,
            height=H,
            chapters=len(chapters),
            extra_ids=[s.k for s in study.shots if s.kind == "hand"],
            measurements=dict(
                trajectories=study.count,
                frames=study.frames,
                comparisons=study.comparisons,
                tripod_strict=study.passed,
                tripod_trials=study.n,
            ),
        ),
    )
    print(f"Assembled {idx} frames in {idx / HZ:.1f} seconds of video", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parents[2])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chapters", type=int, nargs="+")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--assemble", action="store_true")
    args = p.parse_args()
    study = Study(args.root)
    (args.out / "chapters").mkdir(parents=True, exist_ok=True)
    if not args.assemble:
        ids = args.chapters or range(len(study.shots))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(render, [(study, args.out, j, args.preview) for j in ids]))
    if not args.preview and not args.chapters:
        merge(study, args.out)


if __name__ == "__main__":
    main()
