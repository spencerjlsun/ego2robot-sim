"""Frame agreement. Source-only guides disambiguate similar colored objects.
No guide or source label uses the robot coordinates."""

import os, sys, time, json, csv, hashlib
from pathlib import Path
import cv2 as cv, numpy as np

R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "studio13"), str(R / "studio12/scale")]
from programs import keys, get_frames
from visual import table, describe

T = R / "lab14/tables/scale"
OLD = Path(os.getenv("E2R_OLD", R.parents[1] / "outputs/Ego2Robot_Study13/paper/tables")) / "scale"
VIDEO = Path(os.getenv("E2R_INPUT", R / "lab13/videos"))


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")


guide = [
    [
        (144, 72),
        (144, 72),
        (143, 72),
        (142, 72),
        (142, 72),
        (141, 72),
        (139, 69),
        (131, 65),
        (118, 64),
        (108, 75),
        (104, 85),
        (108, 89),
        (110, 92),
        (111, 92),
        (111, 92),
        (111, 92),
        (111, 92),
    ],
    [
        (122, 75),
        (122, 75),
        (122, 75),
        (121, 74),
        (121, 74),
        (121, 74),
        (122, 74),
        (122, 74),
        (122, 74),
        (122, 70),
        (118, 62),
        (114, 51),
        (111, 49),
        (111, 55),
        (111, 57),
        (110, 55),
        (108, 55),
    ],
    [
        (111, 92),
        (111, 92),
        (109, 80),
        (107, 70),
        (110, 69),
        (111, 66),
        (113, 65),
        (115, 64),
        (115, 63),
        (117, 55),
        (129, 36),
        (136, 42),
        (137, 46),
        (136, 50),
        (134, 54),
        (132, 58),
        (136, 69),
    ],
    [
        (128, 73),
        (124, 65),
        (117, 53),
        (118, 54),
        (121, 55),
        (125, 55),
        (128, 55),
        (132, 54),
        (132, 54),
        (115, 32),
        (112, 40),
        (111, 43),
        (110, 46),
        (101, 47),
        (95, 48),
        (101, 65),
        (101, 65),
    ],
    [
        (100, 39),
        (100, 40),
        (100, 40),
        (100, 40),
        (101, 40),
        (101, 40),
        (102, 40),
        (95, 25),
        (99, 19),
        (119, 32),
        (128, 45),
        (130, 46),
        (130, 46),
        (131, 46),
        (130, 46),
        (129, 46),
        (127, 46),
    ],
]


def color(img, i):
    h, s, v = cv.split(cv.cvtColor(img, cv.COLOR_BGR2HSV))
    if i == 0:
        b = (s < 74) & (v < 165) & (v > 42) & (h > 91)
    if i == 1:
        b = (h > 32) & (h < 67) & (s > 90) & (v > 30)
    if i == 2:
        b = v < 75
    if i == 3:
        b = (v < 84) | ((h >= 14) & (h < 27) & (s > 144) & (v < 220))
    if i == 4:
        b = (h >= 63) & (h <= 92) & (s > 130) & (v > 39)
    a = cv.morphologyEx(np.uint8(b), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv.morphologyEx(a, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def candidates(img, i, xy=None):
    h, w = img.shape[:2]
    a = color(img, i)
    if xy is not None:
        rx, ry = [(66, 65), (43, 46), (113, 56), (43, 45), (144, 157)][i]
        x, y = np.rint(xy).astype(int)
        u = np.zeros_like(a)
        u[max(0, y - ry) : y + ry, max(0, x - rx) : x + rx] = 1
        a *= u
        if i == 4:
            a[:143, 685:] = 0
    n, l, stats, c = cv.connectedComponentsWithStats(a)
    vals = []
    for j in range(1, n):
        box = stats[j]
        m = int(box[4])
        if m < 90:
            continue
        if xy is not None and np.linalg.norm(c[j] - xy) > [55, 38, 76, 39, 108][i]:
            continue
        if i == 3:
            if xy is not None and (box[2] >= 85 or box[3] >= 89):
                continue
            hh, ss, vv = cv.split(cv.cvtColor(img, cv.COLOR_BGR2HSV))
            if np.sum((l == j) & (hh > 13) & (hh < 28) & (ss > 159) & (vv > 95)) < 50:
                continue
        if xy is not None and i == 4 and c[j][0] > xy[0] + 68:
            continue
        vals.append((m, c[j], l == j))
    return vals


def run():
    t0 = time.time()
    sil = read(T / "silhouettes.json")
    allnew = []
    preview = []
    for i, k in enumerate(keys):
        imgs, _ = get_frames(VIDEO, k)
        pts = sil[k]
        ts = np.rint(np.linspace(0, len(imgs) - 1, 17))
        anchor = None
        by = {}
        examples = []
        for r in pts:
            by.setdefault(r[1], []).append(r)
        for j, tracks in by.items():
            im = imgs[j]
            pos = np.array([np.interp(j, ts, axis) for axis in np.array(guide[i]).T]) * 5
            found = candidates(im, i, pos)
            aa, x, mask = max(found, key=lambda a: a[0], default=(0, None, None))
            fr, _, bb, rx, ry = tracks[(len(tracks) - 1) // 2]
            y = np.array([rx, ry])
            if anchor is None and bb >= 1200:
                anchor = y
            ok = bool(min(aa, bb) >= 1200 and anchor is not None)
            if j in ts:
                im = im.copy()
                if x is not None:
                    im[mask] = (im[mask] * 0.4 + [15, 112, 112]).astype("uint8")
                    cv.circle(im, tuple(np.int32(x)), 9, (0, 0, 255) if ok else (255, 100, 0), 4)
                examples.append(cv.resize(im, (175, 98)))
            allnew.append(
                dict(
                    id=k,
                    group="Ego5",
                    robot_frame=fr,
                    source_frame=j,
                    interior=bool(min(j, len(imgs) - 1 - j) > 3),
                    eligible=ok,
                    source_area=aa,
                    render_area=bb,
                    source_x=x[0] if x is not None else None,
                    source_y=x[1] if x is not None else None,
                    robot_x=rx,
                    robot_y=ry,
                    error_pct_diag=np.linalg.norm(x - y) / np.hypot(960, 540) * 100 if ok else None,
                    frozen_pct_diag=np.linalg.norm(x - anchor) / np.hypot(960, 540) * 100 if ok else None,
                )
            )
        while len(examples) < 18:
            examples.append(examples[-1] * 0)
        preview.extend([np.hstack(examples[a : a + 9]) for a in (0, 9)])
        print(k, describe([r for r in allnew if r["id"] == k]))
    cv.imwrite(str(T.parents[1] / "review.jpg"), np.vstack(preview))
    old = list(csv.DictReader((OLD / "points.csv").open()))
    for r in old:
        for col in ["eligible", "interior"]:
            r[col] = r[col] == "True"
        for col in ["error_pct_diag", "frozen_pct_diag"]:
            r[col] = float(r[col]) if r[col] else None
        for col in ["source_area", "render_area"]:
            r[col] = int(r[col])
    rows = old + allnew
    table(T / "points.csv", rows)
    data = [
        dict(id=k, group=sl[0]["group"], **describe(sl))
        for k in dict.fromkeys(r["id"] for r in rows)
        for sl in [[r for r in rows if r["id"] == k]]
    ]
    table(T / "clips.csv", data)
    v = dict(
        total=describe(rows),
        interior=describe([r for r in rows if r["interior"]]),
        groups={
            g: describe([r for r in rows if r["group"] == g]) for g in ("Two objects", "Loaded tray", "Ego5")
        },
        improved_clips=sum(x["mean_pct"] < x["mean_fixed_pct"] for x in data),
        elapsed_s=time.time() - t0,
        threshold_sweep=[
            dict(
                min_area=a,
                **describe(
                    [
                        {**r, "eligible": r["eligible"] and min(r["source_area"], r["render_area"]) >= a}
                        for r in rows
                    ]
                ),
            )
            for a in (1200, 1800, 2400)
        ],
    )
    save(T / "visual.json", v)
    print(v["total"])


if __name__ == "__main__":
    run()
