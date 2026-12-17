"""Rebuild the five registered camera backgrounds from the episode RGB.

Coordinates are in a 960x540 output. Hand survey polygons include cast shadows.
A smooth table-color field, sampled sensor texture and local donor patches
replace those pixels. The mask reports pixels touched by the compositor,
including the reserved sidebars on the 4:3 bottle recording.
"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.interpolate import RegularGridInterpolator

cv.setNumThreads(1)
H, W = 540, 960
BAR = (36, 39, 19)
X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
KEYS = ("block-27082", "dice-15494", "stapler-8135", "tape_measure-15517", "suz_011")


def polygon(*pts):
    m = np.zeros((H, W), np.uint8)
    for p in pts:
        cv.fillPoly(m, [np.array(p, dtype=np.int32).reshape(-1, 2)], 255)
    return m


def weight(m, s=2, margin=3):
    m = cv.dilate(m, cv.getStructuringElement(cv.MORPH_ELLIPSE, (margin * 2 + 1,) * 2)) if margin else m
    return cv.GaussianBlur(m.astype(np.float32) / 255, (0, 0), s) if s > 0 else m.astype(np.float32) / 255


def mix(a, b, t):
    t = t[..., None] if t.ndim == 2 else t
    return a * (1 - t) + b * t


def remap(a, x, y):
    return cv.remap(
        a,
        np.broadcast_to(x, (H, W)).astype(np.float32),
        np.broadcast_to(y, (H, W)).astype(np.float32),
        cv.INTER_CUBIC,
        borderMode=cv.BORDER_REFLECT,
    )


def platefield(rows, colors):
    c = np.float32(colors)
    cols = np.linspace(0, W - 1, c.shape[1])
    f = RegularGridInterpolator((rows, cols), c, bounds_error=False, fill_value=None)
    u = f(np.stack((np.clip(Y, rows[0], rows[-1]), X), -1))
    return cv.GaussianBlur(u.astype(np.float32), (0, 0), 14)[..., ::-1].copy()


def noise(seed=3):
    g = np.random.default_rng(seed)
    n = np.zeros((H, W, 3), np.float32)
    for s, a in [(2, 0.52), (6, 0.46), (13, 0.32)]:
        r = g.standard_normal((H // s, W // s, 3), dtype=np.float32)
        r = 0.72 * r.mean(axis=2, keepdims=True) + 0.28 * r
        n += cv.resize(r, (W, H), interpolation=cv.INTER_CUBIC) * a
    return n


def block(im):
    left = polygon(
        [
            (0, 539),
            (65, 484),
            (146, 436),
            (239, 372),
            (272, 358),
            (307, 337),
            (316, 314),
            (352, 290),
            (375, 289),
            (402, 302),
            (419, 315),
            (417, 332),
            (396, 354),
            (363, 383),
            (358, 401),
            (372, 426),
            (358, 465),
            (303, 539),
        ]
    )
    r = polygon(
        [
            (703, 273),
            (740, 264),
            (774, 265),
            (813, 275),
            (859, 329),
            (914, 370),
            (959, 386),
            (959, 539),
            (771, 539),
            (843, 506),
            (841, 453),
            (815, 431),
            (772, 405),
            (805, 394),
            (774, 385),
            (754, 398),
            (682, 389),
            (675, 360),
            (687, 321),
            (715, 313),
            (703, 296),
        ]
    )
    a = weight(left, 4, 6)
    b = weight(r, 3, 4) * np.clip((Y - (267.0 - 5 * np.exp(-(((X - 805) / 35) ** 2)))) / 3, 0, 1)
    f = platefield(
        [260, 320, 435, 539],
        [
            [[187, 148, 103], [184, 139, 95], [181, 139, 94], [168, 125, 86], [168, 124, 83]],
            [[185, 140, 95], [181, 136, 91], [179, 135, 90], [169, 126, 86], [166, 122, 82]],
            [[183, 140, 93], [181, 138, 92], [179, 136, 90], [174, 131, 87], [168, 125, 83]],
            [[185, 142, 95], [183, 139, 93], [181, 138, 93], [176, 132, 88], [170, 126, 86]],
        ],
    )
    # Add horizontal bands sampled from an unobstructed strip to continue cloth texture.
    texture = im[270:515, 379:410].copy()
    texture = texture - cv.GaussianBlur(texture, (0, 0), 7)
    u = remap(texture, (X + np.sin(Y / 28) * 3.2) % 30, Y - 270)
    f += np.clip(u, -2, 2) * 0.15 + noise()
    m = np.maximum(a, b)
    m = np.maximum(m, weight(polygon([(701, 538), (780, 521), (828, 510), (857, 497), (915, 539)]), 7, 2))
    return mix(im, f, m), m


def dice(im):
    # Keep the corner of the work surface and all five small objects around the plate.
    left = polygon([(0, 362), (88, 355), (152, 357), (178, 376), (189, 418), (199, 440), (253, 539), (0, 539)])
    right = polygon(
        [
            (584, 298),
            (594, 247),
            (630, 216),
            (693, 216),
            (727, 238),
            (779, 301),
            (817, 332),
            (851, 352),
            (884, 391),
            (909, 405),
            (938, 443),
            (959, 462),
            (959, 539),
            (665, 539),
            (645, 420),
            (573, 408),
            (558, 392),
            (571, 347),
            (630, 349),
            (674, 342),
            (693, 318),
            (655, 298),
        ]
    )
    right = cv.bitwise_or(right, polygon([(583, 330), (653, 328), (701, 308), (736, 431), (610, 428), (568, 401)]))
    keep = polygon(
        [(577, 337), (578, 308), (585, 297), (610, 297), (621, 309), (620, 333), (614, 341)],
        [
            (621, 313),
            (624, 305),
            (636, 306),
            (651, 298),
            (671, 302),
            (681, 306),
            (688, 311),
            (684, 321),
            (680, 324),
            (680, 336),
            (670, 336),
            (663, 344),
            (636, 341),
        ],
    )
    m = np.maximum(weight(left, 4, 7), weight(right, 3, 5) * np.clip((Y - 208) / 11, 0, 1))
    m *= 1 - weight(keep, 1.45, 0)
    f = platefield(
        [200, 300, 410, 539],
        [
            [[116, 11, 6], [96, 6, 5], [92, 3, 2], [103, 11, 7], [120, 21, 13]],
            [[109, 7, 4], [97, 5, 4], [106, 9, 5], [114, 14, 8], [126, 22, 13]],
            [[110, 9, 6], [104, 6, 4], [120, 14, 9], [126, 18, 12], [129, 21, 14]],
            [[108, 7, 6], [99, 6, 4], [117, 14, 9], [128, 18, 12], [123, 16, 10]],
        ],
    )
    u = remap(im, 420 + (X - 740) * 0.57, 410 + (Y - 360) * 0.33)
    u = np.clip(u - cv.GaussianBlur(u, (0, 0), 11), -5, 5)
    v = remap(im, 231 + np.abs((X - 122) * 0.54), 274 + np.abs((Y - 393) * 0.43))
    f += mix(np.clip(v - cv.GaussianBlur(v, (0, 0), 5), -5, 5), u, np.clip((X - 290) / 190, 0, 1)) + 0.6 * noise(12)
    # Carry the fabric fold at the rear across the filled area.
    f -= np.exp(-(((X - 714 - 1.1 * (Y - 280)) / 20) ** 2))[..., None] * np.float32([1, 2, 8])
    return mix(im, f, m), m


def stapler(im):
    left = polygon(
        [
            (85, 539),
            (175, 467),
            (222, 419),
            (242, 370),
            (274, 355),
            (302, 355),
            (332, 345),
            (346, 350),
            (346, 381),
            (317, 420),
            (274, 469),
            (249, 539),
        ]
    )
    r = polygon(
        [
            (711, 319),
            (728, 297),
            (798, 296),
            (882, 319),
            (922, 395),
            (959, 426),
            (959, 539),
            (896, 539),
            (859, 480),
            (830, 454),
            (784, 420),
            (751, 406),
            (734, 360),
            (716, 353),
        ]
    )
    active = polygon(
        [(446, 457), (465, 438), (530, 425), (593, 409), (625, 408), (648, 426), (646, 473), (488, 516), (466, 513)]
    )
    protect = polygon(
        [(531, 303), (711, 321), (718, 330), (729, 354), (759, 403), (753, 431), (538, 378)],
        [(330, 414), (354, 414), (425, 420), (399, 533), (264, 520), (264, 491)],
        [(480, 405), (525, 410), (539, 348), (470, 345)],
        [(397, 394), (479, 388), (478, 430), (396, 430)],
        [(655, 435), (752, 441), (866, 485), (899, 539), (710, 539), (665, 487)],
        [(586, 519), (654, 512), (766, 520), (794, 539), (587, 539)],
    )
    m = np.maximum(weight(left, 2, 3), np.maximum(weight(r, 2, 3), weight(active, 3, 5)))
    m *= 1 - weight(protect, 1, 0)
    f = platefield(
        [283, 320, 368, 430, 539],
        [
            [[134, 102, 72], [131, 102, 72], [122, 94, 67], [110, 86, 60], [99, 76, 57]],
            [[153, 118, 87], [151, 117, 84], [144, 111, 79], [138, 105, 75], [127, 97, 69]],
            [[158, 126, 92], [155, 123, 89], [154, 121, 88], [153, 118, 84], [144, 111, 81]],
            [[164, 129, 95], [163, 129, 96], [162, 127, 91], [164, 128, 92], [163, 126, 91]],
            [[163, 129, 98], [167, 132, 99], [169, 135, 96], [174, 138, 98], [175, 138, 100]],
        ],
    )
    # Crop the repair against the wall boundary above the box.
    seam = 311 + 0.105 * (X - 720)
    h = Y - seam
    m *= 1 - (X > 881) * np.clip(1 - (h + 4) / 4, 0, 1)
    m *= 1 - np.clip((-h - 14) / 4, 0, 1) * np.clip((X - 641) / 20, 0, 1)
    # Continue the wall strip above the desk and its shaded oblique seam.
    wall = np.float32([42, 57, 77]) + np.clip(-h / 3, -0.8, 5)[..., None]
    d = np.clip(h / 65, 0, 1) ** 0.78
    surf = mix(np.float32([48, 66, 87]), np.float32([88, 123, 155]), d)
    surf = mix(wall, surf, np.clip((h + 1) / 2, 0, 1))
    f = mix(f, surf, np.clip((X - 630) / 60, 0, 1) * np.clip((96 - h) / 30, 0, 1))
    f += noise(5)
    # Reconstruct the thin rim where the fingertip grazes the box.
    rimx = 716 + (Y - 326) * 0.56
    a = np.clip(1 - np.abs(X - rimx) / 2, 0, 1) * np.clip((Y - 328) / 4, 0, 1) * np.clip((364 - Y) / 5, 0, 1)
    im = mix(im, np.float32([114, 148, 184]), a)
    m = np.maximum(m, a * 0.015)
    return mix(im, f, m), m


def tape(im):
    left = polygon(
        [
            (0, 459),
            (110, 375),
            (166, 326),
            (183, 310),
            (190, 270),
            (227, 257),
            (262, 242),
            (279, 244),
            (301, 282),
            (298, 317),
            (265, 333),
            (251, 408),
            (234, 499),
            (221, 539),
            (0, 539),
        ]
    )
    r = polygon([(850, 395), (959, 378), (959, 498), (883, 455)])
    active = polygon([(591, 350), (613, 328), (648, 325), (681, 345), (684, 384), (665, 406), (629, 409), (586, 383)])
    keep = polygon(
        [(379, 245), (572, 242), (610, 299), (607, 326), (593, 350), (516, 378), (392, 380)],
        [(623, 437), (648, 402), (697, 407), (689, 485), (621, 458)],
        [(668, 345), (715, 348), (808, 394), (768, 451), (692, 410)],
    )
    m = np.maximum(weight(left, 7, 6), np.maximum(weight(r, 5, 4), weight(active, 2, 3)))
    m *= 1 - weight(keep, 1.45, 0)
    m *= np.clip((Y - (317 - 0.353 * X)) / 4, 0, 1)
    f = platefield(
        [192, 251, 297, 370, 440, 539],
        [
            [[142, 110, 80], [133, 103, 75], [114, 85, 60], [110, 86, 60], [98, 76, 53]],
            [[158, 124, 91], [153, 120, 87], [147, 115, 80], [141, 109, 77], [126, 99, 71]],
            [[162, 128, 92], [157, 124, 89], [158, 125, 88], [155, 122, 88], [148, 115, 82]],
            [[165, 129, 95], [161, 128, 90], [161, 128, 88], [167, 132, 94], [162, 128, 93]],
            [[166, 132, 97], [161, 129, 91], [167, 134, 93], [175, 140, 100], [175, 138, 100]],
            [[169, 132, 95], [165, 130, 94], [172, 138, 98], [184, 147, 108], [178, 140, 99]],
        ],
    )
    f += noise(8)
    return mix(im, f, m), m


def bottle(im):
    # Recover the table's repeating pattern in perspective. Rows are the measured
    # check boundaries on the working plane at the image's horizontal midpoint.
    row = Y + 0.044 * (X - 458)
    row_id = np.searchsorted([126, 162, 201, 241, 282, 328, 380, 437, 499, 566], row)
    col = (X - 440 - 0.008 * (Y - 240)) / (48 + 0.046 * (Y - 126))
    us = np.floor(col).astype(int) % 2
    vs = row_id % 2
    color = np.float32([[[125, 132, 126], [66, 100, 125]], [[180, 153, 108], [122, 132, 118]]])
    patch = color[vs, us]
    patch += np.clip((Y - 300) / 24, -10, 8)[..., None] * np.float32([0.62, 0.67, 1.05])
    patch += np.clip((X - 440) / 34, -9, 8)[..., None] * np.float32([0.52, 0.63, 0.72])
    # The thin woven trim runs diagonally across the seam at the rear.
    source = remap(im, 325 + (X - 325) % 48, Y + 0.035 * (X - (325 + (X - 325) % 48)))
    patch = mix(patch, source, np.clip((128 - row) / 4, 0, 1))
    patch = cv.GaussianBlur(patch, (0, 0), 2.35)
    patch += noise(33) * 3
    m = weight(
        polygon(
            [
                (369, 90),
                (406, 86),
                (484, 96),
                (514, 119),
                (557, 157),
                (588, 182),
                (603, 207),
                (630, 226),
                (657, 266),
                (628, 325),
                (610, 349),
                (584, 350),
                (550, 362),
                (495, 328),
                (443, 285),
                (399, 247),
                (386, 217),
                (375, 180),
            ]
        ),
        7,
        6,
    )
    m *= 1.0 - weight(
        polygon(
            [
                (399, 42),
                (431, 89),
                (484, 95),
                (519, 63),
                (528, 51),
                (559, 115),
                (641, 133),
                (730, 130),
                (726, 2),
                (386, 5),
            ]
        ),
        1,
        0,
    )
    hands = polygon(
        [
            (161, 539),
            (209, 415),
            (226, 363),
            (279, 270),
            (322, 263),
            (346, 277),
            (332, 362),
            (367, 354),
            (412, 377),
            (387, 454),
            (356, 510),
            (339, 539),
        ],
        [575, 539, 567, 449, 567, 382, 638, 310, 710, 214, 785, 238, 840, 301, 840, 539],
    )
    a = weight(hands, 6, 8)
    # Estimate the covered plate rim as a conic from visible edge landmarks.
    dx = X - 205.3
    dy = Y - 350
    r = np.sqrt(((0.487 * dx + 0.873 * dy) / 120.0) ** 2 + ((-0.873 * dx + 0.487 * dy) / 163.4) ** 2)
    shadow = np.clip((1.15 - remap(r, X, Y - 19)) / 0.16, 0, 1)
    shadow = cv.GaussianBlur(shadow, (0, 0), 6)
    patch *= 1.0 - 0.375 * shadow[..., None]
    rim = np.float32([82, 90, 78]) + np.clip((r - 0.80) * 125, -13, 17)[..., None]
    rim += np.exp(-(((r - 0.981) / 0.018) ** 2))[..., None] * np.float32([30, 33, 31])
    rim -= np.exp(-(((r - 0.92) / 0.04) ** 2))[..., None] * np.float32([10, 12, 10])
    leaf = remap(im, 198 - 0.53 * (X - 201) + 8 * np.sin(Y / 15), Y - 3 * np.sin(X / 23))
    keep = weight(
        polygon(
            [
                (170, 276),
                (221, 265),
                (252, 279),
                (273, 278),
                (292, 294),
                (310, 328),
                (321, 350),
                (305, 367),
                (277, 385),
                (262, 395),
                (254, 411),
                (217, 418),
                (178, 426),
            ]
        ),
        3.0,
        1,
    )
    rim = mix(rim, leaf + np.float32([4, 8, 3]), keep)
    patch = mix(patch, rim, np.clip((1.014 - r) / 0.035, 0, 1))
    m = np.maximum(m, a)
    result = mix(im, patch, m)
    side = (X < 120) | (X >= 840)
    result[side] = BAR
    m[side] = 1
    return result, m


def run(file, out, fn):
    cap = cv.VideoCapture(str(file))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Cannot decode {file}")
    img = cv.resize(img, (720 if file.stem == "suz_011" else 960, 540), interpolation=cv.INTER_LINEAR)
    if file.stem == "suz_011":
        img = cv.copyMakeBorder(img, 0, 0, 120, 120, cv.BORDER_CONSTANT, value=BAR)
    rgb, m = fn(img.astype(np.float32))
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    assert not np.any((m == 0) & np.any(rgb != img, axis=2))
    assert cv.imwrite(str(out / (file.stem + "_plate.png")), rgb)
    assert cv.imwrite(str(out / (file.stem + "_mask.png")), np.uint8(m > 0) * 255)
    print(file.stem, "edited fraction", np.mean(m > 0))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--videos", type=Path, default=Path("lab13/videos"))
    a.add_argument("--sources", type=Path, default=Path("lab13/sources"))
    a.add_argument("--out", type=Path)
    a.add_argument("--only", nargs="+", choices=KEYS)
    opt = a.parse_args()
    for k, fn in zip(KEYS, (block, dice, stapler, tape, bottle)):
        if not opt.only or k in opt.only:
            video = opt.videos / (k + ".mp4")
            if not video.exists() and k == "suz_011":
                video = opt.sources / video.name
            run(video, opt.out or opt.sources, fn)


if __name__ == "__main__":
    main()
