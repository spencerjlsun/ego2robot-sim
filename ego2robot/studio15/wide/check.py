"""Check all ten full-arm encodes against the logged camera bounds and state hashes."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from wide import ANGLES, keys


def stream(path):
    v = cv.VideoCapture(str(path))
    assert v.isOpened(), path
    fps = v.get(cv.CAP_PROP_FPS)
    size = [int(v.get(key)) for key in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT)]
    n = 0
    while v.grab():
        n += 1
    v.release()
    return n, fps, size


def main(args):
    shots = []
    for robot in ANGLES:
        for i, k in enumerate(keys):
            name = robot + "_" + k
            row = json.loads((args.audit / (name + ".json")).read_text())
            assert row["id"] == k and row["robot"] == robot
            assert (row["azimuth_deg"], row["elevation_deg"]) == ANGLES[robot][i]
            movie = args.out / (name + "_wide.mp4")
            n, fps, size = stream(movie)
            assert n == row["n"] and fps == row["hz"] == 30 and size == [1280, 720]
            states = np.load(args.states / robot / (k + "_tripod.npz"))["qpos"]
            assert states.shape == (n, 30) and np.isfinite(states).all()
            assert hashlib.sha256(states.tobytes()).hexdigest() == row["qpos_sha256"]
            assert hashlib.sha256(movie.read_bytes()).hexdigest() == row["video_sha256"]
            assert min(row["bounds_xy_min_px"]) > 20 and min(row["alpha_margins_ltrb_px"]) > 8
            if args.siblings:
                for suffix in ("", "_ego"):
                    assert stream(args.siblings / (name + suffix + ".mp4"))[:2] == (n, fps)
            shots.append(row)
    assert len(shots) == 10 and sum(row["n"] for row in shots) == 2552
    report = {
        "movies": len(shots),
        "frames": sum(row["n"] for row in shots),
        "size": [1280, 720],
        "fps": 30,
        "siblings_frame_counts_and_fps_verified": bool(args.siblings),
        "minimum_projected_bounds_margin_px": min(min(r["bounds_xy_min_px"]) for r in shots),
        "minimum_alpha_margin_px": min(min(r["alpha_margins_ltrb_px"]) for r in shots),
        "shots": shots,
    }
    (args.audit / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "shots"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, default=Path("results/hand_runs"))
    p.add_argument("--out", type=Path, default=Path("results/study15/videos"))
    p.add_argument("--audit", type=Path, default=Path("results/study15/wide"))
    p.add_argument(
        "--siblings", type=Path, help="Optional directory containing both close and source-camera views"
    )
    main(p.parse_args())
