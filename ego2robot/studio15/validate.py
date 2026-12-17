"""Validate the three camera streams against the published hand and source clocks."""

import argparse, csv, hashlib, json, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, items):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def decode(item):
    path, n = item
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    assert cap.isOpened() and abs(cap.get(cv.CAP_PROP_FPS) - 30) < 1e-6, path
    width, height = [int(cap.get(b)) for b in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT)]
    assert width * 9 == height * 16
    count = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        assert im.shape[:2] == (height, width)
        assert abs(cap.get(cv.CAP_PROP_POS_MSEC) * 0.03 - count) < 0.01, (path, count)
        count += 1
    cap.release()
    assert count == n, (path, count, n)
    return dict(frames=n, hz=30, width=width, height=height, sha256=sha(path))


def audit(root, build, states):
    d = root / "docs"
    p = root / "paper/tables"
    t = p / "views"
    h = d / "hand"
    cases = {
        r["id"]: r for r in json.loads((d / "cases.js").read_text().split("=", 1)[1].strip().rstrip(";"))
    }
    df = rows(p / "hand/signals.csv")
    assert len(df) == 2552 and sha(p / "hand/signals.csv") == sha(h / "signals.csv")
    streams = {}
    cams = {}
    frames = []
    stats = []
    if build:
        t.mkdir(exist_ok=True, parents=True)
        (t / "diagnostic").mkdir(exist_ok=True)
        b = build / "wide/diag"
        for f in [
            "summary.json",
            *[k.name for k in b.glob("*_mount.json")],
            *[k.name for k in b.glob("*_areas.npy")],
        ]:
            shutil.copyfile(b / f, t / "diagnostic" / f)
        shutil.copytree(b / "states", t / "diagnostic/states", dirs_exist_ok=True)
    else:
        src = rows(t / "frames.csv")
        coords = load(t / "workcell.json")
    for sequence in load(p / "hand/media.json"):
        k = sequence["id"]
        arm = sequence["robot"]
        tag = arm + "_" + k
        sig = [r for r in df if r["id"] == k and r["robot"] == arm]
        n = len(sig)
        assert n == sequence["frames"] == len(cases[k]["src"])
        if build:
            rec = rows(build / "source" / (tag + ".csv"))
            config = load(build / "wide" / (tag + ".json"))
        else:
            rec = [r for r in src if r["id"] == k and r["robot"] == arm]
            config = coords[tag]
        cams[tag] = config
        assert len(rec) == n
        arr = np.array([list(r.values())[-30:] for r in sig], dtype=np.float64)
        digest = hashlib.sha256(arr.tobytes()).hexdigest()
        assert config["qpos_sha256"] == digest
        if states:
            with np.load(states / arm / (k + "_tripod.npz")) as z:
                assert np.array_equal(z["qpos"], arr)
        for i, (sigrow, r) in enumerate(zip(sig, rec)):
            assert i == int(r["frame"]) == int(sigrow["frame_idx"])
            assert abs(float(sigrow["timestamp_s"]) - i / 30) < 1e-5
            assert r["phase"] == sigrow["phase"] and int(r["source"]) == cases[k]["src"][i]
            assert 0 <= float(r["retained"]) <= 1 and int(r["load_px"]) >= 0
        frames.extend(rec)
        visible = sum(int(r["load_px"]) > 0 for r in rec)
        stats.append(
            dict(
                id=k,
                robot=arm,
                frames=n,
                hz=30,
                visible_any_px=visible,
                visible_1200_px=sum(int(r["load_px"]) >= 1200 for r in rec),
                mean_photo_fraction=round(np.mean([float(r["retained"]) for r in rec]), 7),
                qpos_sha256=digest,
            )
        )
        for suf in ["", "_ego", "_wide"]:
            streams[h / (tag + suf + ".mp4")] = n
        streams[d / "media" / k / "human.mp4"] = n
        assert (
            sha(h / (tag + ".mp4")) == sequence["sha256"]
            and sha(h / (tag + "_wide.mp4")) == config["video_sha256"]
        )
    assert len(streams) == 35 and len(stats) == 10 and len(frames) == len(df)
    diag = load(t / "diagnostic/summary.json")
    extras = {}
    for r in diag["cases"]:
        k = r["id"]
        v = h / "diagnostic" / ("iiwa_" + k + "_ego.mp4")
        assert r["results"]["strict_pass"] and r["video_sha256"] == sha(v)
        assert r["states_sha256"] == sha(t / "diagnostic/states/iiwa" / (k + "_tripod.npz"))
        assert r["diagnostic"]["frames_losing_pixels_to_arm"] == [0] * 4
        extras[v] = 248
    extras[h / "panda_dice-15494_no_preload.mp4"] = 248
    allstreams = {**streams, **extras}
    with ThreadPoolExecutor(max_workers=3) as workers:
        data = {
            str(path.relative_to(d)): record
            for path, record in zip(allstreams, workers.map(decode, allstreams.items()))
        }
    summary = dict(
        primary_hand_videos=30,
        primary_frames=len(frames) * 3,
        simulation_states=len(df),
        sources=5,
        diagnostics=2,
        no_preload=1,
        visible_any_px=sum(r["visible_any_px"] for r in stats),
        visible_1200_px=sum(r["visible_1200_px"] for r in stats),
        definitions=[
            "Primary views are contact (no suffix), workcell (_wide) and registered (_ego). Each shares the state clock. Source videos are retimed according to the source column.",
            "Visible counts use the projected target after foreground occlusion in the registered view. Mean photo fraction excludes foreground, repair and shadow masks, and pillarboxes.",
            "The installation diagnostics and no-preload control are separate from the ten primary paths.",
        ],
        videos=data,
    )
    if build:
        table(t / "frames.csv", frames)
        table(t / "views.csv", stats)
        for f, data in [("summary", summary), ("workcell", cams)]:
            (t / (f + ".json")).write_text(json.dumps(data, indent=2) + "\n")
        shutil.copyfile(t / "views.csv", h / "views.csv")
    else:
        assert load(t / "summary.json") == summary
        assert rows(t / "views.csv") == [{k: str(v) for k, v in r.items()} for r in stats]
        assert sha(t / "views.csv") == sha(h / "views.csv")
    print(
        "Verified",
        len(allstreams),
        "streams",
        sum(allstreams.values()),
        "decoded frames.",
        summary["visible_any_px"],
        summary["visible_1200_px"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--build", type=Path, help="Recreate tables from local source and wide audit folders.")
    p.add_argument(
        "--states", type=Path, help="Optionally verify against the binary qpos files in the given folder."
    )
    a = p.parse_args()
    audit(a.root, a.build, a.states)
