"""Check film chapters against the actual decoded study media and motion samples."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from cut import HZ, W, H, HERE, read, save, capture, crop, ff, cv, edit, load, stamp


def independent_checks(root, directory, allow_baseline=False):
    film = directory / "film.mp4"
    chapters = read(directory / "film_chapters.json")
    report = read(directory / "film_check.json")
    assert report["sha256"] == hashlib.sha256(film.read_bytes()).hexdigest()
    c = capture(film)
    assert (c.get(3), c.get(4), c.get(5), c.get(7)) == (W, H, HZ, report["decoded"])
    assert len(chapters) == report["chapters"]
    offsets = [s["frame"] for s in chapters] + [report["decoded"]]
    assert offsets[0] == 0 and min(np.diff(offsets)) > 0
    board = [s for s in chapters if s["episode"] == "erase"]
    assert len(board) == 2 and board[0]["first_frame"] == 0 and board[0]["last_frame"] == 296
    assert board[1]["speed"] == 0.25
    with np.load(root / "docs/data/erase.npz") as z:
        contact = np.where(z["tool_board_contact"])[0]
        assert board[1]["first_frame"] <= min(contact) <= max(contact) <= board[1]["last_frame"]
        distance = 1000 * np.linalg.norm(np.diff(z["eef_xyz_base_m"][contact[[0, -1]], 0, :2], axis=0))
        assert round(distance) == 103
        force = z["board_normal_N"]
        assert round(float(force.max()), 2) == 3.62
    ids = report["extra_ids"]
    if not allow_baseline:
        assert ids == [r["id"] for r in read(HERE / "additional.json")]
    matches = []
    tables = root / "paper/tables"
    cases = {r["id"]: r for r in json.loads(load(root / "docs/cases.js").split("=", 1)[1].strip().rstrip(";"))}
    shots, stats = edit(tables, cases, read(HERE / "additional.json"))
    measures = report["measurements"]
    for key, reference in measures.items():
        if key == "retained":
            assert round(reference["mean_pct"], 2) == round(stats[key]["mean_pct"], 2)
            assert reference["trajectories"] == stats[key]["trajectories"]
        else:
            assert reference == stats[key], key
    vtt = load(directory / "film.vtt")
    for i, (ch, shot) in enumerate(zip(chapters, shots)):
        assert offsets[i + 1] - offsets[i] == shot.frames
        assert ch["kind"] == shot.kind
        assert f"{stamp(offsets[i])} --> {stamp(offsets[i + 1] - 2)}" in vtt and shot.line in vtt
    assert len(shots) == len(chapters) == 21
    for ch in [c for c in chapters if c["kind"] == "hand"]:
        k = ch["episode"]
        bot = ch["cameras"][1]
        with np.load(tables / "hand/forces_960hz.npz") as z:
            f = z[f"{bot}__{k}__tripod"]
            observed = stats["signals"][k][0]
            assert np.allclose(f[::32, :3], observed, rtol=1e-6, atol=1e-6)
        matches.append(dict(episode=k, robot=bot, force_frames=len(observed), physics_samples=len(f)))
    assert len(matches) == 2
    matching = []
    for j, ch in enumerate(chapters):
        k = ch["episode"]
        if k not in ids and ch != board[0]:
            continue
        # In these comparison chapters each panel is the full source or a fixed crop.
        dex = ch["kind"] == "hand"
        assert (ch["cameras"][:2] == ["human", "ego"] or dex) and ch["speed"] == 1
        start, stop = offsets[j : j + 2]
        with np.load(root / "docs/data" / (k + ".npz")) as z:
            n = len(z["frame_idx"])
            assert n == ch["last_frame"] + 1 and ch["first_frame"] == 0
            assert np.array_equal(z["frame_idx"], np.arange(n))
            assert len(z["phase"]) == n
            assert (stop - start) == n + (3 if k == "erase" else 0)
        for side, name in enumerate(ch["cameras"]):
            path = root / "docs/media" / k / (name + ".mp4")
            if dex and side == 1:
                path = root / "docs/hand" / (name + "_" + k + ".mp4")
            v = capture(path)
            assert int(v.get(7)) == n
            assert int(v.get(5)) == HZ
            errors = []
            for pos in np.rint(np.linspace(0.05, 0.95, 5) * (n - 1)).astype(int):
                c.set(1, start + int(pos))
                v.set(1, int(pos))
                ok, frame = c.read()
                ok_src, source = v.read()
                assert ok and ok_src
                if dex:
                    if side == 1:
                        panel = frame[234:783, 56:1032]
                        expected = crop(source, 976, 549)
                    else:
                        h, w = source.shape[:2]
                        scale = min(472 / w, 266 / h)
                        dw, dh = round(w * scale), round(h * scale)
                        x, y = 1072 + (472 - dw) // 2, 234 + (266 - dh) // 2
                        panel = frame[y : y + dh, x : x + dw]
                        expected = cv.resize(source, (dw, dh), interpolation=cv.INTER_AREA)
                    errors.append(float(np.mean(cv.absdiff(panel, expected))))
                    continue
                three = len(ch["cameras"]) == 3
                x = 52 + (503 if three else 755) * side
                w, h = (490, 368) if three else (741, 484 if source.shape[1] / source.shape[0] < 1.51 else 417)
                y = 251 + (484 - h) // 2
                panel = frame[y : y + h, x : x + w]
                center = [(0.516, 0.568, 1.04), (0.50, 0.57, 1.15)][side] if k == "erase" else (0.5, 0.5, 1.0)
                expected = crop(source, w, h, *center)
                errors.append(float(np.mean(cv.absdiff(panel, expected))))
            assert max(errors) < 8, (k, name, errors)
            matching.append(
                dict(episode=k, chapter=j + 1, view=name, samples=len(errors), max_frame_rgb_mae=max(errors))
            )
            v.release()
    c.release()
    pcm = subprocess.check_output(
        [
            ff.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(film),
            "-map",
            "0:a:0",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-f",
            "f32le",
            "-",
        ]
    )
    stereo = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    peak = float(np.max(np.abs(stereo)))
    assert 0.05 < peak < 1
    assert abs(len(stereo) / 44100 - report["duration_s"]) < 0.04
    return dict(
        synchronized_panels=matching,
        hand_signals=matches,
        total_panel_samples=sum(r["samples"] for r in matching),
        audio_peak_dbfs=20 * np.log10(peak),
        board_contact_samples=len(contact),
        board_in_plane_travel_mm=float(distance),
        board_peak_normal_force_N=float(force.max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parents[2])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    detail = independent_checks(args.root, args.out)
    save(args.out / "film_alignment.json", detail)
    print("Matched", detail["total_panel_samples"], "encoded images to the input streams.")
