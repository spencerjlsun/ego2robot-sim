"""Decode the assembled film and match each shot to its source media and telemetry."""

from pathlib import Path
import argparse, hashlib, subprocess
from collections import defaultdict
from cut import TITLE, AUTHORS, BYLINE, INSTITUTE
from cut import Study, Scene, W, H, HZ, HERE, capture, read, save, stamp, load, ff, np, cv, crop


def verify(root, directory):
    study = Study(root)
    film = directory / "film.mp4"
    index = read(directory / "film_chapters.json")
    report = read(directory / "film_check.json")
    assert report["sha256"] == hashlib.sha256(film.read_bytes()).hexdigest()
    assert report["measurements"]["comparisons"] == study.comparisons
    assert len(index) == len(study.shots) == 20
    assert report["title"] == index[0]["title"] == TITLE
    assert report["authors"] == list(AUTHORS) and report["affiliation"] == INSTITUTE
    metadata = subprocess.check_output(
        [ff.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(film), "-f", "ffmetadata", "-"],
        text=True,
    )
    header = metadata.split("[CHAPTER]", 1)[0].splitlines()
    for key, expected in (("title", TITLE), ("artist", BYLINE), ("comment", INSTITUTE)):
        assert f"{key}={expected}" in header, key
    vtt = load(directory / "film.vtt")
    assert TITLE in vtt and f"{BYLINE}\n{INSTITUTE}" in vtt
    c = capture(film)
    assert (int(c.get(3)), int(c.get(4)), int(c.get(7))) == (W, H, 3420)
    assert abs(c.get(5) - HZ) < 0.01
    i = 0
    errors = defaultdict(list)
    clocks = []
    samples = []
    with np.load(study.docs / "hand/forces_960hz.npz") as f:
        for j, (s, entry) in enumerate(zip(study.shots, index)):
            assert entry["frame"] == i and entry["kind"] == s.kind and entry["title"] == s.title
            assert f"{stamp(i)} --> {stamp(i + s.frames - 1)}" in vtt and s.text in vtt
            scene = Scene(study, s)
            if s.kind == "hand":
                origin = f[f"{s.robot}__{s.k}__tripod"]
                assert np.allclose(origin[::32, :3], scene.forces, atol=1e-7, rtol=1e-7)
                clocks.append(
                    dict(episode=s.k, robot=s.robot, force_frames=s.frames, physics_samples=len(origin))
                )
            if s.kind == "board":
                contact = np.flatnonzero(scene.z["tool_board_contact"])
                pts = scene.z["eef_xyz_base_m"][contact, 0, :2]
                distance = float(np.linalg.norm(pts[0] - pts[-1]) * 1000)
                force = float(scene.z["board_normal_N"].max())
                assert round(distance) == 103 and round(force, 2) == 3.62
                assert scene.t[0] <= contact[0] <= contact[-1] <= scene.t[-1]
            observed = set()
            probes = set(np.rint(np.linspace(0.11, 0.80 if s.kind == "end" else 0.89, 6) * s.frames).astype(int))
            for frame in range(s.frames):
                if frame in probes:
                    ok, im = c.read()
                    assert ok
                    samples.append(float(cv.resize(im, (192, 108)).std()))
                    t = int(scene.t[frame])
                    for name, x, y, w, h, *region in scene.panels(frame):
                        observed.add(name)
                        src = scene.sources[name](t)
                        expected = crop(src, w, h, *region)
                        recorded = im[y : y + h, x : x + w, ::-1]
                        mae = float(cv.absdiff(expected, recorded).mean())
                        assert mae < 8.0, (j, s.k, frame, name, mae)
                        errors[j, s.k, name].append(mae)
                else:
                    assert c.grab()
                i += 1
            assert observed == set(scene.paths), (j, observed)
            scene.close()
    assert not c.read()[0]
    c.release()
    assert i == 3420 == report["decoded"] and min(samples) > 8
    assert len(clocks) == len(report["extra_ids"]) == 5
    pcm = subprocess.check_output(
        [
            ff.get_ffmpeg_exe(),
            "-v",
            "error",
            "-nostdin",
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
    sound = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    peak = float(np.abs(sound).max())
    assert 0.05 < peak < 1 and abs(len(sound) / 44100 - i / HZ) < 0.04
    matching = [
        dict(episode=k, chapter=j + 1, view=name, samples=len(e), max_frame_rgb_mae=max(e))
        for (j, k, name), e in errors.items()
    ]
    detail = dict(
        synchronized_panels=matching,
        total_panel_samples=sum(r["samples"] for r in matching),
        hand_signals=clocks,
        audio_peak_dbfs=20 * np.log10(peak),
        board_contact_samples=len(contact),
        board_in_plane_travel_mm=distance,
        board_peak_normal_force_N=force,
        decoded=i,
        sampled_frame_std_min=min(samples),
    )
    save(directory / "film_alignment.json", detail)
    print(
        "Matched",
        detail["total_panel_samples"],
        "panel samples in",
        i,
        "frames. Peak image MAE",
        max(max(e) for e in errors.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parents[2])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    verify(a.root, a.out)
