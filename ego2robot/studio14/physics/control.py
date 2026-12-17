"""Audit 64 archives and run single-load timing and path controls."""

import csv
import gzip
import hashlib
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from studio12.control.measure_grips import measure
from studio13.tracking import solve
from studio14.physics.run import DATA, HZ, IDS, Rot, Single, evaluate, fk, np, stress
from studio14.physics.study import parser, now, read, table, write


def grip_data(old, baseline, dest):
    """Reference the supplied motion files from one read-only temporary index."""
    manifest = read(old / "manifest.json")
    assert len(manifest["tasks"]) == 59
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        tasks = manifest["tasks"].copy()
        for k in IDS:
            tasks.append(
                dict(id=k, family="Single load", arms=["panda"], sources=[k], objects=["obj_load"], hz=30)
            )
        for t in tasks:
            k = t["id"]
            (root / k).mkdir()
            source = (DATA if k in IDS else old) / k / "motion.npz"
            (root / k / "motion.npz").symlink_to(source.resolve())
        write(root / "manifest.json", dict(tasks=tasks))
        measure(root, root / "results")
        m = root / "results"
        for filename in (
            "grip_recordings.csv",
            "grip_intervals.csv",
            "grip_readback.csv",
            "grip_family.csv",
        ):
            if filename in ("grip_intervals.csv", "grip_readback.csv"):
                with (baseline / filename).open() as f:
                    prior = [r for r in csv.DictReader(f) if r["episode"] not in IDS]
                with (m / filename).open() as f:
                    new = [r for r in csv.DictReader(f) if r["episode"] not in IDS]
                assert prior == new
            shutil.copyfile(m / filename, dest / filename)
        with (dest / "grip_samples.csv.gz").open("wb") as f:
            f.write(gzip.compress((m / "grip_samples.csv").read_bytes(), mtime=0))
        g = read(m / "grip_summary.json")
        g["scope"] = (
            "64 trajectories, excluding four fixed-tool episodes. Each new source MP4 is a separate recording."
        )
        write(dest / "grip_summary.json", g)
        return {k: g[k] for k in ("coverage", "recordings", "overall", "recording_contrast")}


SHIFTS = (-28, -14, -7, 0, 7, 14, 28)
PATHS = ("direct", "gaussian", "fixed_clearance", "planned")


def release(s, step):
    """Translate the opening ramp. Preserve every arm knot and the closing command."""
    onset = np.flatnonzero(s.ph == "release")
    assert len(onset) == 14
    base = onset[0]
    shifted = s.w.copy()
    shifted[base - 28 :] = s.w[base - 1]
    shifted[onset + step] = s.w[onset]
    shifted[onset[-1] + step + 1 :] = s.w[onset[-1]]
    spline = CubicSpline(s.knots, np.column_stack([s.q, shifted]), bc_type="clamped")
    cmd = [np.ascontiguousarray(spline(s.dt, i), dtype=np.float64) for i in range(3)]
    assert all(np.array_equal(a[:, :7], b[:, :7]) for a, b in zip(s.cmd, cmd))
    if step == 0:
        assert all(np.array_equal(a, b) for a, b in zip(s.cmd, cmd))
    return cmd


def path(s, variant):
    if variant == "planned":
        return s.cmd
    xyz = s.z["eef_xyz_world_m"][:, 0].copy()
    quat = s.z["eef_quat_xyzw_world"][:, 0].copy()
    l = np.flatnonzero(s.ph == "lift")
    t = np.flatnonzero(np.isin(s.ph, ("transfer", "turn")))
    b = np.flatnonzero(s.ph == "lower")
    a = l[0] - 1
    z = b[-1]
    if variant == "fixed_clearance":
        # Transfer at 65 mm above the higher of the two endpoint TCPs.
        height = max(xyz[a, 2], xyz[z, 2]) + 0.065
        for ix, begin, end in ((l, xyz[a, 2], height), (b, height, xyz[z, 2])):
            u = np.arange(1, len(ix) + 1) / len(ix)
            xyz[ix, 2] = begin + (end - begin) * u**3 * (10 - 15 * u + 6 * u**2)
        xyz[t, 2] = height
    elif variant in ("direct", "gaussian"):
        ix = np.arange(a, z + 1)
        values = np.linspace(0.0, 1.0, len(ix))
        if variant == "gaussian":
            values = gaussian_filter1d(values, sigma=4.0, mode="nearest")
            values = (values - values[0]) / (values[-1] - values[0])
        xyz[ix] = xyz[a] + (xyz[z] - xyz[a]) * values[:, None]
        initial, final = Rot.from_quat(quat[[a, z]])
        quat[ix] = (
            Rot.from_rotvec((final * initial.inv()).as_rotvec() * values[:, None]) * initial
        ).as_quat()
    else:
        raise ValueError(variant)
    joints = solve(s.m, xyz[a:], Rot.from_quat(quat[a:]), s.q[a])
    cmd = s.paths(np.concatenate([s.q[:a], joints]))
    assert all(np.array_equal(j[:, 7], k[:, 7]) for j, k in zip(cmd, s.cmd))
    return cmd


def kin(s, cmd):
    xyz, rot = fk(s, cmd[0][::32, :7])
    linear = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).max() * 30
    r = Rot.from_matrix(rot[:, 0])
    angular = (r[1:] * r[:-1].inv()).magnitude().max() * 30
    h = np.linalg.norm(xyz - s.mount, axis=-1)
    q = cmd[0][:, :7]
    speed = abs(cmd[1][:, :7]).max(axis=0)
    valid = (
        angular <= 1.5
        and linear <= 0.6
        and (speed <= [2.175] * 4 + [2.61] * 3).all()
        and (q >= s.lim[0, :, 0]).all()
        and (q <= s.lim[0, :, 1]).all()
        and h.min() >= 0.25
        and h.max() <= 0.8
        and xyz[:, :, 2].min() >= 0.01
    )
    return dict(
        kinematic=bool(valid),
        max_joint_rad_s=speed.max(),
        max_linear_m_s=linear,
        max_angular_rad_s=angular,
    )


def tests(id, raw):
    s = Single(id)
    p = raw / id
    p.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in ["planned", *[f"shift_{i:+}" for i in SHIFTS if i], *PATHS[:-1]]:
        start = time.perf_counter()
        shift = int(variant.split("_")[1]) if variant.startswith("shift_") else 0
        cmd = path(s, variant) if variant in PATHS[:-1] else release(s, shift)
        motion = kin(s, cmd)
        item = s.roll([[0.0, 0.0]], 1.0, 1.0, cmd)
        np.savez(p / f"{variant}.npz", **item, **motion, commands=cmd[0])
        result = evaluate(s, {**item, **motion})
        if variant == "planned":
            assert result["strict"] == 1 and abs(item["q"] - s.z["qpos"]).max() < 1e-5
        # Exclude the lift criterion when reporting placement quality in isolation.
        place = not bool(
            set(result["failure"].split("|"))
            & {"upright", "support", "stable", "destination", "released"}
        )
        row = dict(
            id=id,
            variant=variant,
            opening_shift_frames=shift,
            steps=s.steps,
            placement=int(place),
            **result,
            **motion,
            peak_load_z_mm=1000 * item["q"][:, 11].max(),
            paired_scene_motion_sha256=s.digest,
            arm_sha256=hashlib.sha256(cmd[0][:, :7].tobytes()).hexdigest(),
            width_sha256=hashlib.sha256(cmd[0][:, 7].tobytes()).hexdigest(),
            elapsed_s=time.perf_counter() - start,
        )
        rows.append(row)
        print(id, variant, result["task"], result["strict"], result["failure"], flush=True)
    assert len({r["arm_sha256"] for r in rows if r["variant"] not in PATHS[:-1]}) == 1
    assert len({r["width_sha256"] for r in rows if r["variant"] in PATHS}) == 1
    return rows


def compare(rows):
    data = []
    for variant in dict.fromkeys(x["variant"] for x in rows):
        subset = [x for x in rows if x["variant"] == variant]
        assert len(subset) == 5
        data.append(
            dict(
                variant=variant,
                n=len(subset),
                **{
                    key: sum(r[key] for r in subset)
                    for key in ("placement", "task", "continuous", "strict")
                },
                median_error_mm=np.median([t["max_endpoint_error_mm"] for t in subset]),
                max_overlap_mm=max(t["peak_overlap_mm"] for t in subset),
            )
        )
    return data


if __name__ == "__main__":
    opts = parser()
    opts.add_argument("--motion", type=Path, default=stress.D)
    args = opts.parse_args()
    base = args.baseline / "control"
    dest = args.dest / "control"
    dest.mkdir(parents=True, exist_ok=True)
    start = now()
    grips = grip_data(args.motion, base, dest)
    trials = [row for id in IDS for row in tests(id, args.raw / "controls")]
    variants = compare(trials)
    table(dest / "single_trials.csv", trials)
    table(dest / "single_controls.csv", variants)
    end = now()
    timing = dict(
        start_utc=start,
        end_utc=end,
        wall_s=(datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(),
    )
    summary = read(base / "control_summary.json")
    summary["current_grips"] = grips
    summary["single_load"] = dict(
        episodes=len(IDS),
        simulations=len(trials),
        solver_steps=sum(r["steps"] for r in trials),
        simulation_hz=HZ,
        by_variant=variants,
        release="Shift the same 14-frame jaw opening by half, one or two ramp durations in either direction. Arm commands are identical.",
        path="Compare direct TCP interpolation, Gaussian smoothing (sigma four frames), a 65 mm clearance over the higher endpoint, and planned motion. Same opening, closing and force limits.",
        placement="Final location, support, upright, settling and release. Task additionally requires lift. Strict also checks continuous opposed contact, unintended robot contacts, overlap and kinematics.",
    )
    write(dest / "control_summary.json", summary)
    write(dest / "summary14.json", dict(timing=timing, grips=grips, single=summary["single_load"]))
