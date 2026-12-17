"""Independent source-view visibility diagnostics for two iiwa installations."""

import argparse
import hashlib
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import cv2 as cv
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studio14/hand"), str(ROOT / "studio13")]
import dynamics
from convert import add, quat
from experiment import ik, keys, prep, target
from settings import settings

# Reviewed choices following a separate placement search. The two contact faces
# exchange roles; finger kinematics and the force-control parameters are fixed.
CASES = {1: (-60, 0.57), 2: (60, 0.61)}
TRACK = ("obj_load", "tool_ff_tip", "tool_mf_tip", "tool_th_tip")


def obj(i, opts):
    return target(i, **{k: v for k, v in opts.items() if k not in ("shift", "release", "K", "F")})


def screen(m, q, C, states):
    """Arm collision spheres intersecting finite segments from eye to tracked centers."""
    d = mj.MjData(m)
    rays = []
    centers = []
    ids = np.where((m.geom_bodyid < 9) & (m.geom_group == 3))[0]
    assert (m.geom_type[ids] == mj.mjtGeom.mjGEOM_SPHERE).all()
    for row, s in zip(q, states):
        d.qpos[:] = s
        d.qpos[:7] = row
        mj.mj_fwdPosition(m, d)
        rays.append(d.xipos[[m.body(name).id for name in TRACK]] - C)
        centers.append(d.geom_xpos[ids] - C)
    rays = np.asarray(rays)
    distance = np.linalg.norm(rays, axis=2, keepdims=True)
    rays /= distance
    centers = np.asarray(centers)
    projected = np.clip(np.einsum("njk,nik->nij", centers, rays), 0, distance)
    dd = (
        np.linalg.norm(centers[:, None, :, :] - rays[:, :, None] * projected[:, :, :, None], axis=-1)
        - m.geom_size[ids, 0]
    )
    return int((dd.min(axis=2) < 0).sum())


def elbow_test(i, configuration, states):
    C = -np.asarray(configuration["R"]).T @ configuration["t"]
    sub = np.unique(np.r_[np.arange(0, len(states), 15), len(states) - 1, 44, 105, 165])
    seeds = [None] + [
        [a, 0.3, -0.68 * a, -1.88, b, 0.96, 0]
        for a, b in product([0.65, -0.65, 1.65, -1.65, 2.45, -2.45], [0, 1.4, -1.4])
    ]
    m, p, P, *_ = obj(i, settings(i, "iiwa"))
    trials = []
    for seed in seeds:
        try:
            q = ik(m, p[sub], P[sub], seed)
        except ValueError:
            continue
        if (abs(np.diff(q, axis=0)) * 30 / np.diff(sub)[:, None]).max() > 2.2:
            continue
        trials.append(screen(m, q, C, states[sub]))
    return dict(
        seeds=len(seeds),
        sampled_frames=len(sub),
        feasible_ik_and_speed=len(trials),
        clear=trials.count(0),
        best_blocked_segments=min(trials, default=None),
    )


def segmentation(i, configuration, opts, states):
    """Render paired segmentation images at the calibrated source camera pose."""
    tree = prep(i, "iiwa")[0]
    world = tree.find("worldbody")
    A, K, t = [np.array(configuration[x]) for x in ("R", "K", "t")]
    add(
        world,
        "camera",
        name="ego_audit",
        pos=-A.T @ t,
        quat=quat(Rotation.from_matrix((np.diag([1, -1, -1]) @ A).T)),
        fovy=2 * np.rad2deg(np.arctan(270 / K[0, 0])),
    )
    try:
        m = obj(i, opts)[0]
    finally:
        world.remove(world.find("camera[@name='ego_audit']"))
    d = mj.MjData(m)
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 540
    scene = mj.MjvOption()
    scene.geomgroup[3:] = 0
    assert 1 not in m.geom_group
    m.geom_group[(m.geom_group < 3) & (m.geom_bodyid >= 1) & (m.geom_bodyid <= 8)] = 1
    track = [m.body(name).id for name in TRACK]
    counts = []
    with mj.Renderer(m, width=960, height=540, max_geom=1000) as ctx:
        if ctx._gl_context:
            ctx._gl_context.make_current()
        ctx.enable_segmentation_rendering()
        for q in states:
            d.qpos[:] = q
            mj.mj_fwdPosition(m, d)
            row = []
            for arm in (1, 0):
                scene.geomgroup[1] = arm
                ctx.update_scene(d, camera="ego_audit", scene_option=scene)
                pixels = ctx.render()[:, :, 0]
                histogram = np.bincount(pixels.ravel() + 1, minlength=m.ngeom + 1)[1:]
                row.append([histogram[m.geom_bodyid == ident].sum() for ident in track])
            counts.append(row)
    counts = np.asarray(counts)
    change = counts[:, 1] - counts[:, 0]
    return dict(
        min_visible_pixels=counts[:, 0].min(0).tolist(),
        frames_losing_pixels_to_arm=(change > 0).sum(0).tolist(),
        max_abs_change_pixels=np.abs(change).max(0).tolist(),
    )


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main(args):
    path = args.audit
    dest = path / "states/iiwa"
    dest.mkdir(parents=True, exist_ok=True)
    summary = dict(
        scope="Two installation diagnostics excluded from the nominal experiment. Same source camera and task path, changed mounting pose and opposing contact assignment.",
        segments="Finite eye-to-center tests against the iiwa collision spheres, across sampled IK postures.",
        visibility="Visible pixels in a paired 960 x 540 segmentation pass with and without the arm. Both passes retain the hand, including self-occlusion.",
        order=TRACK,
        cases=[],
    )
    for i, (yaw, dist) in CASES.items():
        k = keys[i]
        configuration = json.loads((args.episodes / k / "fit.json").read_text())
        statefile = k + "_tripod.npz"
        nominal = np.load(args.states / "iiwa" / statefile)
        elbow = elbow_test(i, configuration, nominal["qpos"])
        alt = dict(settings(i, "iiwa"), flip=0, yaw=yaw, dist=dist)
        result = dynamics.run(i, save=dest, **alt)
        assert result["strict_pass"]
        mount = dict(base=[result["base_x_m"], result["base_y_m"], 0.0], yaw=result["base_yaw_rad"])
        mountfile = path / (k + "_mount.json")
        save(mountfile, mount)
        modified = np.load(dest / statefile)
        assert np.array_equal(modified["phase"], nominal["phase"])
        record = dict(
            id=k,
            mount=mount,
            settings=alt,
            nominal_fixed_base_search=elbow,
            results=result,
            states_sha256=hashlib.sha256((dest / statefile).read_bytes()).hexdigest(),
        )
        for key, opts, s in [("nominal", settings(i, "iiwa"), nominal), ("diagnostic", alt, modified)]:
            record[key] = segmentation(i, configuration, opts, s["qpos"])
        assert not any(record["diagnostic"]["frames_losing_pixels_to_arm"])
        if not args.verify_only:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "studio15/source/render.py"),
                    "--mount",
                    str(mountfile),
                    "--states",
                    str(path / "states"),
                    "--audit",
                    str(path / "stats"),
                    "--episodes",
                    str(args.episodes),
                    "--out",
                    str(args.out),
                    "--robot",
                    "iiwa",
                    str(i),
                ],
                check=True,
            )
        movie = args.out / ("iiwa_" + k + "_ego.mp4")
        cap = cv.VideoCapture(str(movie))
        assert (cap.get(3), cap.get(4), cap.get(5)) == (960, 540, 30)
        n = 0
        while cap.grab():
            n += 1
        cap.release()
        assert n == len(modified["qpos"])
        record["video_sha256"] = hashlib.sha256(movie.read_bytes()).hexdigest()
        print(k, elbow, record["nominal"], record["diagnostic"], flush=True)
        summary["cases"].append(record)
    save(path / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, default=Path("results/hand_runs"))
    p.add_argument("--episodes", type=Path, default=Path("results/extra_bundle"))
    p.add_argument("--out", type=Path, default=Path("results/study15/diagnostic/videos"))
    p.add_argument("--audit", type=Path, default=Path("results/study15/diagnostic"))
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Recompute diagnostic physics and visibility, reuse encoded videos",
    )
    main(p.parse_args())
