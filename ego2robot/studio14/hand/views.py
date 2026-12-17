"""Render saved force-transfer states without changing their geometry or clock."""

import sys
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from experiment import keys, prep, target
from scipy.spatial.transform import Rotation as Rot
from settings import settings


def render(i, robot, root, angle=None):
    from convert import add

    preview = angle is None
    options = settings(i, robot)
    tree = prep(i, robot)[0]
    world = tree.find("worldbody")
    if not len(world.findall("light")):
        add(
            world,
            "light",
            pos=[0.3, -0.4, 1.4],
            dir=[0.05, 0.3, -1],
            type="directional",
            castshadow="true",
            diffuse=[0.36, 0.34, 0.32],
            ambient=[0.07, 0.07, 0.07],
            specular=[0.14, 0.14, 0.14],
        )
        add(
            world,
            "light",
            pos=[-0.4, 0.8, 0.5],
            dir=[1, -0.75, -0.55],
            type="directional",
            castshadow="false",
            diffuse=[0.22, 0.23, 0.24],
            specular=[0.12, 0.13, 0.16],
        )
    m = target(i, **{k: v for k, v in options.items() if k not in ["K", "F", "shift", "release"]})[0]
    d = mj.MjData(m)
    m.geom_rgba[m.geom("table").id, :] = [0.71, 0.76, 0.76, 1]
    a = np.load(root / robot / (keys[i] + "_tripod.npz"))
    states = a["qpos"]
    h, w = (270, 480) if preview else (720, 1280)
    m.vis.global_.offwidth = w
    m.vis.global_.offheight = h
    m.vis.quality.offsamples = 4
    m.vis.quality.shadowsize = 2048
    m.vis.headlight.ambient[:] = [0.40, 0.41, 0.42]
    m.vis.headlight.diffuse[:] = [0.30, 0.31, 0.32]
    m.vis.headlight.specular[:] = [0.20, 0.20, 0.20]
    opts = mj.MjvOption()
    opts.geomgroup[3:] = 0
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    goal = m.body("obj_target").pos.copy()
    origin = states[0, 23:26].copy()
    if i == 4:
        origin += Rot.from_quat(np.roll(states[0, 26:], -1)).apply([0, 0, 0.105])
    cam.lookat[:] = (goal + origin) / 2
    cam.lookat[2] = 0.104 if i != 4 else 0.139
    cam.distance = 0.535 if i != 4 else 0.63
    cam.elevation = -19 if i != 4 else -15
    dst = root / (robot + "_" + keys[i])
    if not preview:
        writer = ff.write_frames(
            str(dst) + ".mp4",
            (w, h),
            fps=30,
            macro_block_size=1,
            codec="libx264",
            pix_fmt_in="rgb24",
            quality=None,
            output_params=[
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
            ],
        )
        writer.send(None)
    frames = []
    sample = [43, 105, 188] if i != 4 else [43, 123, 244]
    with mj.Renderer(m, width=w, height=h, max_geom=1000) as ctx:
        if ctx._gl_context:
            ctx._gl_context.make_current()
        for az in range(0, 360, 45) if preview else [angle]:
            cam.azimuth = az
            row = []
            for j in sample if preview else range(len(states)):
                d.qpos[:] = states[j]
                mj.mj_fwdPosition(m, d)
                ctx.update_scene(d, camera=cam, scene_option=opts)
                im = ctx.render()
                im[(im == 0).all(axis=2)] = [209, 221, 222]
                if preview:
                    row.append(im)
                else:
                    writer.send(im)
                    if j in sample:
                        cv.imwrite(str(dst) + f"_{j}.png", im[:, :, ::-1])
            if preview:
                frames.append(np.hstack(row))
    if preview:
        cv.imwrite(str(dst) + ".jpg", cv.resize(np.vstack(frames)[:, :, ::-1], (1008, 1512)))
    else:
        writer.close()


if __name__ == "__main__":
    render(
        int(sys.argv[2]), sys.argv[1], Path(sys.argv[3]), None if len(sys.argv) == 4 else int(sys.argv[4])
    )
