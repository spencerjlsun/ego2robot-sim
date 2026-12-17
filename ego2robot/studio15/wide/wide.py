"""Render the complete arm in a stationary workcell using existing Allegro joint logs."""

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio14/hand"))
sys.path.insert(0, str(ROOT / "studio13"))
from convert import add
from experiment import keys, prep, target
from settings import settings

cv.setNumThreads(1)
ANGLES = {
    "panda": [(78, 24), (61, 24), (74, 25), (141, 27), (212, 25)],
    "iiwa": [(229, 25), (215, 22), (224, 24), (141, 27), (299, 25)],
}


def source(robot, i, path):
    k = keys[i]
    args = settings(i, robot)
    tree = prep(i, robot)[0]
    world = tree.find("worldbody")
    if world.find("light") is None:
        for pos, di, col, spec in [
            ([0.15, -0.4, 1], [0.24, 0.46, -1], [0.40, 0.37, 0.34], [0.21, 0.20, 0.19]),
            ([0.74, 0.85, 0.85], [-0.25, -0.85, -0.67], [0.18, 0.22, 0.26], [0.14, 0.18, 0.23]),
            ([0.5, 1, 0.25], [-0.72, -0.11, 0.35], [0.06, 0.08, 0.09], [0.08, 0.09, 0.10]),
        ]:
            add(
                world,
                "light",
                pos=pos,
                dir=di,
                type="directional",
                castshadow="false",
                diffuse=col,
                ambient=[0, 0, 0],
                specular=spec,
            )
    m = target(i, **{key: v for key, v in args.items() if key not in ("K", "F", "shift", "release")})[0]
    states = np.load(path / robot / (k + "_tripod.npz"))["qpos"]
    assert m.nq == 30 and states.shape == (284 if i == 4 else 248, m.nq)
    # Hide the plain support in the RGB pass and use its Z=0 plane in the studio backdrop.
    m.geom_group[m.geom("table").id] = 4
    m.vis.global_.fovy = 32
    m.vis.quality.offsamples = 4
    m.vis.headlight.ambient[:] = [0.425, 0.441, 0.46]
    m.vis.headlight.diffuse[:] = [0.32, 0.31, 0.30]
    m.vis.headlight.specular[:] = [0.22, 0.21, 0.20]
    return m, states


def bounds(m, q):
    """Conservative hull of every visible robot and target geom at every frame."""
    d = mj.MjData(m)
    idx = np.where(m.geom_group < 3)[0]
    bb = m.geom_aabb[idx]
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    local = bb[:, :3, None] + bb[:, 3:, None] * signs.T
    ret = []
    for state in q:
        d.qpos[:] = state
        mj.mj_fwdPosition(m, d)
        pts = (d.geom_xmat[idx].reshape(-1, 3, 3) @ local).transpose(0, 2, 1) + d.geom_xpos[idx, None, :]
        ret.append(pts.reshape(-1, 3))
    return np.asarray(ret)


def camera(m, pts, az, el, H, W):
    th, ph = np.deg2rad([az, el])
    forward = np.array([np.cos(th) * np.cos(ph), np.sin(th) * np.cos(ph), -np.sin(ph)])
    right = np.array([np.sin(th), -np.cos(th), 0])
    up = np.cross(right, forward)
    R = np.stack((right, up, forward))
    # With fixed focal length, the frustum inequalities are linear in the eye position.
    xy = np.einsum("ab,cb->ac", pts.reshape(-1, 3), R)
    assert np.isfinite(xy).all()
    f = 0.5 * H / np.tan(np.deg2rad(m.vis.global_.fovy / 2))
    tangent = np.array([0.45 * W, 0.448 * H]) / f
    depths = xy[:, 2:3] * tangent
    lo = (xy[:, :2] - depths).max(0)
    hi = (xy[:, :2] + depths).min(0)
    zcam = np.min((hi - lo) / (2 * tangent))
    O = R.T @ np.r_[(lo + hi) / 2, zcam]
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = az
    cam.elevation = -el
    cam.distance = xy[:, 2].mean() - zcam
    cam.lookat[:] = O + cam.distance * forward

    def uv(p):
        v = np.einsum("...b,cb->...c", np.asarray(p) - O, R)
        return v[..., :2] * np.array([f, -f]) / v[..., 2:] + [W * 0.5, H * 0.5]

    box = uv(pts)
    edge = np.minimum(box, [W, H] - box).min(1)
    return cam, uv, R, f, O, edge


def backing(m, H, W, R, f, O, uv):
    # The worktop, engraved registration lines and mounting marks are display layers.
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r = R.astype("float32")
    rays = (xx - W * 0.5)[..., None] / f * r[0] - (yy - H * 0.5)[..., None] / f * r[1] + r[2]
    ll = -O[2] / np.minimum(-1e-6, rays[..., 2])
    p = (O + rays * ll[..., None]).astype("float32")
    g = m.geom("table")
    ctr = g.pos[:2]
    low, high = ctr - g.size[:2], ctr + g.size[:2]
    base = m.body(1).pos
    xy = p[:, :, :2]
    # Add a flush apron under any part of the arm mount that overhangs the support.
    lo = np.minimum(low, base[:2] - 0.15)
    hi = np.maximum(high, base[:2] + 0.15)
    z = np.minimum(xy - lo, hi - xy).min(axis=2)
    vign = ((xx - W * 0.5) / W) ** 2 + ((yy - H * 0.45) / H) ** 2
    desk = np.clip(yy / H, 0, 1)
    sky = np.uint8(
        np.clip([217, 228, 229] + desk[..., None] * [-61, -43, -39] - vign[..., None] * 22, 0, 255)
    )
    ramp = 1.0 - 0.12 * (1 - desk) - 0.17 * vign
    radius = np.linalg.norm(p - base, axis=2)
    radial = np.exp(-((radius / 0.115) ** 2)) * 0.17 + np.exp(-((radius / 0.073) ** 2)) * 0.25
    rng = np.random.default_rng(2103)
    grain = rng.normal(0, 0.47, (H, W))
    grid = np.min(np.abs(np.remainder(xy + 0.05, 0.1) - 0.05), axis=2)
    lines = np.clip(1 - grid / 0.0013, 0, 1)
    luma = ramp - radial - lines * 0.026
    # Flat, flush mounting pad in the appearance layer, centered on the original base.
    pad = radius < 0.124
    luma[pad] *= 0.88
    luma[np.abs(radius - 0.124) < 0.0015] *= 0.83
    for th in np.arange(0, 2 * np.pi, np.pi / 4):
        d = np.hypot(p[:, :, 0] - base[0] - 0.109 * np.cos(th), p[:, :, 1] - base[1] - 0.109 * np.sin(th))
        luma[d < 0.0055] *= 0.68
        luma[d < 0.0035] *= 1.30
    top = np.clip(luma[..., None] * [226, 230, 229] + grain[..., None], 0, 255).astype("uint8")
    sky[z >= 0] = top[z >= 0]
    # Taper table edge to matte trim.
    for offset in reversed(range(1, round(H / 30))):
        mask = (z[offset:] < 0) & (z[:-offset] >= 0)
        sky[offset:][mask] = [138, 156, 161] if offset < H / 37 else [91, 111, 116]
    return sky, np.float32(z >= 0), lo, hi


def shadow(m, d, uv, H, W, top):
    # Vary the penumbra with height. Only darken pixels on the horizontal worktop.
    buf = np.zeros((H // 3, W // 3), np.uint8)
    out = np.zeros_like(buf)
    for layer, sig in enumerate([0.004, 0.014, 0.041]):
        buf.fill(0)

        def dab(p, r, level, layer=layer):
            q = np.array(p)
            h = max(0, q[2])
            q[2] = 0
            levels = np.array(
                [1.0 - min(1, max(0, (h - 0.018) / 0.058)), min(1, max(0, (h - 0.128) / 0.104))]
            )
            weights = [levels[0], 1 - sum(levels), levels[1]]
            level = round(level * weights[layer] * (1 - 0.5 * min(h / 0.5, 1)))
            if level <= 0:
                return
            q[:2] += np.array([0.20, 0.34]) * h
            s = uv([q, q + [0.01, 0, 0], q + [0, 0.01, 0]]) / 3
            a, b = np.linalg.svd((s[1:] - s[0]) / 0.01, compute_uv=False)
            cv.ellipse(
                buf,
                tuple(np.rint(s[0]).astype("int32")),
                (max(1, round(r * a)), max(1, round(r * b))),
                0,
                0,
                360,
                level,
                -1,
                cv.LINE_AA,
            )

        for j in range(1, 9):
            p = d.xipos[j]
            pp = d.xipos[max(1, j - 1)]
            for a in np.linspace(0, 1, 4):
                dab(p * a + (1 - a) * pp, 0.073 if j < 7 else 0.061, 42)
        for j in range(9, 30):
            dab(d.xipos[j], 0.055 if j == 9 else 0.018, 45)
        for j in np.where((m.geom_bodyid == 30) | (m.geom_bodyid == 31))[0]:
            if not m.geom_contype[j]:
                continue
            p = d.geom_xpos[j]
            R = d.geom_xmat[j].reshape(3, 3)
            r = m.geom_size[j]
            if m.geom_type[j] == mj.mjtGeom.mjGEOM_CYLINDER:
                dab(p, r[0], 50)
            else:
                k = np.argmax(r)
                for u in np.linspace(-0.94, 0.94, 5):
                    dab(
                        p + R[:, k] * r[k] * u,
                        max(0.007, np.partition(r, 1)[1]),
                        57 if m.geom_bodyid[j] == 31 else 32,
                    )
        blur = cv.GaussianBlur(buf, (0, 0), sig * H / 3)
        out = cv.add(out, blur)
    return np.uint8(255 - cv.resize(out, (W, H)) * top)


def render(robot, i, src, preview, az, el, out, D):
    start = time.time()
    m, states = source(robot, i, src)
    k = keys[i]
    name = robot + "_" + k
    d = mj.MjData(m)
    H, W = (216, 384) if preview else (720, 1280)
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    pts = bounds(m, states)
    demos = []
    visible = []
    if not preview:
        writer = ff.write_frames(
            str(out / (name + "_wide.mp4")),
            (W, H),
            fps=30,
            macro_block_size=1,
            codec="libx264",
            pix_fmt_in="rgb24",
            quality=None,
            output_params=["-threads", "2", "-preset", "fast", "-crf", "15", "-movflags", "+faststart"],
        )
        writer.send(None)
    with mj.Renderer(m, width=W, height=H, max_geom=1000) as ctx:
        if ctx._gl_context:
            ctx._gl_context.make_current()
        ctx._mjr_context.readPixelFormat = 0x1908  # GL_RGBA
        buffer = np.empty((H, W, 4), np.uint8)
        base = m.body(1).pos[:2]
        goal = m.body("obj_target").pos[:2]
        ori = (goal + states[0, 23:25]) * 0.5 - base
        alpha = np.degrees(np.arctan2(ori[1], ori[0]))
        choices = [int(round(alpha + d)) % 360 for d in [75, 95, 115, -75, -95, -115]]
        for azimuth in choices if preview else [az]:
            cam, uv, R, f, O, edge = camera(m, pts[::5] if preview else pts, azimuth, el, H, W)
            bg, top, _, _ = backing(m, H, W, R, f, O, uv)
            selected = [44, 105, 173] if i < 4 else [44, 128, 210]
            row = []
            for j in selected if preview else range(len(states)):
                d.qpos[:] = states[j]
                mj.mj_fwdPosition(m, d)
                ctx.update_scene(d, camera=cam, scene_option=opt)
                mj.mjr_render(ctx._rect, ctx.scene, ctx._mjr_context)
                mj.mjr_readPixels(buffer, None, ctx._rect, ctx._mjr_context)
                rgba = cv.flip(buffer, 0)
                alpha = cv.extractChannel(rgba, 3)
                x, y, w, h = cv.boundingRect(alpha)
                visible.append([x, y, W - x - w, H - y - h])
                im = cv.cvtColor(rgba, cv.COLOR_RGBA2RGB)
                shade = shadow(m, d, uv, H, W, top)
                bk = cv.multiply(bg, cv.cvtColor(shade, cv.COLOR_GRAY2RGB), scale=1 / 255)
                im = cv.add(
                    im, cv.multiply(bk, cv.cvtColor(255 - alpha, cv.COLOR_GRAY2RGB), scale=1 / 255)
                )
                if not preview:
                    writer.send(im)
                    if j in selected:
                        cv.imwrite(str(D / (name + "_%03d.png" % j)), im[:, :, ::-1])
                if preview:
                    cv.putText(
                        im,
                        str(azimuth),
                        (8, 22),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (45, 58, 63),
                        1,
                        cv.LINE_AA,
                    )
                    row.append(im.copy())
            if preview:
                demos.append(np.hstack(row))
    if not preview:
        writer.close()
        video = out / (name + "_wide.mp4")
        v = cv.VideoCapture(str(video))
        assert v.get(5) == 30 and (v.get(3), v.get(4)) == (W, H)
        n = 0
        while v.grab():
            n += 1
        v.release()
        assert n == len(states)
        margins = np.min(visible, axis=0)
        print(name, n, margins, edge.min(0), round(time.time() - start, 2), flush=True)
        assert min(margins) > 8 and edge.min() > 20
        cfg = dict(
            id=k,
            robot=robot,
            n=n,
            hz=30,
            azimuth_deg=az,
            elevation_deg=el,
            lookat=cam.lookat.tolist(),
            distance_m=cam.distance,
            eye=O.tolist(),
            vertical_fov_deg=m.vis.global_.fovy,
            base_xyz=m.body(1).pos.tolist(),
            bounds_xy_min_px=edge.min(0).tolist(),
            alpha_margins_ltrb_px=margins.tolist(),
            qpos_sha256=hashlib.sha256(np.ascontiguousarray(states).tobytes()).hexdigest(),
            video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            wall_s=time.time() - start,
        )
        (D / (name + ".json")).write_text(json.dumps(cfg, indent=2) + "\n")
    if preview:
        cv.imwrite(str(D / (name + "_choices.jpg")), np.vstack(demos)[:, :, ::-1])
        print(name, choices, round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, default=Path("results/hand_runs"))
    p.add_argument("--out", type=Path, default=Path("results/study15/videos"))
    p.add_argument("--audit", type=Path, default=Path("results/study15/wide"))
    p.add_argument("--preview", action="store_true")
    p.add_argument("--robot", choices=list(ANGLES))
    p.add_argument("tasks", type=int, nargs="*")
    args = p.parse_args()
    for folder in (args.out, args.audit):
        folder.mkdir(parents=True, exist_ok=True)
    for r in [args.robot] if args.robot else ANGLES:
        for i in args.tasks or range(5):
            render(r, i, args.states, args.preview, *ANGLES[r][i], args.out, args.audit)
