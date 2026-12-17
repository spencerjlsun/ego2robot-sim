"""Render both Allegro installations through the fitted source camera.
This is a read-only replay. The last seven qpos entries are the simulated payload.
"""

from pathlib import Path
import sys, time, json, csv, argparse
import cv2 as cv, numpy as np, mujoco as mj, imageio_ffmpeg as ff
from scipy.spatial.transform import Rotation as Rot

R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "studio14/hand"), str(R / "studio13")]
from experiment import prep, target, keys
from settings import settings
from convert import add, specs, quat
from copy import deepcopy

cv.setNumThreads(1)


def read(p):
    return json.loads(p.read_text())


def video(dst):
    it = ff.write_frames(
        str(dst),
        (960, 540),
        fps=30,
        macro_block_size=1,
        pix_fmt_in="rgb24",
        codec="libx264",
        quality=None,
        output_params=["-threads", "2", "-preset", "veryfast", "-crf", "17", "-movflags", "+faststart"],
    )
    it.send(None)
    return it


def render(i, robot, args):
    begin = time.perf_counter()
    k = keys[i]
    p = args.episodes / k
    tag = robot + "_" + k
    dst = args.out
    dst.mkdir(exist_ok=True, parents=True)
    args.audit.mkdir(exist_ok=True, parents=True)
    saved = args.states / robot / (k + "_tripod.npz")
    motion = dict(np.load(saved))
    qpos = motion["qpos"]
    phase = motion["phase"]
    n = len(qpos)
    data = np.load(p / "state.npz")
    assert n == len(data["src"]) and np.array_equal(data["phase"], phase)
    plate = cv.imread(str(args.plates / (k + "_plate.png")))[:, :, ::-1].copy()
    corrected = cv.imread(str(args.plates / (k + "_mask.png")), 0) > 0
    c = read(p / "fit.json")
    K, A, t = (np.asarray(c[x]) for x in ("K", "R", "t"))
    options = {x: v for x, v in settings(i, robot).items() if x not in ("K", "F", "shift", "release")}
    if args.mount:
        xyw = read(args.mount)
        options["station"] = (np.array(xyw["base"]), xyw["yaw"])
    ref = target(i, **options)[0]
    base = ref.body(1).pos.copy()
    tree = deepcopy(prep(i, robot)[0])
    world = tree.find("worldbody")
    mount = world.find("body")
    mount.set("pos", " ".join(map(str, base)))
    mount.set("quat", " ".join(map(str, ref.body(1).quat)))
    # Non-colliding visual mounting foot, outside the contact simulation.
    if ((robot == "panda" and i in (1, 2, 3)) or (robot == "iiwa" and i in (1, 3))) and not args.mount:

        def support(kind, z, sz, rgb, xy=(0, 0)):
            add(
                world,
                "geom",
                type=kind,
                pos=base + [*xy, z],
                size=sz,
                rgba=[*rgb, 1],
                contype=0,
                conaffinity=0,
                group=2,
            )

        support("cylinder", 0.001, [0.114, 0.006], [0.18, 0.2, 0.23])
        support("cylinder", 0.007, [0.09, 0.005], [0.23, 0.25, 0.29])
        for theta in np.arange(8) * np.pi / 4:
            support(
                "cylinder",
                0.009,
                [0.005, 0.003],
                [0.6, 0.63, 0.68],
                (0.101 * np.cos(theta), 0.101 * np.sin(theta)),
            )
        if robot == "panda" and i == 2:
            support("cylinder", -0.073, [0.082, 0.074], [0.19, 0.22, 0.25])
            support("cylinder", -0.145, [0.103, 0.008], [0.13, 0.15, 0.17])
        if robot == "panda" and i == 1:
            support("cylinder", -0.024, [0.084, 0.024], [0.19, 0.22, 0.25])

    add(
        world,
        "camera",
        name="registered",
        pos=-A.T @ t,
        quat=quat(Rot.from_matrix((np.diag([1, -1, -1]) @ A).T)),
        fovy=np.rad2deg(2 * np.arctan(270 / K[0, 0])),
    )
    add(
        world,
        "light",
        pos=[0.1, 0.1, 1.3],
        dir=[0.12, -0.16, -1],
        type="directional",
        castshadow="true",
        diffuse=[0.39, 0.36, 0.31],
        specular=[0.1, 0.1, 0.09],
    )
    add(
        world,
        "light",
        pos=[0.2, 0.3, 0.8],
        dir=[0.1, -0.9, -0.3],
        type="directional",
        castshadow="false",
        diffuse=[0.14, 0.14, 0.14],
        specular=[0.04, 0.04, 0.04],
    )
    from xml.etree import ElementTree as ET

    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    assert m.nq == ref.nq == 30
    assert np.allclose(m.body_pos, ref.body_pos) and np.allclose(m.body_quat, ref.body_quat)
    d = mj.MjData(m)
    m.vis.map.znear = 0.002
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 540
    m.vis.quality.offsamples = 4
    m.vis.quality.shadowsize = 1536
    m.vis.headlight.ambient[:] = [0.46, 0.45, 0.43]
    m.vis.headlight.diffuse[:] = [0.22, 0.22, 0.22]
    m.vis.headlight.specular[:] = [0.09, 0.09, 0.09]
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    tags = np.ones(m.ngeom + 1, np.int32)
    tags[m.geom("table").id] = 0
    for a in range(m.ngeom):
        if m.geom_bodyid[a] == m.body("obj_target").id:
            tags[a] = 0
        if m.geom_bodyid[a] == m.body("obj_load").id:
            tags[a] = 2
    tags[-1] = 0

    def uv(pos):
        v = K @ (A @ pos + t)
        return v[:2] / v[2]

    color = np.array(
        [[1, 0.91, 0.80], [0.99, 0.92, 0.80], [1, 0.91, 0.82], [0.96, 0.88, 0.78], [0.84, 0.96, 0.98]]
    )[i]
    shade = np.broadcast_to(color, (540, 960, 3)).astype("float32")

    # Direction and intensity of each source's ambient light.
    def project(P):
        return np.einsum("ij,...j->...i", K, np.einsum("ij,...j->...i", A, P) + t)

    footshade = np.zeros((270, 480), np.uint8)
    if robot == "panda" and i in (1, 2, 3) or robot == "iiwa" and i in (1, 3):
        feet = base.copy()
        if robot == "panda" and i == 2:
            feet[2] = -0.15
        if robot == "panda" and i == 1:
            feet[2] = -0.05
        ring = project(
            feet + [[0.13 * np.cos(th), 0.13 * np.sin(th), 0] for th in np.linspace(0, 2 * np.pi, 28)]
        )
        if np.all(ring[:, 2] > 0.08):
            cv.fillConvexPoly(footshade, (ring[:, :2] / ring[:, 2:3] * 0.5).round().astype("int32"), 85)

    sel = [0, 43, 76, 123 if i == 4 else 105, 159, 208, n - 1]
    if not args.preview:
        stream = video(dst / (tag + "_ego.mp4"))
    tiles = []
    metrics = []
    # Occlude the payload at the front lip without replacing the photographed container.
    front = np.zeros((540, 960), np.uint8)
    if i == 2:
        cv.fillPoly(front, [np.int32([[551, 358], [757, 402], [753, 430], [548, 381]])], 255)
    if i == 3:
        cv.fillPoly(front, [np.int32([[420, 325], [604, 311], [594, 345], [424, 358]])], 255)
    with mj.Renderer(m, width=960, height=540, max_geom=1000) as ctx:
        if ctx._gl_context:
            ctx._gl_context.make_current()
        buf = np.empty_like(plate)
        seg = np.empty_like(buf)
        depth = np.empty((540, 960), np.float32)
        near, far = m.stat.extent * np.array([m.vis.map.znear, m.vis.map.zfar])
        view0 = Rot.from_quat(np.roll(qpos[0, 26:30], -1)).as_matrix()
        eye0 = (-A.T @ t - qpos[0, 23:26]) @ view0
        angle0 = np.arctan2(eye0[1], eye0[0])

        sticker = cv.imread(str(args.plates / "bottle_label.png"))[:, :, ::-1].copy() if i == 4 else None
        for j in sel if args.preview else range(n):
            d.qpos[:] = qpos[j]
            mj.mj_fwdPosition(m, d)
            assert np.allclose(d.body("tool_palm").xpos, motion["palm"][j], atol=2e-5)
            ctx.update_scene(d, camera=0, scene_option=opt)
            world = ctx.scene
            mj.mjr_render(ctx._rect, world, ctx._mjr_context)
            mj.mjr_readPixels(buf, depth if i == 4 else None, ctx._rect, ctx._mjr_context)
            im = cv.flip(buf, 0)
            world.flags[mj.mjtRndFlag.mjRND_SEGMENT] = 1
            world.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = 1
            for geom in world.geoms[: world.ngeom]:
                geom.segid = int(tags[geom.objid]) - 1
            mj.mjr_render(ctx._rect, world, ctx._mjr_context)
            mj.mjr_readPixels(seg, None, ctx._rect, ctx._mjr_context)
            world.flags[mj.mjtRndFlag.mjRND_SEGMENT] = 0
            world.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = 0
            ids = seg[::-1, :, 0].copy()
            obj = d.body("obj_load")
            origin = obj.xpos
            rot = obj.xmat.reshape(3, 3)
            ctr = origin + rot[:, 2] * (specs[i][9][2] / 2 if i != 4 else 0.1)
            hand = motion["center"][j]
            shadow = footshade.copy()

            def cast(x, y, h, a, b, val):
                pt = np.round(uv([x + h * 0.16, y + h * 0.08, 0.002]) * 0.5).astype(int)
                cv.ellipse(shadow, pt, (a, b), 0, 0, 360, int(val), -1, 16)

            cast(*hand, 36, 18, 20 + 24 * np.clip(1 - hand[2] / 0.18, 0, 1))
            for part in ["tool_palm", "tool_ff_tip", "tool_mf_tip", "tool_th_tip"]:
                point = d.body(part).xpos
                if 0.005 < point[2] < 0.32:
                    radius = 32 if part == "tool_palm" else 15
                    cast(*point, radius, radius * 2 // 3, 16 + 60 * np.clip(1 - point[2] / 0.20, 0, 1))
            axis = rot[:, 2] if i == 4 else rot[:, 0]
            for s in np.linspace(-0.38, 0.38, 9):
                anchor = ctr + s * specs[i][9][0] * axis
                cast(
                    *anchor,
                    [14, 11, 12, 12, 26][i],
                    [10, 10, 9, 9, 20][i],
                    11 + 60 * np.clip(1 - (anchor[2] - 0.018) / 0.115, 0, 1),
                )
            pen = cv.resize(cv.GaussianBlur(shadow, (0, 0), 5), (960, 540))
            pen[front > 0] = 0
            back = cv.multiply(plate, cv.cvtColor(255 - pen, cv.COLOR_GRAY2RGB), scale=1 / 255)
            im = cv.multiply(im, shade, dtype=cv.CV_8U)
            im = cv.convertScaleAbs(im, alpha=[0.89, 0.88, 0.85, 0.86, 0.98][i], beta=[4, 3, 5, 4, 4][i])
            if i == 4:
                cv.copyTo(cv.addWeighted(im, 0.84, back, 0.16, -4), np.uint8(ids == 2), im)
                # Transport a cylindrical swatch from the original bottle. Duplicate the
                # front label on the hidden side, fading toward each tangent.
                yy, xx = np.where(ids == 2)
                if len(xx):
                    a = depth[539 - yy, xx]
                    z = near * far / (a * (far - near) + near)
                    rays = np.einsum(
                        "ni,ji->nj", np.column_stack([xx, yy, np.ones(len(xx))]), np.linalg.inv(K)
                    )
                    local = np.einsum("ni,ij->nj", rays * z[:, None] - t, A)
                    rel = np.einsum("ni,ij->nj", local - origin, rot)
                    assert np.isfinite(rel).all()
                    b = np.arctan2(rel[:, 1], rel[:, 0]) - angle0
                    b = (b + np.pi / 2) % np.pi - np.pi / 2
                    axial = rel[:, 2]
                    keep = (axial > 0.067) & (axial < 0.138) & (abs(b) < 1.26)
                    if keep.any():
                        b = b[keep]
                        xx = xx[keep]
                        yy = yy[keep]
                        axial = axial[keep]
                        points = np.column_stack(
                            [0.030 * np.cos(b + angle0), 0.030 * np.sin(b + angle0), axial]
                        )
                        pixels = project(np.einsum("ni,ji->nj", points, view0) + qpos[0, 23:26])
                        assert np.isfinite(pixels).all()
                        uvxy = pixels[:, :2] / pixels[:, 2, None]
                        tex = sticker[
                            np.clip(uvxy[:, 1].round().astype(int), 0, 539),
                            np.clip(uvxy[:, 0].round().astype(int), 0, 959),
                        ]
                        a = (np.clip((1.26 - abs(b)) * 3.5, 0, 1) * 0.82)[:, None]
                        im[yy, xx] = np.uint8(im[yy, xx] * (1 - a) + a * tex)
                ids[:, :120] = 0
                ids[:, 840:] = 0
                back[:, :120] = back[:, 840:] = [19, 39, 36]
            if origin[2] < 0.068 and np.linalg.norm(origin[:2] - np.array(c["goal"][:2])) < 0.084:
                ids[(front > 0) & (ids == 2)] = 0
            cv.copyTo(back, np.uint8(ids == 0), im)
            cv.copyTo(cv.GaussianBlur(im, (3, 3), 0.86 if i < 4 else 1.2), np.uint8(ids > 0), im)

            roi = np.s_[:, 120:840] if i == 4 else np.s_[:, :]
            rr = ids[roi]
            iy, ix = np.where(ids == 2)
            retained = float(((ids == 0) & ~corrected & (pen == 0))[roi].mean())
            metrics.append(
                dict(
                    id=k,
                    robot=robot,
                    frame=j,
                    source=int(data["src"][j]),
                    phase=str(phase[j]),
                    load_px=len(ix),
                    arm_px=int((rr == 1).sum()),
                    retained=retained,
                    load_u=float(ix.mean()) if len(ix) else None,
                    load_v=float(iy.mean()) if len(iy) else None,
                )
            )
            if j in sel:
                tiles.append(cv.resize(im[:, :, ::-1], (352, 198)))
            if not args.preview:
                stream.send(np.ascontiguousarray(im))
    if not args.preview:
        stream.close()
        with (args.audit / (tag + ".csv")).open("w", newline="") as file:
            w = csv.DictWriter(file, fieldnames=list(metrics[0]))
            w.writeheader()
            w.writerows(metrics)
    cv.imwrite(str(args.audit / (tag + ".jpg")), np.hstack(tiles), [1, 95])
    print(
        tag,
        len(metrics),
        [r["load_px"] for r in metrics if r["frame"] in sel],
        round(time.perf_counter() - begin, 2),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states", type=Path, default=R / "results/hand_runs")
    cli.add_argument("--episodes", type=Path, default=R / "results/extra_bundle")
    cli.add_argument("--plates", type=Path, default=Path(__file__).resolve().parent / "plates")
    cli.add_argument("--out", type=Path, default=R / "results/study15/videos")
    cli.add_argument("--audit", type=Path, default=R / "results/study15/source")
    cli.add_argument("--preview", action="store_true")
    cli.add_argument(
        "--mount", type=Path, help="Diagnostic alternative only, use a separate output directory."
    )
    cli.add_argument("--robot", choices=["iiwa", "panda"], required=True)
    cli.add_argument("tasks", nargs="*", type=int)
    args = cli.parse_args()
    for i in args.tasks or range(5):
        render(i, args.robot, args)
