"""Paired human, registered-view and workcell movies from the same saved state array."""

from convert import *
from programs import get_frames
import cv2 as cv, imageio_ffmpeg as ff

cv.setNumThreads(1)
BASE = Path(os.getenv("E2R_PLATES", R / "lab13/sources"))
WEB = Path(os.getenv("E2R_WEB", R.parents[1] / "outputs/Ego2Robot_Study13/docs"))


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


def run(i, preview=False):
    begin = time.perf_counter()
    k = keys[i]
    p = OUT / "episodes" / k
    dst = WEB / "media" / k
    dst.mkdir(parents=True, exist_ok=True)
    data = np.load(p / "state.npz")
    qpos = data["qpos"]
    n = len(qpos)
    raw, hz = get_frames(INPUT, k)
    plate = cv.imread(str(BASE / (k + "_plate.png")))[:, :, ::-1].copy()
    corrected = cv.imread(str(BASE / (k + "_mask.png")), 0) > 0
    c = read(p / "fit.json")
    K, A, t = (np.asarray(c[x]) for x in ("K", "R", "t"))
    m = mj.MjModel.from_xml_path(str(p / "scene.xml"))
    d = mj.MjData(m)
    m.cam_pos[0] = -A.T @ t
    m.cam_quat[0] = quat(Rot.from_matrix((np.diag([1, -1, -1]) @ A).T))
    m.cam_fovy[0] = np.rad2deg(2 * np.arctan(270 / K[0, 0]))
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 540
    m.vis.quality.offsamples = 4
    m.vis.quality.shadowsize = 1536
    m.vis.headlight.ambient[:] = [0.53, 0.51, 0.50]
    m.vis.headlight.diffuse[:] = [0.38, 0.37, 0.36]
    m.vis.headlight.specular[:] = [0.13, 0.13, 0.13]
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

    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    mid = (np.array(c["initial"]) + c["goal"]) * 0.5
    cam.lookat[:] = 0.57 * mid + 0.43 * np.asarray(c["mount"]["translation_xyz"]) + [0, 0, 0.235]
    cam.distance = 1.64
    cam.azimuth = 16 if c["mount"]["translation_xyz"][1] < 0 else -16
    cam.elevation = -33
    m.vis.global_.fovy = 40
    wall = np.uint8(np.linspace([193, 211, 210], [111, 139, 145], 540))[:, None, :]
    color = np.array(
        [[1, 0.91, 0.80], [0.99, 0.92, 0.80], [1, 0.91, 0.82], [0.96, 0.88, 0.78], [0.84, 0.96, 0.98]]
    )[i]
    shade = np.broadcast_to(color, (540, 960, 3)).astype("float32")
    poster = np.where(data["phase"] == "turn")[0] if i == 4 else np.where(data["phase"] == "transfer")[0]
    poster = int(poster[int(len(poster) * 0.48)])
    sel = [0, 44, poster, int(np.where(data["phase"] == "release")[0][0]), n - 1]
    if not preview:
        streams = [video(dst / (name + ".mp4")) for name in ["human", "ego", "wide"]]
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
        view0 = Rot.from_quat(np.roll(qpos[0, 12:16], -1)).as_matrix()
        eye0 = (-A.T @ t - qpos[0, 9:12]) @ view0
        angle0 = np.arctan2(eye0[1], eye0[0])
        sticker = raw[0][:, :, ::-1].copy()
        for j in sel if preview else range(n):
            d.qpos[:] = qpos[j]
            mj.mj_fwdPosition(m, d)
            ctx.update_scene(d, camera=cam, scene_option=opt)
            wide = ctx.render()
            cv.copyTo(np.broadcast_to(wall, wide.shape), cv.inRange(wide, (0, 0, 0), (0, 0, 0)), wide)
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
            hand = d.site("tcp").xpos
            shadow = np.zeros((270, 480), np.uint8)

            def cast(x, y, h, a, b, val):
                pt = np.round(uv([x + h * 0.16, y + h * 0.08, 0.002]) * 0.5).astype(int)
                cv.ellipse(shadow, pt, (a, b), 0, 0, 360, int(val), -1, 16)

            cast(*hand, 36, 18, 15 + 24 * np.clip(1 - hand[2] / 0.18, 0, 1))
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
            if i == 4:
                cv.copyTo(cv.addWeighted(im, 0.84, back, 0.16, -4), np.uint8(ids == 2), im)
                # Transport a cylindrical swatch from the original bottle. Duplicate the
                # front label on the hidden side, fading toward each tangent.
                yy, xx = np.where(ids == 2)
                if len(xx):
                    a = depth[539 - yy, xx]
                    z = near * far / (a * (far - near) + near)
                    local = (
                        (np.column_stack([xx, yy, np.ones(len(xx))]) @ np.linalg.inv(K).T) * z[:, None] - t
                    ) @ A
                    rel = (local - origin) @ rot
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
                        pixels = ((points @ view0.T + qpos[0, 9:12]) @ A.T + t) @ K.T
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
            cv.copyTo(cv.GaussianBlur(im, (3, 3), 0.69 if i < 4 else 1.05), np.uint8(ids > 0), im)
            human = raw[int(data["src"][j])][:, :, ::-1].copy()
            if i == 4:
                human[:, :120] = human[:, 840:] = [19, 39, 36]
            region = np.s_[:, 120:840] if i == 4 else np.s_[:, :]
            metrics.append(
                dict(
                    frame=j,
                    source=int(data["src"][j]),
                    payload_px=int((ids == 2).sum()),
                    uv=uv(ctr),
                    retained=float(((ids == 0) & ~corrected & (pen == 0))[region].mean()),
                )
            )
            if j in sel:
                tiles.append(
                    np.hstack(
                        [
                            cv.resize(a[:, :, ::-1], (402, 226), interpolation=cv.INTER_AREA)
                            for a in [human, im, wide]
                        ]
                    )
                )
            if not preview:
                if j == poster:
                    cv.imwrite(str(dst / "main.webp"), im[:, :, ::-1], [64, 92])
                    cv.imwrite(str(dst / "source.webp"), human[:, :, ::-1], [64, 92])
                for s, u in zip(streams, [human, im, wide]):
                    s.send(u)
    cv.imwrite(str(p / "review.jpg"), np.vstack(tiles), [1, 94])
    if not preview:
        for s in streams:
            s.close()
        dump(
            p / "render.json",
            dict(
                elapsed_s=time.perf_counter() - begin,
                poster=poster,
                source_fraction=np.mean([v["retained"] for v in metrics]),
                frames=metrics,
            ),
        )
    print(k, n, round(time.perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key.isdigit():
            run(int(key), "--preview" in sys.argv)
