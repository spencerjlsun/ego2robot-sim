"""Measure the visible payload silhouette with the published camera and lip masks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studio13"))
from convert import *
import cv2 as cv, imageio_ffmpeg as ff

cv.setNumThreads(1)


OUT = Path(os.getenv("E2R_EGO5", R / "lab13/Ego5"))


def measure(i, k):
    p = OUT / k
    qpos = np.load(p / "state.npz")["qpos"]
    metrics = read(p / "render.json")["frames"]
    rows = []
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

    front = np.zeros((540, 960), np.uint8)
    if i == 2:
        cv.fillPoly(front, [np.int32([[551, 358], [757, 402], [753, 430], [548, 381]])], 255)
    if i == 3:
        cv.fillPoly(front, [np.int32([[420, 325], [604, 311], [594, 345], [424, 358]])], 255)
    with mj.Renderer(m, width=960, height=540, max_geom=1000) as ctx:
        if ctx._gl_context:
            ctx._gl_context.make_current()

        seg = np.empty((540, 960, 3), np.uint8)
        for j, q in enumerate(qpos):
            d.qpos[:] = q
            mj.mj_fwdPosition(m, d)
            ctx.update_scene(d, camera=0, scene_option=opt)
            world = ctx.scene
            world.flags[mj.mjtRndFlag.mjRND_SEGMENT] = 1
            world.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = 1
            for geom in world.geoms[: world.ngeom]:
                geom.segid = int(tags[geom.objid]) - 1
            mj.mjr_render(ctx._rect, world, ctx._mjr_context)
            mj.mjr_readPixels(seg, None, ctx._rect, ctx._mjr_context)
            world.flags[mj.mjtRndFlag.mjRND_SEGMENT] = 0
            world.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = 0
            ids = seg[::-1, :, 0].copy()

            origin = q[9:12]
            if i == 4:
                ids[:, :120] = 0
                ids[:, 840:] = 0
            if origin[2] < 0.068 and np.linalg.norm(origin[:2] - np.array(c["goal"][:2])) < 0.084:
                ids[(front > 0) & (ids == 2)] = 0

            y, x = np.where(ids == 2)
            rows.append(
                [
                    j,
                    metrics[j]["source"],
                    len(x),
                    float(x.mean()) if len(x) else None,
                    float(y.mean()) if len(x) else None,
                ]
            )
    print(k, max(abs(r[2] - f["payload_px"]) for r, f in zip(rows, metrics)), flush=True)
    return rows


if __name__ == "__main__":
    start = time.time()
    a = {k: measure(i, k) for i, k in enumerate(keys)}
    dump(R / "lab14/tables/scale/silhouettes.json", a)
    print(time.time() - start)
