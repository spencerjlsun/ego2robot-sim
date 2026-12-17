"""Show the fixed wrist mapping and tripod mapping for an identical kinematic target."""

from run import Path, Clip, configure, mj, np, argparse, write
import cv2
import itertools

CASE = "dice-15494"
FRAME = 98


def geoms(m):
    thumb = next(
        x
        for x, b in enumerate(m.geom_bodyid)
        if m.body(b).name.endswith("tool_th_proximal") and m.geom_contype[x]
    )
    wrist = next(
        x for x, b in enumerate(m.geom_bodyid) if m.body(b).name.endswith("link7") and m.geom_contype[x]
    )
    assert m.geom_type[thumb] == mj.mjtGeom.mjGEOM_BOX and m.geom_type[wrist] == mj.mjtGeom.mjGEOM_SPHERE
    return thumb, wrist


def render(work, out, preview):
    out.mkdir(exist_ok=True, parents=True)
    configure(work / "iiwa_allegro.xml")
    c = Clip(work / "index" / CASE)
    c.use("iiwa_allegro")
    m = c.s.model
    d = mj.MjData(m)
    direct = np.load(work / "states" / f"{CASE}_iiwa_allegro.npz")["fixed_qpos"]
    tripod = np.load(work / "states" / f"{CASE}_iiwa_allegro_tripod.npz")["qpos"]
    thumb, wrist = geoms(m)
    w, h = (400, 320) if preview else (1600, 1280)
    m.vis.global_.offwidth = w
    m.vis.global_.offheight = h
    m.vis.global_.fovy = 33.0
    m.vis.quality.offsamples = 4
    m.vis.quality.shadowsize = 2048
    m.vis.headlight.ambient[:] = [0.55, 0.56, 0.57]
    m.vis.headlight.diffuse[:] = [0.42, 0.42, 0.43]
    m.vis.headlight.specular[:] = [0.19, 0.2, 0.2]
    m.geom_rgba[m.geom("table").id, :] = [0.86, 0.89, 0.91, 1]
    m.geom_rgba[m.geom("floor").id, :] = [0.86, 0.89, 0.91, 1]
    opts = mj.MjvOption()
    opts.geomgroup[3:] = 0
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    target = c.xyz[FRAME, 0]
    camera.lookat[:] = target + [0.053, 0.024, 0.10]
    camera.distance = 0.655
    camera.elevation = -6
    m.vis.map.znear = 0.001
    examples = []
    profiles = {}
    with mj.Renderer(m, width=w, height=h, max_geom=1000) as ctx:
        if ctx._gl_context:
            ctx._gl_context.make_current()
        for az in range(18, 66, 4) if preview else [32]:
            camera.azimuth = az
            parts = []
            for label, q in [("direct", direct[FRAME]), ("tripod", tripod[FRAME])]:
                d.qpos[:] = q
                mj.mj_forward(m, d)
                profiles[label] = geometry(m, d)
                ctx.update_scene(d, camera=camera, scene_option=opts)
                scene = ctx.scene
                for i in range(scene.ngeom):
                    geom = scene.geoms[i]
                    if geom.objtype != mj.mjtObj.mjOBJ_GEOM or geom.objid < 0:
                        continue
                    name = m.body(m.geom_bodyid[geom.objid]).name
                    if name == "world":
                        geom.rgba[:] = [1, 1, 1, 0]
                    if name.endswith("tool_th_proximal"):
                        geom.rgba[:] = [0.84, 0.22, 0.1, 1] if label == "direct" else [0.03, 0.56, 0.5, 1]
                    elif "tool_" in name:
                        geom.rgba[:] = [0.18, 0.23, 0.29, 1]
                # Wireframe of the desired 47 mm die. No collision bodies are added.
                for corner in itertools.product((-1, 1), repeat=3):
                    v = np.array(corner, dtype=float)
                    for axis in np.flatnonzero(v < 0):
                        u = v.copy()
                        u[axis] = 1
                        box = c.R[FRAME, 0] * 0.0235
                        g = scene.geoms[scene.ngeom]
                        mj.mjv_initGeom(
                            g,
                            mj.mjtGeom.mjGEOM_CAPSULE,
                            np.zeros(3),
                            np.zeros(3),
                            np.eye(3).ravel(),
                            np.array([0.02, 0.54, 0.67, 1], dtype=np.float32),
                        )
                        mj.mjv_connector(
                            g, mj.mjtGeom.mjGEOM_CAPSULE, 0.00135, target + box @ v, target + box @ u
                        )
                        scene.ngeom += 1
                im = ctx.render()
                im[(im == 0).all(axis=2)] = [246, 249, 250]
                parts.append(im)
                if not preview:
                    cv2.imwrite(str(out / (label + ".png")), im[:, :, ::-1])
            if preview:
                pair = np.hstack(parts)
                cv2.putText(pair, str(az), (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                examples.append(pair)
    if preview:
        cv2.imwrite(
            str(out / "overview.jpg"),
            np.vstack([np.hstack(examples[i : i + 2]) for i in range(0, len(examples), 2)])[:, :, ::-1],
        )

    else:
        paper(out, profiles)


def geometry(m, d):
    thumb, wrist = geoms(m)
    t = d.geom_xpos[thumb]
    M = d.geom_xmat[thumb].reshape(3, 3)
    b = M.T @ (d.geom_xpos[wrist] - t)
    half = m.geom_size[thumb].copy()
    foot = np.clip(b, -half, half)
    r = m.geom_size[wrist, 0]
    n = b - foot
    dist = np.linalg.norm(n) - r
    n /= np.linalg.norm(n)
    assert abs(dist - mj.mj_geomDistance(m, d, wrist, thumb, 0.1, None)) < 1e-7
    # Cross section through the spherical shell, closest point and box centre.
    u = foot - n @ foot * n
    u /= np.linalg.norm(u)
    tangent = b - r * n
    x = np.linspace(-0.011, 0.011, 2001)
    # Largest allowed y within the three box slabs.
    low = []
    high = []
    for j in range(3):
        a = (-half[j] - tangent[j] - x * u[j]) / n[j]
        c = (half[j] - tangent[j] - x * u[j]) / n[j]
        low.append(np.minimum(a, c))
        high.append(np.maximum(a, c))
    return dict(
        distance_mm=dist * 1000,
        radius_mm=r * 1000,
        x=x * 1000,
        shell=1000 * (r - np.sqrt(r * r - x * x)),
        lo=np.max(low, axis=0) * 1000,
        hi=np.min(high, axis=0) * 1000,
    )


def paper(out, profiles):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt

    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8.1})
    ink = "#102835"
    green = "#00786d"
    orange = "#be4721"
    blue = "#3469a5"
    w, h = 510, 144
    fig = plt.figure(figsize=(w / 72, h / 72))

    def txt(x, y, s, color=ink, bold=False, size=8.2, align="left"):
        fig.text(
            x / w,
            1 - y / h,
            s,
            ha=align,
            va="center",
            color=color,
            fontweight="bold" if bold else "normal",
            fontsize=size,
        )

    for j, key in enumerate(["direct", "tripod"]):
        p = profiles[key]
        x0 = j * 260
        txt(x0, 7, ["(a)  Direct hand mapping", "(b)  Fitted tripod grasp"][j], bold=True, size=9.2)
        a = fig.add_axes([x0 / w, (h - 134.4) / h, 148 / w, 118.4 / h])
        a.axis("off")
        a.imshow(plt.imread(out / (key + ".png")))
        b = fig.add_axes([(x0 + 153) / w, (h - 111) / h, 97 / w, 95 / h])
        b.axis("off")
        b.set(xlim=(-11, 11), ylim=(-11, 10.55), aspect="equal")
        b.axhspan(-11, 11, color="#f6f9fa")
        x, lo, hi, shell = p["x"], p["lo"], p["hi"], p["shell"]
        color = [orange, green][j]
        b.fill_between(x, shell, 11, fc="#dbe7f2")
        b.fill_between(x, lo, hi, where=lo < hi, fc=["#fadac9", "#bbe3da"][j])
        b.fill_between(x, shell, hi, where=(hi > shell) & (lo < hi), fc=orange, alpha=0.85)
        b.plot(x, shell, c=blue, lw=1.1)
        b.plot(x, np.where(lo < hi, hi, np.nan), c=color, lw=1.2)
        b.text(0, 7.2, "Flange", ha="center", va="center", color=blue, weight="bold", size=8.3)
        b.text(0, -7, "Thumb", ha="center", va="center", color=color, weight="bold", size=8.3)
        desc = "overlap" if p["distance_mm"] < 0 else "clearance"
        txt(x0 + 201.5, 124, f"{abs(p['distance_mm']):.2f} mm {desc}", color, True, 8.1, "center")
    for ext in ["pdf", "png"]:
        fig.savefig(
            out / ("grasp_frame." + ext),
            dpi=340,
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)
    write(
        out / "profile.json",
        dict(
            id=CASE,
            frame=FRAME,
            robot="iiwa_allegro",
            units="mm",
            description="Signed separation between iiwa link 7 collision sphere and thumb proximal collision box. Cyan wireframe indicates the grasp target, without a simulated load.",
            **{k: {y: v[y] for y in ("distance_mm", "radius_mm")} for k, v in profiles.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    render(args.work.resolve(), args.out.resolve(), args.preview)
