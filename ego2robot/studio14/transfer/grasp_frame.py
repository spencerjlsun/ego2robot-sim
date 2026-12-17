"""Diagnose wrist-thumb overlap and compare a fitted tripod at the original installation."""

from run import (
    ROOT,
    Clip,
    configure,
    HANDS,
    ProcessPoolExecutor,
    Path,
    Rot,
    sys,
    np,
    mj,
    time,
    itertools,
    read,
    write,
    table,
    group,
    score,
    info,
    argparse,
)
from functools import lru_cache

sys.path.insert(0, str(ROOT / "studio14" / "hand"))
from posture import fit


@lru_cache(maxsize=120)
def posture(width, hand):
    return fit(width, spread=0.017, tilt=55, thumb=1.015 if hand == "iiwa_allegro" else 1.396)


def project(c, signs):
    """Take native site measurements to a fitted opposition centre and back."""
    qs = c.q.copy()
    rot = np.empty_like(c.R)
    xyz = np.empty_like(c.xyz)
    widths = []
    for a, sign in enumerate(signs):
        aperture = c.z["gripper_width_m"][:, a]
        active = c.z["bilateral_contact"][:, a]
        width = np.round(np.median(aperture[active] if active.any() else aperture) * 2000) / 2000
        widths.append(width)
        offset, angle, closed, opened = posture(width, c.robot)
        u = np.clip((aperture - width) / 0.014, 0, 1)
        qs[:, c.s.indices(c.s.fingers[a])] = closed + u[:, None] * (opened - closed)
        face = Rot.from_euler("z", sign * np.pi / 2).as_matrix()
        rot[:, a] = face @ Rot.from_euler("y", -angle).as_matrix()
        xyz[:, a] = rot[0, a] @ c.s.model.site(c.sites[a]).pos - face @ offset
    # The hand and arm retain their original sites, meshes and collision volumes.
    P = c.R @ rot
    x = c.xyz + (c.R @ xyz[..., None])[..., 0]
    q, X, U, gap = c.run(x, P, 2, qs)
    frame = U @ rot.swapaxes(-2, -1)
    center = X - (frame @ xyz[..., None])[..., 0]
    row = c.assess((q, center, frame, gap), c.xyz, c.R)
    return row, dict(
        qpos=q,
        native_x=X,
        native_R=U,
        overlap=gap,
        center=center,
        frame=frame,
        center_to_native_pos=xyz,
        center_to_native_R=rot,
        signs=signs,
        widths_m=widths,
    )


def readback(c, t):
    m = c.s.model
    d = mj.MjData(m)
    skew = 0.0
    th_ids = [(m.body(f"arm{a}_link7").id, m.body(f"arm{a}_tool_th_proximal").id) for a in range(c.na)]
    for i, q in enumerate(t["qpos"]):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        assert abs(t["native_x"][i] - d.site_xpos[c.sites]).max() < 1e-8
        assert abs(t["native_R"][i] - d.site_xmat[c.sites].reshape(c.na, 3, 3)).max() < 1e-8
        gap = max(0.0, -d.contact.dist.min()) if d.ncon else 0.0
        assert abs(t["overlap"][i] - gap) < 1e-8
        for ct in d.contact:
            a, b = m.geom_bodyid[ct.geom]
            if (a, b) in th_ids or (b, a) in th_ids:
                skew = max(skew, -ct.dist)
    return 1000 * skew


def job(args):
    work, k = args
    c = Clip(work / "index" / k)
    rows = []
    for hand in HANDS:
        c.use(hand)
        for label in ("direct", "thumb_cap"):
            if hand == "dexterous_allegro" and label == "thumb_cap":
                continue
            with np.load(work / "states" / f"{k}_{hand}.npz") as z:
                q = z["fixed_qpos"]
                if label == "thumb_cap":
                    for fingers in c.s.fingers:
                        joint = c.s.indices(fingers)[12]
                        q[:, joint] = np.minimum(q[:, joint], 1.0)
                observed = c.run(c.xyz, c.R, 0, q)
                row = c.assess(observed, c.xyz, c.R)
                assert np.max(abs(observed[1] - z["fixed_fk"])) < 1e-8
                assert np.max(abs(observed[2] - z["fixed_rotation"])) < 1e-8
            data = dict(qpos=q, native_x=observed[1], native_R=observed[2], overlap=observed[3])
            skew = readback(c, data)
            rows.append(dict(**info(c), robot=hand, method=label, flange_thumb_mm=skew, signs="", **row))
        candidates = [project(c, signs) for signs in itertools.product((-1, 1), repeat=c.na)]
        row, data = min(candidates, key=lambda v: score(v[0]))
        skew = readback(c, data)
        np.savez_compressed(work / "states" / f"{k}_{hand}_tripod.npz", **data)
        rows.append(
            dict(
                **info(c),
                robot=hand,
                method="tripod",
                flange_thumb_mm=skew,
                signs="|".join(map(str, data["signs"])),
                **row,
            )
        )
    print(k, [r["failures"] for r in rows], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    t = time.time()
    work, out = args.work.resolve(), args.out.resolve()
    index = read(work / "index" / "index.json")
    keys = index["prior"] + index["additional"]
    with ProcessPoolExecutor(
        args.workers, initializer=configure, initargs=(work / "iiwa_allegro.xml",)
    ) as pool:
        rows = sum(pool.map(job, [(work, k) for k in keys]), [])
    table(out / "hand_motion.csv", rows)
    report = {}
    for label in ("direct", "thumb_cap", "tripod"):
        for robot in HANDS:
            batch = [r for r in rows if r["method"] == label and r["robot"] == robot]
            if not batch:
                continue
            tag = robot + "_" + label
            mm = [r["flange_thumb_mm"] for r in batch]
            report[tag] = dict(
                **group(batch),
                flange_thumb_max_mm=max(mm),
                flange_thumb_min_mm=min(mm),
                flange_thumb_violations=sum(x > 1 for x in mm),
                extra=group([r for r in batch if r["id"] in index["additional"]]),
            )
            print(tag, report[tag])
    report.update(start_epoch=t, end_epoch=time.time(), wall_s=time.time() - t, workers=args.workers)
    write(out / "hand_motion.json", report)


if __name__ == "__main__":
    main()
