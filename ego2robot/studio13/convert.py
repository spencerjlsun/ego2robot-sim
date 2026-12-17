"""Fit five unseen RGB episodes, solve Panda motion and verify the free payload at 960 Hz."""

import os, time, json, math, sys
from pathlib import Path
from xml.etree import ElementTree as ET
from tracking import *
from programs import keys

D = Path(__file__).resolve().parent
R = D.parent
OUT = Path(os.getenv("E2R_NEW", R / "results/study13"))
INPUT = Path(os.getenv("E2R_INPUT", R / "lab13/videos"))
MODEL = R / "assets/robots/panda/assets"


def fmt(x):
    if isinstance(x, str):
        return x
    if np.ndim(x) == 0:
        return str(x)
    return " ".join(f"{i:.12g}" for i in x)


def add(b, kind, **kw):
    return ET.SubElement(b, kind, {a: fmt(v) for a, v in kw.items()})


def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )


def read(p):
    return json.loads(p.read_text())


def quat(u):
    return np.roll(u.as_quat(), 1)


# Reviewed screen landmarks at 960 x 540, physical dimensions in metres.
# pickup centre, estimated goal, axis endpoint pairs, camera, box dimensions, gripper centre height, target support height
specs = [
    (
        "Brick to bowl",
        "Place the blue brick in the white bowl with the four studs facing up.",
        (720, 360),
        (557, 466),
        (691, 353, 749, 363),
        (538, 464, 579, 444),
        40,
        571,
        0.50,
        (0.053, 0.050, 0.027),
        0.014,
        0.009,
    ),
    (
        "Die to plate",
        "Lift the green die above the neighboring toys and place it on the yellow plate.",
        (611, 376),
        (518, 282),
        (591, 373, 632, 381),
        (500, 278, 534, 284),
        32,
        595,
        0.808,
        (0.047, 0.047, 0.047),
        0.026,
        0.005,
    ),
    (
        "Stapler to tray",
        "Turn the stapler parallel to the long edge of the cardboard tray and seat it flat.",
        (555, 461),
        (641, 365),
        (482, 481, 627, 443),
        (563, 344, 735, 372),
        37,
        554,
        0.635,
        (0.143, 0.035, 0.042),
        0.028,
        0.005,
    ),
    (
        "Tape measure to case",
        "Place the tape measure upright in the free left compartment of the open case.",
        (639, 366),
        (470, 315),
        (614, 356, 663, 374),
        (432, 311, 524, 305),
        33,
        604,
        0.745,
        (0.062, 0.035, 0.059),
        0.043,
        0.017,
    ),
    (
        "Bottle to upright",
        "Turn the green bottle upright and leave it standing unsupported on the checkered cloth.",
        (502, 195),
        (619, 370),
        (591, 281, 401, 106),
        (0, 0, 1, 1),
        57,
        649,
        0.435,
        (0.198, 0.061, 0.061),
        0.113,
        0,
    ),
]
names = ["brick", "die", "stapler", "tape", "bottle"]


def pose(i):
    title, goal, p, d, sa, ga, pitch, f, depth, dims, g, floor = specs[i]
    pitch = np.deg2rad(pitch)
    K = np.array([[f, 0, 479.5], [0, f, 269.5], [0, 0, 1.0]])
    A = np.array([[0.0, -1, 0], [-np.sin(pitch), 0, -np.cos(pitch)], [np.cos(pitch), 0, -np.sin(pitch)]])
    mid = np.array([0.45, 0, dims[2] / 2])
    t = np.linalg.solve(K, [*p, 1]) * depth - A @ mid

    def xy(u, z):
        r = A.T @ np.linalg.solve(K, [*u, 1])
        c = -A.T @ t
        return (c + r * ((z - c[2]) / r[2]))[:2]

    def angle(a, h):
        v = xy(a[2:], h) - xy(a[:2], h)
        return np.arctan2(v[1], v[0])

    az = angle(sa, mid[2])
    end = angle(ga, floor)
    at = np.r_[mid[:2], 0.0]
    if i == 4:
        at = np.r_[xy(sa[:2], mid[2]), mid[2]]
        end = math.pi / 2
    dest = np.r_[xy(d, floor), floor]
    return K, A, t, at, dest, az, end


def scene(i, at, rotation, dest, end, mount):
    root = ET.parse(D / "panda_arm.xml").getroot()
    root.find("compiler").set("meshdir", str(MODEL))
    b = root.find("worldbody")
    arm = b.find("body[@name='link0']")
    arm.attrib.update(pos=fmt(mount["translation_xyz"]), quat=fmt(quat(rz(np.deg2rad(mount["yaw_deg"])))))

    def geom(parent, name, p, h, c, shape="box", mass=0, vis=False, **kw):
        v = dict(
            name=name,
            type=shape,
            pos=p,
            size=h,
            rgba=[a / 255 for a in c] + [1],
            solref=[0.004, 1],
            friction=[0.91, 0.003, 0.0001],
        )
        if mass:
            v.update(mass=mass)
        if vis:
            v.update(group=2, mass=0, conaffinity=0, contype=0)
        elif mass:
            v.update(group=3)
        v.update(kw)
        return add(parent, "geom", **v)

    geom(b, "table", [0.45, 0, -0.028], [0.55, 0.72, 0.028], (166, 171, 170))
    bin = add(b, "body", name="obj_target", pos=dest - [0, 0, dest[2]], quat=quat(rz(end)))
    z = dest[2]
    if i in [0, 1]:
        rad, height, color = [(0.073, 0.051, (231, 221, 201)), (0.082, 0.010, (245, 197, 35))][i]
        geom(bin, "floor", [0, 0, z / 2], [rad, z / 2], color, "cylinder")
        for a in range(32):
            r = rz(a * math.pi / 16)
            geom(
                bin,
                "lip" + str(a),
                r.apply([rad, 0, height * 0.5]),
                [0.0024, rad * 0.101, height * 0.5],
                color,
                quat=quat(r),
            )
    elif i in [2, 3]:
        hx, hy, height, c = [(0.105, 0.063, 0.032, (203, 167, 126)), (0.112, 0.063, 0.052, (49, 49, 52))][
            i - 2
        ]
        geom(bin, "floor", [0.024 if i == 3 else 0, 0, z / 2], [hx, hy, z / 2], c)
        shift = 0.024 if i == 3 else 0
        for side in (-1, 1):
            geom(bin, "short" + str(side), [shift + side * hx, 0, height / 2], [0.003, hy, height / 2], c)
            geom(bin, "long" + str(side), [shift, side * hy, height / 2], [hx, 0.003, height / 2], c)
        if i == 3:
            geom(
                bin,
                "lid",
                [shift, hy + 0.023, 0.122],
                [hx, 0.005, 0.077],
                c,
                quat=quat(Rot.from_euler("x", -0.25)),
            )
    x = add(b, "body", name="obj_load", pos=at, quat=quat(rotation))
    add(x, "freejoint", name="payload")
    a, b, h = specs[i][9]
    half = a / 2
    w = b / 2
    c = [(116, 115, 145), (129, 172, 56), (38, 32, 32), (48, 45, 42), (8, 135, 81)][i]

    def part(n, p, s, color, kind="box", **kw):
        return geom(x, n, p, s, color, kind, vis=True, **kw)

    if i != 4:
        geom(x, "grip", [0, 0, h / 2], [half, w, h / 2], c, mass=[0.036, 0.036, 0.075, 0.065][i])
        if i in (0, 1):
            part("core", [0, 0, h / 2], [half, w, h / 2], c)
        if i == 0:
            for j in range(4):
                part(
                    "stud" + str(j),
                    [(j % 2 - 0.5) * 0.026, (j // 2 - 0.5) * 0.025, h + 0.0036],
                    [0.008, 0.0036],
                    (129, 128, 162),
                    "cylinder",
                )
        if i == 1:
            for face, (ax, sign) in enumerate([(2, 1), (1, -1), (0, -1), (1, 1), (0, 1), (2, -1)]):
                patterns = [
                    [(0, 0)],
                    [(-1, 0), (1, 0)],
                    [(-1, -1), (0, 0), (1, 1)],
                    [(-1, -1), (-1, 1), (1, -1), (1, 1)],
                ]
                pts = (patterns + [patterns[3] + [(0, 0)], [(a, b) for a in [-1, 1] for b in [-1, 0, 1]]])[
                    face
                ]
                for jj, (l, r) in enumerate(pts):
                    pp = np.array([0, 0, h / 2])
                    pp[ax] += sign * h / 2
                    pp[(ax + 1) % 3] = pp[(ax + 1) % 3] + l * h * 0.216
                    pp[(ax + 2) % 3] += r * h * 0.216
                    size = [0.0049 if face else 0.009] * 3
                    size[ax] = 0.00036
                    part(f"pip{face}_{jj}", pp, size, (38, 31, 24), "ellipsoid")
        if i == 2:
            part("foot", [0, 0, 0.005], [half, w, 0.005], c)
            part("anvil", [-0.018, 0, 0.0103], [0.044, 0.012, 0.0008], (172, 156, 135))
            part("spring", [0.044, 0, 0.021], [0.024, w * 0.91, 0.013], (23, 24, 26))
            part("rail", [0, 0, 0.024], [0.069, 0.0155, 0.004], (85, 80, 77))
            part("lever", [0, 0, 0.033], [half, w, 0.009], (45, 39, 38))
            for j in range(3):
                part(
                    "stripe" + str(j),
                    [-0.058 + 0.003 * j, 0, 0.0422],
                    [0.0006, 0.005, 0.0003],
                    (166, 158, 136),
                )
        if i == 3:
            part("base", [0, 0, 0.009], [0.030, 0.0175, 0.009], c)
            xq = quat(Rot.from_euler("x", np.pi / 2))
            part("reel", [-0.003, 0, 0.029], [0.029, 0.0174], (42, 41, 40), "cylinder", quat=xq)
            part("trim", [0.021, 0, 0.025], [0.007, 0.016, 0.020], (221, 168, 20))
            for j in (-1, 1):
                part(
                    "disc" + str(j),
                    [-0.003, j * 0.0176, 0.028],
                    [0.020, 0.00025],
                    (229, 171, 30),
                    "cylinder",
                    quat=xq,
                )
                part("mark" + str(j), [-0.003, j * 0.018, 0.033], [0.018, 0.0003, 0.004], (40, 35, 30))
    else:
        r = b / 2
        geom(x, "grip", [0, 0, 0.071], [r, r, 0.071], c, mass=0.043)
        geom(x, "cap_contact", [0, 0, 0.185], [0.015, 0.013], c, "cylinder", mass=0.005)
        for j, (radius, start, stop, color) in enumerate(
            [
                (0.028, 0.000, 0.009, (5, 117, 75)),
                (0.0305, 0.009, 0.061, (5, 148, 88)),
                (0.029, 0.061, 0.071, (8, 119, 88)),
                (0.03, 0.071, 0.139, (7, 119, 74)),
                (0.028, 0.139, 0.150, (7, 151, 84)),
                (0.024, 0.15, 0.16, (5, 134, 70)),
                (0.020, 0.16, 0.167, (4, 118, 64)),
                (0.014, 0.167, 0.182, (5, 124, 62)),
                (0.0156, 0.182, 0.198, (210, 180, 75)),
            ]
        ):
            part(
                "vessel" + str(j), [0, 0, (start + stop) / 2], [radius, (stop - start) / 2], color, "cylinder"
            )
        for j in range(5):
            part("ridge" + str(j), [0, 0, 0.013 + 0.01 * j], [0.03095, 0.0015], (23, 158, 92), "cylinder")
        for j in range(24):
            a0 = j * math.pi / 12
            rr = rz(a0)
            part(
                "band" + str(j),
                rr.apply([0.0302, 0, 0.101 + 0.013 * math.sin(a0)]),
                [0.0004, 0.0044, 0.002],
                (179, 216, 138),
                quat=quat(rr),
            )
    ET.indent(root)
    return root


def get_program(k):
    f = OUT / "programs" / (k + ".json")
    return read(f if f.exists() else D / "programs" / (k + ".json"))


def plan(
    i,
    side=-1,
    shift=-0.03,
    dist=0.46,
    yaw=0,
    flip=0,
    tilt=13,
    gap=0.0024,
    speed=1.0,
    squeeze=0.0023,
    swivel=0,
):
    k = keys[i]
    spec = specs[i]
    proposal = get_program(k)
    pr = proposal["program"]
    turn = pr["mode"] == "upright"
    assert turn == (i == 4)
    K, A, t, at, goal, az, end = pose(i)
    length, width, h = spec[9]
    g = spec[10]
    if turn:
        end += np.deg2rad(swivel)
    angle = (end - az + np.pi) % (2 * np.pi) - np.pi
    if not turn:
        angle = (angle + np.pi / 2) % np.pi - np.pi / 2
    if i == 3:
        angle += np.deg2rad(swivel)
    anchor = (at + goal) * 0.5
    mount = dict(translation_xyz=[anchor[0] + shift, anchor[1] + side * dist, 0], yaw_deg=-side * 90 + yaw)
    carrier = rz(az) * ry(np.pi / 2 if turn else 0)
    obj = scene(i, at, carrier, goal, end, mount)
    m = mj.MjModel.from_xml_string(ET.tostring(obj, encoding="unicode"))
    tcp = at + carrier.apply([0, 0, g])
    dst = goal + [0, 0, g + gap]
    angle0 = np.deg2rad(tilt) if turn else 0
    init = rz(az) * ry(angle0) * down * rz(flip * np.pi)
    final = rz(az + angle) * ry(angle0 - np.pi / 2 if turn else 0) * down * rz(flip * np.pi)
    pre = tcp + [0, 0, 0.097]
    opened = min(0.079, width + 0.020)
    closed = width - squeeze
    high = max(0.125, g + 0.065) if not turn else 0.21
    path = [("approach", pre, init, opened, 0.0)]

    def go(phase, p, q, w, idx, n=21):
        _, p0, q0, w0, fr = path[-1]
        p = np.asarray(p)
        change = (q * q0.inv()).as_rotvec()
        n = math.ceil(max(n, 128 * np.linalg.norm(p - p0), 46 * np.linalg.norm(change)) * speed)
        for l in range(1, n + 1):
            z = l / n
            a = z**3 * (10 - 15 * z + 6 * z * z)
            path.append(
                (
                    phase,
                    p0 + (p - p0) * a,
                    Rot.from_rotvec(change * a) * q0,
                    w0 + a * (w - w0),
                    fr + (idx - fr) * a,
                )
            )

    last = proposal["indices"][-1]
    # Review source event locations at the original rate. The proposal determines phase order.
    grip0, lift0, release0 = [proposal["indices"][int(pr[x + "_cell"])] for x in ["grasp", "lift", "release"]]
    start, lift, place = [(20, 29, 52), (54, 71, 109), (43, 58, 83), (83, 105, 169), (19, 31, 61)][i]
    grasp = np.clip(grip0, start - 3, start + 3)
    lift = np.clip(lift0, lift - 3, lift + 3)
    place = np.clip(release0, place - 3, place + 3)
    go("approach", tcp, init, opened, grasp - 3, 30)
    go("grasp", tcp, init, closed, grasp, 14)
    go("lift", np.r_[tcp[:2], high], init, closed, lift, 40)
    go("turn" if turn else "transfer", np.r_[dst[:2], high], final, closed, place - 7, 45)
    go("lower", dst, final, closed, place - 2, 36)
    go("release", dst, final, opened, place + 2, 14)
    go(
        "retreat",
        dst + ([0, -0.070, 0.016] if turn else [0, 0, 0.109]),
        final,
        opened,
        (place + last) * 0.5 + 2,
        34,
    )
    go("withdraw", dst + ([0, -0.115, 0.058] if turn else [0, side * 0.108, 0.119]), final, opened, last, 34)
    phase, xyz, T, w, src = map(list, zip(*path))
    T = Rot.concatenate(T)
    q = solve(m, np.array(xyz), T)
    cfg = dict(
        K=K,
        R=A,
        t=t,
        mount=mount,
        initial=at,
        goal=goal,
        initial_yaw_rad=az,
        final_yaw_rad=end,
        source_fps=proposal["hz"],
        source_length=last + 1,
        source_shape=[960, 540],
    )
    return m, obj, cfg, (mount, np.array(xyz), T, np.array(w), phase, np.array(src), q)


def test(i, options={}, save=False):
    k = keys[i]
    t0 = time.perf_counter()
    m, obj, cfg, params = plan(i, **options)
    frames, states, forces, checks, metrics, peak = integrate(
        m, params, ("lift_then_turn_upright" if i == 4 else "parallel_jaws_clear_rim"), cfg["source_fps"]
    )
    target = np.array(cfg["goal"])
    error = np.linalg.norm(metrics["final_pose"] - target)
    metrics["endpoint_error_m"] = error
    checks["destination"] = error < 0.009
    print(
        k,
        options,
        "failed",
        [k for k, v in checks.items() if not v],
        metrics["unplanned"],
        "peak",
        round(metrics["max_substep_overlap_m"] * 1e3, 2),
        "drift",
        round(metrics["max_grasp_drift_m"] * 1e3, 2),
        "pos error",
        round(error * 1000, 2),
        "speed",
        round(metrics["max_joint_rad_s"], 3),
        "acc",
        round(max(metrics["peak_acc_rad_s2"] / ACC), 3),
        flush=True,
    )
    if save and all(checks.values()):
        out = OUT / "episodes" / k
        out.mkdir(parents=True, exist_ok=True)
        obj.find("compiler").set("meshdir", "../model/assets")
        ET.ElementTree(obj).write(out / "scene.xml")
        dump(
            out / "gate.json",
            dict(
                passed=all(checks.values()),
                checks=checks,
                metrics=metrics,
                peak=peak,
                construction=options,
                elapsed_s=time.perf_counter() - t0,
            ),
        )
        dump(out / "fit.json", cfg)
        dump(out / "eef_trajectory.json", frames)
        dump(out / "object_states.json", states)
        np.savez_compressed(
            out / "state.npz",
            qpos=np.array([s["qpos"] for s in states]),
            qvel=np.array([s["qvel"] for s in states]),
            forces=forces,
            src=np.rint(params[5]).astype(int),
            phase=params[4],
        )
    return checks, metrics


def search(i):
    import itertools

    hist = []
    candidates = [
        dict(side=side, shift=shift, flip=flip)
        for side, shift, flip in itertools.product((-1, 1), (-0.06, 0.03, -0.15), range(2))
    ]
    if i == 3:
        candidates.extend(dict(flip=1, swivel=yaw, shift=0.03) for yaw in [-56, 56, 75])
    if i == 4:
        candidates.extend(dict(side=1, dist=d, shift=-0.07) for d in [0.37, 0.40])
    for cfg in candidates:
        try:
            c, m = test(i, cfg, True)
            hist.append(dict(trial=cfg, checks=c, metrics=m))
            if all(c.values()):
                break
            if all(v for k, v in c.items() if k not in ["accel", "speed"]):
                s = max(
                    (m["peak_acc_rad_s2"] / ACC).max() ** 0.5,
                    m["max_joint_rad_s"] / 2.1,
                    m["max_linear_m_s"] / 0.59,
                    m["max_angular_rad_s"] / 1.45,
                )
                cfg = dict(cfg, speed=round(1.07 * s, 3))
                c, m = test(i, cfg, True)
                hist.append(dict(trial=cfg, checks=c, metrics=m))
                if all(c.values()):
                    break
        except ValueError as e:
            print(i, str(e)[:110], flush=True)
            hist.append(dict(trial=cfg, issue=str(e)))
    dump(OUT / "search" / (keys[i] + ".json"), hist)


if __name__ == "__main__":
    for i in map(int, sys.argv[1:]):
        search(i)
