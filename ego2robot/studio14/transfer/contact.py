"""Repeat the iiwa + Panda hand contact sweep on the five additional free-body goals."""

from run import (
    ROOT,
    Clip,
    Path,
    Rot,
    read,
    write,
    table,
    DISTANCES,
    evaluate,
    sys,
    np,
    mj,
    time,
    argparse,
    ProcessPoolExecutor,
)
from measure import digest
from station import relocate
from sim.embodiments import load as link, ASSETS, ET
import csv

sys.path.insert(0, str(ROOT / "studio13"))
from tracking import integrate


def transplant(c, original):
    if original:
        return mj.MjModel.from_xml_path(str(c.p / "scene.xml"))
    root = ET.parse(c.p / "scene.xml").getroot()
    root.find("compiler").set("meshdir", str((c.p / "../model/assets").resolve()))
    arm = link(ASSETS / "iiwa14/iiwa14.xml", "k_")
    world = root.find("worldbody")
    old = world.find('body[@name="link0"]')
    hand = old.find('.//body[@name="hand"]')
    world.remove(old)
    for tag in ("asset", "default"):
        root.find(tag).extend(arm.find(tag))
    root.find("contact").clear()
    root.find("contact").extend(arm.find("contact"))
    body = arm.find("worldbody/body")
    body.set("pos", " ".join(str(v) for v in c.base[0]))
    body.set("quat", old.attrib.get("quat", "1 0 0 0"))
    mount = body.find('.//body[@name="k_link7"]')
    point = mount.find('site[@name="k_attachment_site"]')
    hand.set("pos", point.get("pos"))
    hand.set("quat", "1 0 0 0")
    hand.set("childclass", "panda")
    mount.append(hand)
    world.insert(0, body)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.nq == 16 and m.nv == 15 and m.joint("payload").qposadr[0] == 9
    return m


CONTACT = (
    "opposed",
    "relative",
    "release",
    "overlap",
    "no_extra_contacts",
    "lifted",
    "tilt",
    "settled",
    "destination",
)
TERMINAL = ("release", "lifted", "tilt", "settled", "destination")


def trial(args):
    source, work, k, stations = args
    results = []
    for robot, dist in [("panda", 0.0)] + [("iiwa", d) for d in DISTANCES]:
        c = Clip(source / k)
        fit = read(c.p / "fit.json")
        relocate(c, dist)
        c.use(robot)
        reference = robot == "panda"
        m = transplant(c, reference)
        if reference:
            choice = evaluate(c, [0], "saved")
        else:
            prior = stations[dist]
            choice = evaluate(c, [int(prior["pad_deg"])])
            assert choice[0]["motion_pass"] == (prior["motion_pass"] == "True")
        row, obs, _, turns, _ = choice
        q, x, r, _ = obs
        params = (
            dict(fit["mount"], translation_xyz=c.base[0]),
            x[:, 0],
            Rot.from_matrix(r[:, 0]),
            c.z["gripper_setpoint_m"][:, 0],
            c.z["phase"],
            c.z["source_frame_idx"],
            q[:, :7],
        )
        frames, states, forces, checks, metrics, _ = integrate(m, params, "transfer", fit["source_fps"])
        assert checks["fk"]
        pose = np.array([v["qpos"] for v in states])
        if reference:
            assert np.abs(pose - c.z["qpos"]).max() < 1e-7
        goal_error = np.linalg.norm(metrics["final_pose"] - fit["goal"])
        checks["destination"] = goal_error < 0.009
        physics = all(checks[h] for h in CONTACT)
        terminal = all(checks[h] for h in TERMINAL)
        combined = physics and row["motion_pass"]
        carry = np.flatnonzero(np.isin(c.z["phase"], ("lift", "turn", "lower", "carry", "transfer")))
        grip = forces[32 * carry[0] : 32 * carry[-1] + 1]
        lost = int((grip.min(1) <= 0.01).sum())
        assert checks["opposed"] == (lost == 0)
        result = dict(
            id=k,
            robot=robot,
            setback_m=dist,
            pad_deg=turns[0],
            frames=c.n,
            motion_pass=row["motion_pass"],
            kinematic_failures=row["failures"],
            task_and_motion=combined,
            target_error_mm=row["max_tcp_mm"],
            physics_pass=physics,
            terminal_pass=terminal,
            physical_failures="|".join(h for h in CONTACT if not checks[h]),
            substeps=len(forces),
            carry_substeps=len(grip),
            weak_contact_substeps=lost,
            weakest_pad_N=grip.min(),
            peak_pad_N=forces.max(),
            max_drift_mm=metrics["max_grasp_drift_m"] * 1000,
            max_overlap_mm=metrics["max_substep_overlap_m"] * 1000,
            unexpected_contacts=sum(metrics["unplanned"].values()),
            end_slide_mm=metrics["terminal_drift_m"] * 1000,
            final_tilt_deg=metrics["final_tilt_deg"],
            end_offset_mm=goal_error * 1000,
            end_x_m=pose[-1, 9],
            end_y_m=pose[-1, 10],
            end_z_m=pose[-1, 11],
            lift_peak_z_m=pose[:, 11].max(),
            matched_fk_mm=1000 * metrics["max_fk_error_m"],
            servo_speed_rad_s=metrics["max_joint_rad_s"],
            source_scene_sha256=digest(c.p / "scene.xml"),
            motion_sha256=c.hash,
        )
        np.savez_compressed(
            work / "states" / f"{k}_object_{robot}_{round(dist * 1000)}.npz", qpos=pose, pad_N=forces
        )
        results.append(result)
        print(
            k, robot, dist, row["motion_pass"], physics, combined, result["physical_failures"], flush=True
        )
    return results


def summary(rows):
    cases = []
    for robot, dist in [("panda", 0.0)] + [("iiwa", d) for d in DISTANCES]:
        group = [r for r in rows if r["robot"] == robot and r["setback_m"] == dist]
        cases.append(
            dict(
                robot=robot,
                setback_m=dist,
                n=len(group),
                **{
                    k: sum(r[k] for r in group)
                    for k in ("motion_pass", "terminal_pass", "physics_pass", "task_and_motion")
                },
            )
        )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    source = work / "index"
    keys = read(source / "index.json")["additional"]
    stations = list(csv.DictReader((out / "station.csv").open()))
    t = time.time()
    inputs = [(source, work, k, {float(r["setback_m"]): r for r in stations if r["id"] == k}) for k in keys]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = sum(pool.map(trial, inputs), [])
    table(out / "objects.csv", rows)
    report = dict(
        start_epoch=t,
        end_epoch=time.time(),
        wall_s=time.time() - t,
        workers=args.workers,
        substeps=sum(r["substeps"] for r in rows),
        protocol="Five targets, free objects, 960 Hz physics, 30 Hz arm commands. Each iiwa installation retains its nominal motion pass and actual IK output, including failures.",
        contact="The two pads each transmit more than 0.01 N from lift through lowering. Drift below 3 mm, overlap below 1.5 mm and no unexpected contacts.",
        terminal="Lift above 50 mm. No opposed contact during the last 384 steps. Final tilt below 5 degrees, 3D error below 9 mm, drift below 0.6 mm in the last 12 frames and continuous floor or tabletop contact during the last 320 steps.",
        cases=summary(rows),
    )
    write(out / "objects.json", report)
    print(report)


if __name__ == "__main__":
    main()
