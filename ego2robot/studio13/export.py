"""Export traces, source clocks, grip segments and registered camera views."""

from convert import *
import csv, shutil, hashlib

O = Path(os.getenv("E2R_BUILD", R.parents[1] / "outputs/Ego2Robot_Study13"))
W = O / "docs"
P = O / "paper/tables/supplement"
F = read(D / "source_manifest.json")
notes = [
    "The grip closes on opposite faces. The wrist turns the four studs above the bowl before release.",
    "The green die clears the smaller pieces. A fixed yellow plate provides the target support.",
    "The wrist aligns the long edge of the stapler with the tray before lowering it between the walls.",
    "The tape measure rotates for clearance between the hand and the open lid. Its final yaw differs from the demonstration.",
    "The camera keeps the original 4:3 image area. The bottle is a rigid proxy. The second camera reveals the turn behind the fingers.",
]


def writetable(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(i):
    k = keys[i]
    src = next(x for x in F if x["id"] == k)
    p = OUT / "episodes" / k
    v = read(p / "render.json")
    gate = read(p / "gate.json")
    cal = read(p / "fit.json")
    cfg = specs[i]
    f = read(p / "eef_trajectory.json")
    states = read(p / "object_states.json")
    n = len(f)
    a = lambda key: np.array([r["arm"][key] for r in f])[:, None]
    xyz = a("pos_xyz_base")
    camera = a("pos_xyz_world") @ np.array(cal["R"]).T + np.array(cal["t"])
    uv = camera @ np.array(cal["K"]).T
    uv = uv[:, :, :2] / uv[:, :, 2:]
    z = np.load(p / "state.npz")
    q = z["qpos"]
    vel = z["qvel"]
    phase = z["phase"]
    raw = z["src"]
    assert n == len(q) == len(v["frames"]) and (np.diff(raw) >= 0).all() and raw[-1] == src["frames"] - 1
    assert get_program(k)["source_sha256"] == src["sha256"]
    seg = []
    output = []
    m = mj.MjModel.from_xml_path(str(p / "scene.xml"))
    d = mj.MjData(m)
    overlap = []
    for j, (r, state) in enumerate(zip(f, states)):
        b = r["arm"]
        b["pos_xyz_cam"] = camera[j, 0]
        b["uv_px"] = uv[j, 0]
        b["eef_uv_px"] = uv[j, 0]
        d.qpos[:] = q[j]
        mj.mj_fwdPosition(m, d)
        overlap.append(max([0] + [-c.dist for c in d.contact]))
        contact = bool(b["contact_flag"])
        if not seg or seg[-1][2:] != [r["phase"], [contact]]:
            seg.append([j, j, r["phase"], [contact]])
        else:
            seg[-1][1] = j
        output.append({**r, **b})
    dump(p / "mapped.json", output)
    writetable(
        p / "eef_trajectory.csv",
        [
            {
                k: (json.dumps(np.asarray(x).tolist()) if isinstance(x, (list, np.ndarray)) else x)
                for k, x in r.items()
                if k != "arm"
            }
            for r in output
        ],
    )
    np.savez_compressed(
        p / "motion.npz",
        frame_idx=np.arange(n),
        timestamp_s=np.arange(n) / 30,
        source_frame_idx=raw,
        source_clip_frame=raw,
        source_time_s=np.array([r["source_time_s"] for r in f]),
        source_clip_time_s=raw / src["fps"],
        phase=phase,
        joints_rad=q[:, None, :7],
        joint_velocity_rad_s=vel[:, None, :7],
        finger_qpos_m=q[:, None, 7:9],
        gripper_width_m=a("gripper_width_m"),
        gripper_setpoint_m=a("gripper_setpoint_m"),
        gripper_cmd=a("gripper_cmd"),
        bilateral_contact=a("opposing_contact"),
        contact_flag=a("contact_flag"),
        contact_object=np.where(a("contact_flag"), "obj_load", ""),
        pad_contact=a("pad_normals_N") > 0.01,
        pad_normals_N=a("pad_normals_N"),
        eef_xyz_base_m=xyz,
        eef_quat_xyzw_base=a("quat_xyzw_base"),
        eef_xyz_world_m=a("pos_xyz_world"),
        eef_quat_xyzw_world=a("quat_xyzw_world"),
        eef_xyz_cam_m=camera,
        eef_uv_px=uv,
        objects_xyz_world_m=q[:, None, 9:12],
        objects_quat_xyzw_world=np.roll(q[:, None, 12:16], -1, axis=2),
        max_overlap_m=np.array(overlap),
        qpos=q,
        qvel=vel,
    )
    shutil.copy2(p / "motion.npz", W / "data" / (k + ".npz"))
    t = dict(
        id=k,
        title=cfg[0],
        name="Additional Ego",
        goal=cfg[1],
        note=notes[i],
        mode="Supplement",
        hz=30,
        n=n,
        arms=1,
        first=0,
        last=int(raw[-1]),
        sourceId=k,
        source=src["attribution"],
        license=src["license"],
        link="https://huggingface.co/datasets/" + src["dataset"],
        poster=v["poster"],
        phase=seg,
        src=raw.tolist(),
        xyz=np.round(1000 * xyz).astype(int).tolist(),
    )
    dump(
        p / "task_analysis.json",
        dict(
            id=k,
            source=src,
            goal=cfg[1],
            robot="Franka Panda",
            segments=seg,
            object=names[i],
            constraint="rigid_free",
            dimensions_m=cfg[9],
            arms=["arm"],
            hz=30,
            frames=n,
            goal_check="Stable unsupported object in contact with the target support, tilt under five degrees and position within 9 mm of the fitted goal.",
            reference_clock="Original source frames with repeated samples for robot timing.",
            axes="base +X forward +Y left +Z up, xyzw orientations. Camera +X right +Y down +Z forward.",
        ),
    )
    pr = get_program(k)["program"]
    observed = [
        "A right hand lifts the toy by its studs and edges and turns it into a round bowl.",
        "A hand reaches around several small toys to drop the die onto a shallow plate.",
        "The hand pivots a stapler at the end of a short transfer to line it up with the tray.",
        "A hand cups the tape measure and squeezes past the raised lid.",
        "Fingers wrap around a bottle lying diagonally and roll it to vertical.",
    ][i]
    # Separate the reviewed program from the unchanged language model proposal.
    conflict = [
        "The parallel fingers need space inside the rim.",
        "A straight drag crosses surrounding objects and is incompatible with the grasp.",
        "The initial major axis differs from the long edge of the tray.",
        "The back of the gripper can strike the lid during insertion.",
        "An oblique palm approach can touch the bottle before both pads engage.",
    ][i]
    changes = [
        (
            "Opposing contacts replace the hand grasp.",
            "Descend to the reviewed grip and close under force-limited finger control.",
            0,
            44,
        ),
        (
            "The transfer requires continuous clearance.",
            notes[i],
            44,
            int(np.flatnonzero(phase == "release")[0]),
        ),
        (
            "The object must remain supported after release.",
            "Open, retract and verify terminal support and tilt in the contact replay.",
            int(np.flatnonzero(phase == "release")[0]),
            n - 1,
        ),
    ]
    dump(
        p / "motion_correction_log.json",
        [
            dict(
                original_human_behavior=observed,
                robot_conflict_reason=conflict + " " + r,
                corrected_robot_strategy=e,
                affected_time_range=[a / 30, b / 30],
                source_frame_range=[int(raw[a]), int(raw[b])],
            )
            for r, e, a, b in changes
        ],
    )
    return t


if __name__ == "__main__":
    rows = [export(i) for i in range(5)]
    path = W / "cases.js"
    prev = json.loads(path.read_text().split("=", 1)[1].strip().rstrip(";"))
    base = [x for x in prev if x["id"] not in keys]
    order = [
        base[0]["id"],
        "hoyer_reorient-03060",
        "erase",
        "stapler-8135",
        "block-27082",
        "suz_011",
        "dice-15494",
        "tape_measure-15517",
        "hoyer_tray-03300",
    ]
    merged = sorted(base + rows, key=lambda a: order.index(a["id"]) if a["id"] in order else 100)
    assert len(merged) == 64
    path.write_text("window.cases=" + json.dumps(merged, separators=(",", ":"), ensure_ascii=False) + ";")
    print(len(merged), sum(row["n"] for row in merged))
