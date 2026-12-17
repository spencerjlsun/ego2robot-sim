"""Verify five external episodes from the released motion directory, offline.

Usage: python verify.py ROOT [--report FILE]
Requires NumPy, SciPy and MuJoCo. Reference dynamics use MuJoCo 3.17.0.
The script loads the XML and meshes under ROOT. All calculations run in
memory. Only an explicitly requested report is written. It verifies the
replay records at 30 Hz and reconstructs the free-body contacts at 960 Hz.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import itertools
import json

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

HZ = 30
PHYSICS = 960
STRIDE = PHYSICS // HZ
SOURCE = {
    "block-27082": (69, 30),
    "dice-15494": (132, 30),
    "stapler-8135": (104, 30),
    "tape_measure-15517": (273, 30),
    "suz_011": (76, 15),
}
FILES = ("scene.xml", "state.npz", "object_states.json", "eef_trajectory.json", "fit.json", "gate.json")
ACCEL = np.array([15, 7.5, 10, 12.5, 15, 20, 20])


def require(condition, what):
    if not condition:
        raise ValueError(what)


def same(actual, expected, what, atol=1e-9):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, f"{what} shape {a.shape} differs from {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a, b, rtol=0, atol=atol)):
        delta = np.abs(a.astype(float) - b.astype(float))
        index = np.unravel_index(delta.argmax(), delta.shape)
        raise ValueError(f"{what} peak discrepancy {delta.max():.8g} at {tuple(map(int, index))}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(table, key):
    return np.asarray([r[key] for r in table])


def quats(table, key):
    q = rows(table, key)
    same(np.linalg.norm(q, axis=1), np.ones(len(q)), key + " norms")
    return Rotation.from_quat(q)


def validate_streams(folder, model, fit, z, frames, states):
    """Cross-check all serialized representations and the event clocks."""
    n = len(frames)
    bottle = folder.name == "suz_011"
    require(n == len(states) and n > 12, "record counts")
    require((fit["source_length"], fit["source_fps"]) == SOURCE[folder.name], "source recording")
    require(
        (model.nq, model.nv) == (16, 15) and model.joint("payload").id == 9,
        "seven arm joints, two fingers, free payload",
    )
    require(model.joint("payload").type[0] == mj.mjtJoint.mjJNT_FREE, "payload must be free")
    require(
        model.neq == 1
        and model.eq_type[0] == mj.mjtEq.mjEQ_JOINT
        and {model.eq_obj1id[0], model.eq_obj2id[0]} == {7, 8},
        "expected only the Panda finger coupling",
    )
    same(model.opt.timestep, 1 / PHYSICS, "simulation clock")
    for k, shape in (("qpos", (n, 16)), ("qvel", (n, 15)), ("forces", ((n - 1) * STRIDE + 1, 2)), ("src", (n,))):
        require(z[k].shape == shape and np.isfinite(z[k]).all(), k)
    require(z["phase"].shape == (n,) and np.all(z["forces"] >= 0), "phase or force data")
    phase_order = [name for name, _ in itertools.groupby(z["phase"])]
    carry_name = "turn" if bottle else "transfer"
    require(
        phase_order == ["approach", "grasp", "lift", carry_name, "lower", "release", "retreat", "withdraw"],
        "missing or reordered phase",
    )
    require(np.array_equal(rows(frames, "phase"), z["phase"]), "phase labels")
    for stream in (frames, states):
        same(rows(stream, "frame_idx"), np.arange(n), "frame indices", 0)
        same(rows(stream, "timestamp_s"), np.arange(n) / HZ, "timestamps")
    src = z["src"]
    require(np.issubdtype(src.dtype, np.integer) and np.all(np.diff(src) >= 0), "source index order")
    same(rows(frames, "source_frame_idx"), src, "source indices", 0)
    same(src[[0, -1]], [0, fit["source_length"] - 1], "source endpoints", 0)
    t = rows(frames, "source_time_s") * fit["source_fps"]
    require(np.all(np.diff(t) >= -1e-9) and np.all(np.abs(t - src) <= 0.500000001), "source timestamp alignment")
    same(t[[0, -1]], src[[0, -1]], "source timestamp endpoints")
    require(
        all(f["is_corrected_from_human"] and f["correction_tag"] for f in frames), "missing correction provenance"
    )

    arms = [f["arm"] for f in frames]
    q = z["qpos"]
    v = z["qvel"]
    for k in ("qpos", "qvel"):
        same(rows(states, k), z[k], k + " JSON and archive", 0)
    same(rows(arms, "joint_positions_rad"), q[:, :7], "arm qpos", 0)
    same(rows(arms, "joint_velocities_rad_s"), v[:, :7], "arm qvel", 0)
    same(rows(arms, "finger_qpos_m"), q[:, 7:9], "finger qpos", 0)
    same(rows(arms, "gripper_width_m"), q[:, 7:9].sum(axis=1), "jaw opening")
    require(q[:, 7:9].min() >= -1e-5 and q[:, 7:9].max() <= 0.04001, "finger limits")
    width = rows(arms, "gripper_setpoint_m")
    require(np.all((0 <= width) & (width <= 0.08)), "jaw command range")
    loads = z["forces"][::STRIDE]
    same(rows(arms, "pad_normals_N"), loads, "recorded pad forces", 0)
    either = loads.max(axis=1) > 0.01
    both = loads.min(axis=1) > 0.01
    require(np.array_equal(rows(arms, "contact_flag"), either), "pad contact flag")
    require(np.array_equal(rows(arms, "opposing_contact"), both), "opposing contact flag")
    for j, r in enumerate(arms):
        require(r["contact_object"] == ("obj_load" if either[j] else None), f"contact body at frame {j}")
        dw = width[j] - width[max(j - 1, 0)]
        cmd = "close" if dw < -1e-7 else "open" if dw > 1e-7 or loads[j].min() < 0.01 else "hold"
        require(r["gripper_cmd"] == cmd, f"jaw command at frame {j}")
    obs = [s["objects"]["obj_load"] for s in states]
    same(rows(obs, "pos_xyz_world"), q[:, 9:12], "load translation")
    same(
        quats(obs, "quat_xyzw_world").as_matrix(),
        Rotation.from_quat(np.roll(q[:, 12:], -1, axis=1)).as_matrix(),
        "load orientation",
    )
    same(np.linalg.norm(q[:, 12:], axis=1), np.ones(n), "payload quaternion norms")
    same(rows(obs, "linear_velocity_world_m_s"), v[:, 9:12], "load velocity")
    same(rows(obs, "angular_velocity_body_rad_s"), v[:, 12:], "load angular velocity")
    same(q[0, 9:12], fit["initial"], "initial load")
    same(model.body("obj_target").pos[:2], fit["goal"][:2], "target position")
    if bottle:
        same(fit["goal"][2], 0, "bottle rests on table")
    else:
        floor = model.geom("floor")
        same(
            floor.pos[2] + floor.size[1 if floor.type[0] == mj.mjtGeom.mjGEOM_CYLINDER else 2],
            fit["goal"][2],
            "support height",
        )
    return arms


def dynamics(m, z, arms, states, bottle):
    """Replay from reset using only the arm knots and commanded jaw openings.

    The arm is prescribed at each 960 Hz tick. The two fingers and the free
    payload evolve under MuJoCo dynamics. Actuator compensation uses the
    previous integration step's constraint and passive force buffers.
    """
    n = len(arms)
    times = np.arange((n - 1) * STRIDE + 1) / PHYSICS
    knots = np.column_stack([z["qpos"][:, :7], rows(arms, "gripper_setpoint_m")])
    spline = CubicSpline(np.arange(n) / HZ, knots, bc_type="clamped")
    pos, vel, acc = (spline(times, order) for order in (0, 1, 2))
    same(vel[::STRIDE, :7], z["qvel"][:, :7], "interpolated joint velocity")
    limits = m.jnt_range[:7]
    require(np.all(pos[:, :7] > limits[:, 0]) and np.all(pos[:, :7] < limits[:, 1]), "joint range")
    require(
        np.abs(vel[:, :7]).max() <= 2.175 and np.all(np.abs(acc[:, :7]).max(axis=0) < ACCEL),
        "joint velocity or acceleration",
    )
    d = mj.MjData(m)
    d.qpos[:7] = pos[0, :7]
    d.qpos[7:9] = pos[0, 7] / 2
    mj.mj_forward(m, d)
    same(d.qpos, z["qpos"][0], "initial scene coordinates")
    same(d.qvel, z["qvel"][0], "initial scene velocities")
    geom_names = [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
    tcp = m.site("tcp").id
    obj = m.body("obj_load").id
    target = m.body("obj_target").id
    pads = {m.geom("left_pad").id: 0, m.geom("right_pad").id: 1}
    support = m.geom("table" if bottle else "floor").id
    acceleration = np.zeros(m.nv)
    inertial = np.empty(m.nv)
    wrench = np.empty(6)
    jac = np.zeros((6, m.nv))
    peak = {}
    forces = np.zeros_like(z["forces"])
    supported = np.zeros(len(times))
    overlap = np.zeros(n)
    cart = np.empty((len(times), 6))
    tcp_xyz = np.empty((n, 3))
    tcp_R = np.empty((n, 3, 3))
    replay_q = np.empty_like(z["qpos"])
    replay_v = np.empty_like(z["qvel"])
    for s in range(len(times)):
        d.qpos[:7] = pos[s, :7]
        d.qvel[:7] = vel[s, :7]
        acceleration[:7] = acc[s, :7]
        mj.mj_mulM(m, d, inertial, acceleration)
        d.qfrc_applied[:7] = d.qfrc_bias[:7] + (inertial[:7] - d.qfrc_passive[:7] - d.qfrc_constraint[:7])
        finger_force = 8500 * (pos[s, 7] / 2 - d.qpos[7:9]) + 34 * (vel[s, 7] / 2 - d.qvel[7:9])
        d.qfrc_applied[7:9] = np.clip(finger_force, -14, 14)
        sample = s % STRIDE == 0
        j = s // STRIDE
        if sample:
            replay_q[j] = d.qpos
            replay_v[j] = d.qvel
        mj.mj_step(m, d)
        # In the Euler step the derived positions and contacts are at the
        # beginning of the tick, while qpos and qvel have advanced.
        pairs = set()
        for ci, c in enumerate(d.contact):
            a, b = c.geom
            if m.geom_bodyid[a] == obj:
                a, b = b, a
            pair = geom_names[a] + " | " + geom_names[b]
            if -c.dist > peak.get(pair, {}).get("depth_m", 0):
                peak[pair] = dict(depth_m=-float(c.dist), substep=s)
            require(m.geom_bodyid[b] == obj, f"unexpected {pair} at substep {s}")
            if a in pads:
                mj.mj_contactForce(m, d, ci, wrench)
                forces[s, pads[a]] += max(0, wrench[0])
            else:
                require(m.geom_bodyid[a] in (0, target), f"unexpected {pair} at substep {s}")
                pairs.add(("obj_load", "table" if m.geom_bodyid[a] == 0 else "obj_target"))
                if a == support:
                    mj.mj_contactForce(m, d, ci, wrench)
                    supported[s] += max(0, wrench[0])
        mj.mj_jacSite(m, d, jac[:3], jac[3:], tcp)
        cart[s] = jac[:, :7] @ vel[s, :7]
        if sample:
            require(
                sorted(pairs) == sorted(tuple(v) for v in states[j]["object_contacts"]),
                f"support list at sample {j}",
            )
            overlap[j] = max([0] + [-c.dist for c in d.contact])
            tcp_xyz[j] = d.site_xpos[tcp]
            tcp_R[j] = d.site_xmat[tcp].reshape(3, 3)
    same(replay_q, z["qpos"], "replayed positions", 2e-6)
    same(replay_v, z["qvel"], "replayed velocities", 5e-5)
    same(forces, z["forces"], "960 Hz pad forces", 0.0002)
    require((supported[-10 * STRIDE :] > 0.01).all(), "missing target support during the last 10 frames")
    contact = forces.min(axis=1) > 0.01
    steady = np.flatnonzero(np.isin(z["phase"], ["lift", "transfer", "turn", "lower"]))
    start, stop = int(steady[0] * STRIDE), int(steady[-1] * STRIDE)
    require(len(steady) == steady[-1] - steady[0] + 1, "carry trajectory has gaps")
    require(
        contact[start : stop + 1].all() and (z["forces"][start : stop + 1] > 0.01).all(),
        "lost pad contact during carry",
    )
    require(
        forces[-12 * STRIDE :].max() <= 0.01 and z["forces"][-12 * STRIDE :].max() <= 0.01, "payload not released"
    )
    grasp = np.flatnonzero(contact[::STRIDE])
    metrics = dict(
        max_substep_overlap_m=max(v["depth_m"] for v in peak.values()),
        max_joint_rad_s=np.abs(vel[:, :7]).max(),
        max_linear_m_s=np.linalg.norm(cart[:, :3], axis=1).max(),
        max_angular_rad_s=np.linalg.norm(cart[:, 3:], axis=1).max(),
        peak_acc_rad_s2=np.abs(acc[:, :7]).max(axis=0),
        max_pad_normal_N=forces.max(),
        bilateral_frames=grasp[[0, -1]],
        substeps=len(times),
        physics_hz=PHYSICS,
    )
    require(metrics["max_linear_m_s"] <= 0.6 and metrics["max_angular_rad_s"] <= 1.5, "TCP speed")
    require(metrics["max_substep_overlap_m"] < 0.0015, "contact penetration")
    residuals = dict(
        min_final_support_force_N=float(supported[-10 * STRIDE :].min()),
        max_replay_qpos_delta=float(np.max(abs(replay_q - z["qpos"]))),
        max_replay_qvel_delta=float(np.max(abs(replay_v - z["qvel"]))),
        max_force_delta_N=float(np.max(abs(forces - z["forces"]))),
        carry_substeps=stop - start + 1,
        minimum_carry_pad_N=float(forces[start : stop + 1].min()),
    )
    return metrics, peak, tcp_xyz, tcp_R, steady, residuals, overlap


def cross_check_exports(folder, fit, z, frames, arms, view, pixels, overlap):
    """Confirm the flattened JSON/CSV and optional replay archive agree."""
    n = len(frames)
    clip_t = z["src"] / fit["source_fps"]
    continuous_t = rows(frames, "source_time_s")
    for f in frames:
        for k, value in f["arm"].items():
            if k in f:
                require(f[k] == value, f"conflicting top-level {k} at frame {f['frame_idx']}")
    if "source_clip_time_s" in frames[0]:
        same(rows(frames, "source_clip_time_s"), clip_t, "mapped source clock")
    csv_path = folder / "eef_trajectory.csv"
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            cells = list(csv.DictReader(handle))
        require(len(cells) == n, "CSV row count")
        for i, (cell, record) in enumerate(zip(cells, frames)):
            fields = {k: v for k, v in record.items() if k != "arm"}
            fields.update(record["arm"])
            fields["pos_xyz_cam"] = view[i].tolist()
            fields["uv_px"] = pixels[i].tolist()
            if "source_clip_time_s" in cell:
                fields["source_clip_time_s"] = clip_t[i]
            for k, v in fields.items():
                if (
                    k not in cell
                    and k not in record["arm"]
                    and k
                    not in (
                        "frame_idx",
                        "timestamp_s",
                        "phase",
                        "source_frame_idx",
                        "source_time_s",
                        "is_corrected_from_human",
                        "correction_tag",
                        "pos_xyz_cam",
                        "uv_px",
                    )
                ):
                    continue
                label = f"CSV {k} at {i}"
                value = cell[k]
                if isinstance(v, (bool, str)) or v is None:
                    require(value == ("" if v is None else str(v)), label)
                elif isinstance(v, list):
                    same(json.loads(value), v, label, 1e-8)
                else:
                    same(float(value), v, label)
    archive = folder / "motion.npz"
    if archive.exists():
        with np.load(archive, allow_pickle=False) as f:
            data = dict(f)
        values = {
            "frame_idx": np.arange(n),
            "timestamp_s": np.arange(n) / HZ,
            "source_frame_idx": z["src"],
            "source_clip_frame": z["src"],
            "phase": z["phase"],
            "qpos": z["qpos"],
            "qvel": z["qvel"],
            "max_overlap_m": overlap,
            "joints_rad": z["qpos"][:, None, :7],
            "joint_velocity_rad_s": z["qvel"][:, None, :7],
            "finger_qpos_m": z["qpos"][:, None, 7:9],
            "gripper_width_m": z["qpos"][:, 7:9].sum(axis=1, keepdims=True),
            "pad_normals_N": z["forces"][::STRIDE, None, :],
            "pad_contact": z["forces"][::STRIDE, None, :] > 0.01,
            "contact_object": np.where(rows(arms, "contact_flag")[:, None], "obj_load", ""),
            "eef_xyz_cam_m": view[:, None, :],
            "eef_uv_px": pixels[:, None, :],
            "objects_xyz_world_m": z["qpos"][:, None, 9:12],
            "objects_quat_xyzw_world": np.roll(z["qpos"][:, None, 12:], -1, axis=2),
        }
        for key, arm_key in (
            ("eef_xyz_base_m", "pos_xyz_base"),
            ("eef_quat_xyzw_base", "quat_xyzw_base"),
            ("eef_xyz_world_m", "pos_xyz_world"),
            ("eef_quat_xyzw_world", "quat_xyzw_world"),
            ("gripper_setpoint_m", "gripper_setpoint_m"),
            ("gripper_cmd", "gripper_cmd"),
            ("contact_flag", "contact_flag"),
            ("bilateral_contact", "opposing_contact"),
        ):
            values[key] = rows(arms, arm_key)[:, None]
        if "source_clip_time_s" in data:
            values["source_time_s"] = continuous_t
            values["source_clip_time_s"] = clip_t
        else:
            # A preliminary local export used the mapped-frame clock only.
            values["source_time_s"] = clip_t if np.array_equal(data["source_time_s"], clip_t) else continuous_t
        for k, expected in values.items():
            if expected.dtype.kind in "USbiu":
                require(np.array_equal(data[k], expected), f"motion.npz {k}")
            else:
                same(data[k], expected, f"motion.npz {k}", 1e-8)
    description = folder / "task_analysis.json"
    if description.exists():
        info = json.loads(description.read_text())
        require(info["id"] == folder.name and info["frames"] == n and info["hz"] == HZ, "trajectory metadata")
        require((info["source"]["frames"], info["source"]["fps"]) == SOURCE[folder.name], "source metadata")
        segments = []
        for i, (phase, loaded) in enumerate(zip(z["phase"], rows(arms, "contact_flag"))):
            if segments and segments[-1][2:] == [phase, [bool(loaded)]]:
                segments[-1][1] = i
            else:
                segments.append([i, i, phase, [bool(loaded)]])
        require(info["segments"] == segments, "contact phases")


def check(folder):
    def read(file):
        return json.loads((folder / file).read_text())

    m = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    with np.load(folder / "state.npz", allow_pickle=False) as handle:
        z = dict(handle)
    fit = read("fit.json")
    gate = read("gate.json")
    frames = read("eef_trajectory.json")
    states = read("object_states.json")
    bottle = folder.name == "suz_011"
    arms = validate_streams(folder, m, fit, z, frames, states)
    metrics, peak, xyz, mat, steady, residuals, overlap = dynamics(m, z, arms, states, bottle)
    world = rows(arms, "pos_xyz_world")
    world_rot = quats(arms, "quat_xyzw_world")
    error = np.linalg.norm(xyz - world, axis=1)
    rot_error = (Rotation.from_matrix(mat) * world_rot.inv()).magnitude()
    require(max(error.max(), rot_error.max()) < 1e-6, "forward kinematics residual")
    base = m.body("link0")
    br = Rotation.from_quat(np.roll(base.quat, -1))
    same(base.pos, fit["mount"]["translation_xyz"], "robot base translation")
    same(
        br.as_matrix(),
        Rotation.from_euler("z", fit["mount"]["yaw_deg"], degrees=True).as_matrix(),
        "base orientation",
    )
    p = rows(arms, "pos_xyz_base")
    r = quats(arms, "quat_xyzw_base")
    same(p, br.inv().apply(xyz - base.pos), "base TCP translation", 1e-6)
    same(r.as_matrix(), (br.inv() * Rotation.from_matrix(mat)).as_matrix(), "base TCP orientation", 1e-6)
    view = world @ np.asarray(fit["R"]).T + fit["t"]
    uv = view @ np.asarray(fit["K"]).T
    require(view[:, 2].min() > 0, "camera depth")
    pixels = uv[:, :2] / uv[:, 2:]
    cross_check_exports(folder, fit, z, frames, arms, view, pixels, overlap)
    for records in (frames, arms):
        for name, expected in (("pos_xyz_cam", view), ("eef_uv_px", pixels), ("uv_px", pixels)):
            if name in records[0]:
                same(rows(records, name), expected, name, 1e-5)
    radius = np.linalg.norm(p, axis=1)
    require(radius.min() >= 0.25 and radius.max() <= 0.8 and p[:, 2].min() >= 0.01, "workspace")
    require(np.linalg.norm(np.diff(p, axis=0), axis=1).max() * HZ <= 0.6, "sampled TCP translation")
    require((r[:-1].inv() * r[1:]).magnitude().max() * HZ <= 1.5, "sampled TCP rotation")
    require(np.abs(np.diff(z["qpos"][:, :7], axis=0)).max() * HZ <= 2.175, "sampled joint velocity")
    origin = z["qpos"][:, 9:12]
    axis = Rotation.from_quat(np.roll(z["qpos"][:, 12:], -1, axis=1)).apply([0, 0, 1])
    if bottle:
        require(abs(axis[0, 2]) < 0.01, "bottle starts horizontal")
    local = world_rot[steady].inv().apply(origin[steady] - world[steady])
    metrics.update(
        max_grasp_drift_m=np.linalg.norm(local - local[0], axis=1).max(),
        final_pose=origin[-1],
        initial_axis=axis[0],
        final_axis=axis[-1],
        terminal_drift_m=np.linalg.norm(origin[-12:] - origin[-1], axis=1).max(),
        final_tilt_deg=np.degrees(np.arccos(np.clip(axis[-1, 2], -1, 1))),
        endpoint_error_m=np.linalg.norm(origin[-1] - fit["goal"]),
        min_z_m=p[:, 2].min(),
        max_radius_m=radius.max(),
        min_radius_m=radius.min(),
        max_fk_error_m=error.max(),
    )
    require(origin[:, 2].max() > 0.05 and metrics["max_grasp_drift_m"] < 0.003, "lift or grasp stability")
    require(metrics["final_tilt_deg"] < 5 and metrics["terminal_drift_m"] < 0.0006, "tilt or terminal settling")
    require(metrics["endpoint_error_m"] < 0.009, "target location")
    required_checks = {
        "fk",
        "joints",
        "workspace",
        "speed",
        "accel",
        "opposed",
        "relative",
        "release",
        "overlap",
        "no_extra_contacts",
        "lifted",
        "tilt",
        "settled",
        "destination",
    }
    require(required_checks.issubset(gate["checks"]), "incomplete gate record")
    require(gate["passed"] is True and all(v is True for v in gate["checks"].values()), "stored gate")
    require(gate["metrics"]["unplanned"] == {}, "unexpected reported contact")
    for key, value in metrics.items():
        tol = {"max_pad_normal_N": 0.0002, "max_substep_overlap_m": 2e-7, "final_tilt_deg": 1e-5}.get(key, 1e-8)
        same(value, gate["metrics"][key], key, tol)
    require(set(peak) == set(gate["peak"]), "contact pair names")
    for name, maximum in peak.items():
        same(maximum["depth_m"], gate["peak"][name]["depth_m"], name + " peak", 2e-7)
    return dict(
        id=folder.name,
        frames=len(frames),
        hz=HZ,
        source_frames=fit["source_length"],
        passed=True,
        joint_hash=hashlib.sha256(z["qpos"][:, :7].tobytes()).hexdigest(),
        files_sha256={
            name: sha(folder / name)
            for name in FILES + ("motion.npz", "eef_trajectory.csv", "task_analysis.json")
            if (folder / name).is_file()
        },
        max_fk_error_rad=float(rot_error.max()),
        **metrics,
        **residuals,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", type=Path, help="Optional verification JSON outside the episode directories")
    opts = parser.parse_args()
    root = opts.root.resolve()
    report = []
    for key in SOURCE:
        try:
            item = check(root / key)
        except Exception as exc:
            raise SystemExit(f"{key} failed: {exc}") from exc
        report.append(item)
        print(
            key,
            item["frames"],
            "frames,",
            item["substeps"],
            "substeps, drift",
            round(1000 * item["max_grasp_drift_m"], 4),
            "mm",
        )
    require(len({v["joint_hash"] for v in report}) == len(report), "duplicate joint programs")
    total = dict(
        episodes=len(report),
        source_frames=sum(x["source_frames"] for x in report),
        frames=sum(x["frames"] for x in report),
        substeps=sum(x["substeps"] for x in report),
        passed=True,
    )
    if opts.report:
        dst = opts.report.resolve()
        protected = set(FILES) | {
            "task_analysis.json",
            "motion_correction_log.json",
            "render.json",
            "source_manifest.json",
            "mapped.json",
        }
        require(dst.name.lower() not in protected and not opts.report.is_symlink(), "protected report destination")
        require(
            dst.suffix.lower() == ".json" and all((root / k).resolve() not in dst.parents for k in SOURCE),
            "unsafe report target",
        )
        if dst.exists():
            previous = json.loads(dst.read_text())
            require(
                isinstance(previous, dict) and previous.get("format") == "external-replay-verification-1",
                "report would replace unrelated data",
            )
        data = dict(format="external-replay-verification-1", mujoco=mj.__version__, summary=total, episodes=report)
        dst.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")
    print(
        "Verified",
        total["episodes"],
        "trajectories,",
        total["frames"],
        "frames,",
        total["substeps"],
        "physics samples.",
    )


if __name__ == "__main__":
    main()
