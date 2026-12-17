"""Panda TCP inverse kinematics and contact replay at 960 Hz."""

from pathlib import Path
import numpy as np, mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

ACC = np.array([15.0, 7.5, 10, 12.5, 15, 20, 20])


def rz(a):
    return Rot.from_euler("z", a)


def ry(a):
    return Rot.from_euler("y", a)


down = Rot.from_euler("x", np.pi)


def solve(m, xyz, rot, seed=None):
    d = mj.MjData(m)
    hand = m.body("hand").id
    J = np.zeros((6, m.nv))
    lo, hi = m.jnt_range[:7].T
    q = np.array([0, -0.35, 0, -2.2, 0, 1.8, 0.78] if seed is None else seed, float)
    qs = []
    for i, (p, U) in enumerate(zip(xyz, rot.as_matrix())):
        for k in range(65):
            d.qpos[:7] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            b = d.body(hand)
            A = b.xmat.reshape(3, 3)
            tcp = b.xpos + 0.1029 * A[:, 2]
            err = np.r_[p - tcp, Rot.from_matrix(U @ A.T).as_rotvec()]
            if np.linalg.norm(err) < 1.0e-9:
                break
            mj.mj_jac(m, d, J[:3], J[3:], tcp, hand)
            j = J[:, :7]
            step = j.T @ np.linalg.solve(j @ j.T + 1.0e-7 * np.eye(6), err)
            q = np.clip(q + step / max(1.0, np.abs(step).max() / 0.19), lo + 0.012, hi - 0.012)
        if np.linalg.norm(err) > 1.0e-6:
            raise ValueError(("ik", i, p.round(3), q.round(2)))
        qs.append(q.copy())
    return np.array(qs)


def integrate(m, prepared, tag, hz):
    mount, xyz, T, w, phase, src, q = prepared
    n = len(q)
    d = mj.MjData(m)
    ss = 32
    ts = np.arange((n - 1) * ss + 1) / 960
    curve = CubicSpline(np.arange(n) / 30, np.column_stack([q, w]), bc_type="clamped")
    path = curve(ts)
    rate = curve(ts, 1)
    acc = curve(ts, 2)
    ref = np.zeros(m.nv)
    effort = np.zeros(m.nv)
    d.qpos[:7] = q[0]
    d.qpos[7:9] = w[0] / 2
    mj.mj_forward(m, d)
    baserot = rz(np.deg2rad(-mount["yaw_deg"]))
    base = baserot.apply(xyz - mount["translation_xyz"])
    bq = (baserot * T).as_quat()
    names = [m.geom(j).name or m.body(m.geom_bodyid[j]).name for j in range(m.ngeom)]
    bot = m.body("obj_load").id
    basket = m.body("obj_target").id
    pads = {m.geom(a + "_pad").id: j for j, a in enumerate(("left", "right"))}
    frames = []
    states = []
    ill = {}
    peak = {}
    forces = np.zeros((len(path), 2))
    contact = np.zeros(len(path), bool)
    ft = np.zeros(6)
    err = np.zeros((n, 2))
    J = np.zeros((6, m.nv))
    speeds = np.zeros((len(path), 2))
    for step, (pos, vel) in enumerate(zip(path, rate)):
        d.qpos[:7] = pos[:7]
        d.qvel[:7] = vel[:7]
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        ref[:7] = acc[step, :7]
        mj.mj_mulM(m, d, effort, ref)
        d.qfrc_applied[:7] += effort[:7] - d.qfrc_passive[:7] - d.qfrc_constraint[:7]
        u = 8500 * (pos[7] / 2 - d.qpos[7:9]) + 34 * (vel[7] / 2 - d.qvel[7:9])
        d.qfrc_applied[7:9] = np.clip(u, -14, 14)
        sample = step % ss == 0
        if sample:
            val = d.qpos.copy()
            spd = d.qvel.copy()
        mj.mj_step(m, d)
        pairs = set()
        for j, c in enumerate(d.contact):
            a, b = c.geom
            if m.geom_bodyid[a] == bot:
                a, b = b, a
            pair = names[a] + " | " + names[b]
            if -c.dist > peak.get(pair, {}).get("depth_m", 0):
                peak[pair] = dict(depth_m=-float(c.dist), substep=step)
            if m.geom_bodyid[b] == bot and a in pads:
                mj.mj_contactForce(m, d, j, ft)
                forces[step, pads[a]] += max(0, ft[0])
            elif m.geom_bodyid[b] == bot and (m.geom_bodyid[a] in (0, basket)):
                which = "table" if m.geom_bodyid[a] == 0 else "obj_target"
                pairs.add(("obj_load", which))
                if names[a] in ("floor", "table"):
                    contact[step] = True
            else:
                ill[pair] = ill.get(pair, 0) + 1
        mj.mj_jacSite(m, d, J[:3], J[3:], m.site("tcp").id)
        speeds[step] = np.linalg.norm((J[:, :7] @ vel[:7]).reshape(2, 3), axis=1)
        if not sample:
            continue
        j = step // ss
        f = forces[step]
        body = d.body(bot)
        tcp = d.site("tcp")
        err[j] = [
            np.linalg.norm(tcp.xpos - xyz[j]),
            (Rot.from_matrix(tcp.xmat.reshape(3, 3)) * T[j].inv()).magnitude(),
        ]
        obs = dict(
            pos_xyz_world=body.xpos.copy(),
            quat_xyzw_world=np.roll(body.xquat, -1),
            linear_velocity_world_m_s=spd[9:12],
            angular_velocity_body_rad_s=spd[12:15],
        )
        states.append(
            dict(
                frame_idx=j,
                timestamp_s=j / 30,
                qpos=val,
                qvel=spd,
                objects={"obj_load": obs},
                object_contacts=sorted(pairs),
            )
        )
        delta = w[j] - w[max(j - 1, 0)]
        row = dict(
            pos_xyz_world=xyz[j],
            quat_xyzw_world=T[j].as_quat(),
            pos_xyz_base=base[j],
            quat_xyzw_base=bq[j],
            joint_positions_rad=val[:7],
            joint_velocities_rad_s=spd[:7],
            finger_qpos_m=val[7:9],
            gripper_width_m=val[7:9].sum(),
            gripper_setpoint_m=w[j],
            gripper_cmd="close"
            if delta < -1.0e-7
            else "open"
            if delta > 1.0e-7 or f.min() < 0.01
            else "hold",
            contact_flag=f.max() > 0.01,
            opposing_contact=f.min() > 0.01,
            contact_object="obj_load" if f.max() > 0.01 else None,
            pad_normals_N=f,
        )
        frames.append(
            dict(
                frame_idx=j,
                timestamp_s=j / 30,
                phase=phase[j],
                source_time_s=src[j] / hz,
                source_frame_idx=round(src[j]),
                is_corrected_from_human=True,
                correction_tag=tag,
                arm=row,
            )
        )
    vals = np.array([r["qpos"] for r in states])
    origin = vals[:, 9:12]
    att = Rot.from_quat(np.roll(vals[:, 12:16], -1, axis=1))
    axis = att.apply([0, 0, 1])
    local = T.inv().apply(origin - xyz)
    active = forces.min(1) > 0.01
    carry = (np.array(phase) == "lift") | np.isin(phase, ("turn", "lower", "carry", "transfer"))
    steady = np.flatnonzero(carry)
    relative = local[steady] - local[steady[0]]
    drift = np.linalg.norm(relative, axis=1).max()
    maxpenetration = max([entry["depth_m"] for entry in peak.values()] + [0])
    grasp = np.flatnonzero(active[::32])
    stable = np.linalg.norm(origin[-12:] - origin[-1], axis=1).max()
    kin = dict(
        fk=err.max() < 1.0e-6,
        joints=((path[:, :7] > m.jnt_range[:7, 0]) & (path[:, :7] < m.jnt_range[:7, 1])).all(),
        workspace=np.linalg.norm(base, axis=1).min() >= 0.25
        and np.linalg.norm(base, axis=1).max() <= 0.8
        and base[:, 2].min() >= 0.01,
        speed=speeds[:, 0].max() <= 0.6 and speeds[:, 1].max() <= 1.5 and abs(rate[:, :7]).max() <= 2.175,
        accel=np.all(abs(curve(ts, 2)[:, :7]).max(0) < ACC),
    )

    height = origin[:, 2].max()
    final_error = np.linalg.norm(origin[-1] - m.body("obj_target").pos)
    tilt = float(np.degrees(np.arccos(np.clip(axis[-1, 2], -1, 1))))
    metrics = dict(
        max_substep_overlap_m=maxpenetration,
        max_joint_rad_s=abs(rate[:, :7]).max(),
        max_linear_m_s=speeds[:, 0].max(),
        max_angular_rad_s=speeds[:, 1].max(),
        max_fk_error_m=err[:, 0].max(),
        peak_acc_rad_s2=abs(curve(ts, 2)[:, :7]).max(0),
        max_grasp_drift_m=drift,
        final_pose=origin[-1],
        initial_axis=axis[0],
        final_axis=axis[-1],
        terminal_drift_m=stable,
        final_tilt_deg=tilt,
        min_z_m=base[:, 2].min(),
        max_radius_m=np.linalg.norm(base, axis=1).max(),
        min_radius_m=np.linalg.norm(base, axis=1).min(),
        bilateral_frames=[int(grasp[0]), int(grasp[-1])] if len(grasp) else [],
        max_pad_normal_N=forces.max(),
        substeps=len(ts),
        physics_hz=960,
        unplanned=ill,
    )
    checks = dict(
        **kin,
        opposed=active[steady[0] * ss : steady[-1] * ss + 1].all(),
        relative=drift < 0.003,
        release=not active[-ss * 12 :].any(),
        overlap=maxpenetration < 0.0015,
        no_extra_contacts=not ill,
        lifted=height > 0.050,
        tilt=tilt < 5,
        settled=stable < 0.0006 and contact[-ss * 10 :].all(),
    )
    return frames, states, forces, checks, metrics, peak
