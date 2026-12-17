"""Free-body dynamics with independent, bounded torques applied only to hand joints."""

import mujoco as mj
import numpy as np
from experiment import ik, keys, target
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
from tracking import ACC


def feedforward(m, arm, q, G, F):
    d = mj.MjData(m)
    d.qpos[:7] = arm
    d.qpos[7:23] = q
    mj.mj_forward(m, d)
    result = np.zeros(m.nv)
    for name, s in zip(("ff", "mf", "th"), (1, 1, -2)):
        body = m.body("tool_" + name + "_tip").id
        geom = next(j for j in range(m.ngeom) if m.geom_bodyid[j] == body and m.geom_contype[j])
        direction = G.apply([s / abs(s), 0, 0])
        tip = (
            d.geom_xpos[geom]
            + d.geom_xmat[geom].reshape(3, 3)[:, 2] * m.geom_size[geom, 1]
            + direction * 0.012
        )
        mj.mj_applyFT(m, d, direction * abs(s) * F, np.zeros(3), tip, body, result)
    return result[7:23]


def run(i, policy="tripod", K=16, F=1.2, save=None, release=0, shift=0, **options):
    if policy not in ("tripod", "fixed_span", "no_preload"):
        raise ValueError(policy)
    if policy == "fixed_span":
        options["spread"] = 0.017
    m, palm, P, center, G, w, op, cl, phase, cfg = target(i, **options)
    assert m.nq == 30 and m.nv == 29 and m.nu == 16 and m.neq == 0
    assert m.joint("payload").qposadr[0] == 23 and m.joint("payload").type[0] == mj.mjtJoint.mjJNT_FREE
    n = len(P)
    ts = np.arange((n - 1) * 32 + 1) / 960
    if release:
        ramp = np.isin(phase, ["lower"])
        z = np.zeros(n)
        z[np.isin(phase, ["release", "retreat", "withdraw"])] = release
        hi = center[np.flatnonzero(ramp)[0] - 1, 2]
        z[ramp] = (hi - center[ramp, 2]) / (hi - center[ramp, 2].min()) * release
        center[:, 2] += z
        palm[:, 2] += z
    palm += G.apply([0, shift, 0])
    center += G.apply([0, shift, 0])
    q = ik(m, palm, P)
    weight = (w.max() - w) / np.ptp(w)
    ff = feedforward(m, q[0], cl, G[0], F)
    if policy == "no_preload":
        ff[:] = 0
    spline = CubicSpline(
        np.arange(n) / 30, np.c_[q, op + weight[:, None] * (cl - op), weight**4], bc_type="clamped"
    )
    pos = spline(ts)
    vel = spline(ts, 1)
    acc = spline(ts, 2)
    # Only the initial open posture is assigned. The 16 hand joints evolve under torque.
    d = mj.MjData(m)
    d.qpos[:23] = pos[0, :23]
    mj.mj_forward(m, d)
    ref = np.zeros(m.nv)
    effort = ref.copy()
    forces = np.zeros((len(ts), 4))
    ft = np.zeros(6)
    states = np.zeros((n, m.nq))
    obj = m.body("obj_load").id
    basket = m.body("obj_target").id
    names = [m.body(j).name for j in m.geom_bodyid]
    digit = {
        j: code
        for code, t in enumerate(("ff", "mf", "th", "rf"))
        for j, s in enumerate(names)
        if s.startswith("tool_" + t + "_")
    }
    ill = {}
    peak = 0
    support = np.zeros(len(ts), bool)
    limit = 0.0
    peak_torque = 0.0
    limit_low, limit_high = m.jnt_range[7:23].T
    finger = slice(7, 23)
    J = np.zeros((6, m.nv))
    speeds = np.zeros((len(ts), 2))
    palm_id = m.body("tool_palm").id
    grip_local = P[0].inv().apply(center[0] - palm[0])
    fingertips = {j: digit[j] for j in digit if names[j].endswith("_tip") and digit[j] < 3}
    other = 0
    torques = np.zeros((len(ts), 16))
    for step, (p, v) in enumerate(zip(pos, vel)):
        d.qpos[:7] = p[:7]
        d.qvel[:7] = v[:7]
        # Neutralise the built-in unit-gain finger actuator before the custom control.
        d.ctrl[:] = d.qpos[finger]
        ref[:7] = acc[step, :7]
        mj.mj_mulM(m, d, effort, ref)
        d.qfrc_applied[:7] = d.qfrc_bias[:7] + effort[:7] - d.qfrc_passive[:7] - d.qfrc_constraint[:7]
        u = K * (p[finger] - d.qpos[finger]) + 0.1 * v[finger] + d.qfrc_bias[finger] + p[-1] * ff
        d.qfrc_applied[finger] = np.clip(u, -0.45, 0.45)
        peak_torque = max(peak_torque, np.abs(d.qfrc_applied[finger]).max())
        limit = max(limit, (limit_low - d.qpos[finger]).max(), (d.qpos[finger] - limit_high).max())
        if step % 32 == 0:
            states[step // 32] = d.qpos.copy()
        assert not d.qfrc_applied[23:].any()
        torques[step] = d.qfrc_applied[finger]
        mj.mj_step(m, d)
        tcp = d.xpos[palm_id] + d.xmat[palm_id].reshape(3, 3) @ grip_local
        mj.mj_jac(m, d, J[:3], J[3:], tcp, palm_id)
        speeds[step] = np.linalg.norm((J[:, :7] @ v[:7]).reshape(2, 3), axis=1)
        for ci, c in enumerate(d.contact):
            a, b = c.geom
            peak = max(peak, -c.dist)
            if m.geom_bodyid[a] == obj:
                a, b = b, a
            if m.geom_bodyid[b] == obj and a in digit:
                if a not in fingertips:
                    other += 1
                mj.mj_contactForce(m, d, ci, ft)
                forces[step, digit[a]] += max(0, ft[0])
            elif m.geom_bodyid[b] == obj and m.geom_bodyid[a] in (0, basket):
                if m.geom(a).name in ("floor", "table"):
                    support[step] = True
            else:
                pair = names[a] + "|" + names[b]
                ill[pair] = max(ill.get(pair, 0), -c.dist * 1000)
    xyz = states[:, 23:26]
    att = Rot.from_quat(np.roll(states[:, 26:], -1, axis=1))
    axis = att.apply([0, 0, 1])
    local = G.inv().apply(xyz - center)
    steady = np.flatnonzero(np.isin(phase, ["lift", "transfer", "turn", "lower"]))
    held = forces[steady[0] * 32 : steady[-1] * 32 + 1, :3]
    drift = np.linalg.norm(local[steady] - local[steady[0]], axis=1).max()
    stable = np.linalg.norm(xyz[-12:] - xyz[-1], axis=1).max()
    err = np.linalg.norm(xyz[-1] - cfg["goal"])
    angle = np.rad2deg(np.arccos(np.clip(axis[-1, 2], -1, 1)))
    radius = np.linalg.norm(center - m.body(1).pos, axis=1)
    met = {
        "id": keys[i],
        "policy": policy,
        "frames": n,
        "substeps": len(ts),
        "max_arm_rad_s": abs(vel[:, :7]).max(),
        "acc_ratio": (abs(acc[:, :7]) / ACC).max(),
        "min_radius_m": radius.min(),
        "max_radius_m": radius.max(),
        "min_z_m": center[:, 2].min(),
        "peak_torque_Nm": peak_torque,
        "joint_overrun_rad": limit,
        "peak_overlap_mm": peak * 1e3,
        "unexpected": len(ill),
        "peak_height_mm": xyz[:, 2].max() * 1e3,
        "drift_mm": drift * 1e3,
        "offset_mm": err * 1e3,
        "tilt_deg": angle,
        "tripod_fraction": (held.min(axis=1) > 0.01).mean(),
        "min_tripod_N": held.min(),
        "max_finger_N": forces.max(),
        "supported": support[-320:].all(),
        "released": forces[-384:].max() < 0.01,
        "settle_mm": stable * 1e3,
    }
    met.update(
        robot=options["robot"],
        span_mm=options["spread"] * 2000,
        base_x_m=m.body(1).pos[0],
        base_y_m=m.body(1).pos[1],
        base_yaw_rad=Rot.from_quat(np.roll(m.body(1).quat, -1)).as_euler("xyz")[2],
        release_raise_mm=release * 1000,
        grasp_shift_mm=shift * 1000,
        max_grasp_m_s=speeds[:, 0].max(),
        max_angular_rad_s=speeds[:, 1].max(),
        non_tip_contacts=other,
        carry_substeps=len(held),
        weak_substeps=int((held.min(axis=1) <= 0.01).sum()),
    )
    arm_ok = ((pos[:, :7] > m.jnt_range[:7, 0]) & (pos[:, :7] < m.jnt_range[:7, 1])).all()
    checks = {
        "lift": met["peak_height_mm"] > 50,
        "target": met["offset_mm"] < 9,
        "upright": angle < 5,
        "release": met["released"],
        "seat": met["supported"] and stable < 0.0006,
    }
    met["task_pass"] = all(checks.values())
    checks.update(
        loaded=met["weak_substeps"] == 0,
        drift=drift < 0.003,
        clear=not ill and not other,
        overlap=peak < 0.0015,
        joints=arm_ok and limit == 0,
        speed=met["max_arm_rad_s"] <= 2.175 and speeds[:, 0].max() <= 0.6 and speeds[:, 1].max() <= 1.5,
        workspace=radius.min() >= 0.25 and radius.max() <= 0.80 and center[:, 2].min() >= 0.01,
    )
    met["strict_pass"] = all(checks.values())
    met["failures"] = "|".join(k for k, vv in checks.items() if not vv)
    print(options["robot"], keys[i], policy, met["strict_pass"], met["failures"], flush=True)
    if save:
        save.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            save / (keys[i] + "_" + policy + ".npz"),
            qpos=states,
            torques=torques,
            forces=forces,
            support=support,
            palm=palm,
            orientation=P.as_matrix(),
            phase=phase,
            center=center,
            axes=G.as_matrix(),
            arm=q,
        )
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in met.items()}
