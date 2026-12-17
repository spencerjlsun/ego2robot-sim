"""Retarget the five tabletop programs to a Panda and stock Allegro right hand."""

import functools
import json
import sys
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from posture import ASSETS, D
from posture import fit as fit_posture

sys.path.insert(0, str(D.parents[1] / "studio13"))
from convert import (
    Rot,
    fmt,
    keys,
    plan,
    quat,
    ry,
    rz,
    specs,
)

fit = functools.lru_cache(maxsize=None)(fit_posture)
cfgs = json.loads((D.parents[1] / "studio13/candidates.json").read_text())


@functools.lru_cache(None)
def prep(i, robot="panda"):
    options = cfgs[keys[i]]
    _, src, cfg, params = plan(i, **options)
    _, xyz, T, w, phase, _, _ = params
    tree = ET.parse(ASSETS / "panda_allegro.xml").getroot()
    tree.find("compiler").set("meshdir", str(ASSETS))
    tree.find("option").attrib.update(src.find("option").attrib)
    world = tree.find("worldbody")
    for ob in list(src.find("worldbody")):
        if ob.get("name") in ["obj_target", "obj_load", "table"]:
            world.append(ob)
    # Arm positions, velocities and accelerations use the prescribed-motion protocol.
    # Disable original arm actuators to avoid a second, competing arm controller.
    acts = tree.find("actuator")
    for a in list(acts)[:7]:
        acts.remove(a)
    if robot == "iiwa":
        sys.path.insert(0, str(ASSETS))
        try:
            from mjcf import load
        finally:
            sys.path.pop(0)
        arm = load(ASSETS / "iiwa14/iiwa14.xml", "iiwa_")
        for group in ("asset", "default"):
            tree.find(group).extend(arm.find(group))
        contacts = tree.find("contact")
        contacts.remove(contacts.find("exclude[@body1='link0']"))
        if arm.find("contact") is not None:
            contacts.extend(arm.find("contact"))
        link0 = world.find("body[@name='link0']")
        hand = link0.find(".//body[@name='tool_palm']")
        world.remove(link0)
        base = arm.find("worldbody/body")
        wrist = base.find(".//body[@name='iiwa_link7']")
        flange = float(wrist.find("site[@name='iiwa_attachment_site']").get("pos").split()[2])
        # The stock 95 mm length runs from the base of the palm to the finger roots.
        hand.attrib.update(pos=fmt([0, 0, flange + 0.095]), quat="1 0 0 0")
        wrist.append(hand)
        world.insert(0, base)
    return tree, cfg, xyz, T, w, phase


def mkmodel(tree, base, yaw):
    arm = tree.find("worldbody/body")
    arm.attrib.update(pos=fmt(base), quat=fmt(quat(rz(yaw))))
    return mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def ik(m, xyz, T, seed=None):
    d = mj.MjData(m)
    body = m.body("tool_palm").id
    J = np.zeros((6, m.nv))
    lo, hi = m.jnt_range[:7].T
    if seed is None and m.body(1).name.startswith("iiwa_"):
        seed = [0, 0.3, 0, -1.88, 0, 0.96, 0]
    q = np.array([0, -0.35, 0, -2.2, 0, 1.8, 0.78] if seed is None else seed, float)
    ans = []
    for i, (p, U) in enumerate(zip(xyz, T.as_matrix())):
        for _ in range(70):
            d.qpos[:7] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            pos = d.xpos[body]
            e = np.concatenate((p - pos, Rot.from_matrix(U @ d.xmat[body].reshape(3, 3).T).as_rotvec()))
            if np.linalg.norm(e) < 1.0e-9:
                break
            mj.mj_jac(m, d, J[:3], J[3:], pos, body)
            j = J[:, :7]
            delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-7 * np.eye(6), e)
            q = np.clip(q + delta / max(1.0, np.abs(delta).max() / 0.19), lo + 0.012, hi - 0.012)
        if np.linalg.norm(e) > 1.0e-6:
            raise ValueError((i, q.round(2), np.round(e, 3)))
        ans.append(q.copy())
    return np.array(ans)


def target(
    i, flip=0, dist=0.57, yaw=0, spread=0.017, tilt=55, dz=0, station=None, thumb=1.396, robot="panda"
):
    tree, cfg, xyz, T, w, phase = prep(i, robot)
    options = cfgs[keys[i]]
    width = specs[i][9][1]
    offset, angle, closed, opened = fit(width, spread, tilt, thumb)
    G = T * rz((options["flip"] + flip) * np.pi - np.pi / 2)
    if i == 4:
        # Align fitted faces with the original body, cancelling the two-jaw tool's 13 degree pitch.
        G = G * Rot.from_euler("x", -np.deg2rad(13) * (-1) ** flip)
    P = G * ry(-angle)
    center = xyz - G.apply([0, 0, dz])
    palm = center - G.apply(offset)
    if station is None:
        axis = G[[0, -1]].apply([1, 0, 0]).mean(0)
        axis[2] = 0
        axis = rz(np.deg2rad(yaw)).apply(axis) / np.linalg.norm(axis)
        base = (np.array(cfg["initial"]) + cfg["goal"]) / 2 + dist * axis
        base[2] = 0
        byaw = np.arctan2(-axis[1], -axis[0])
    elif station == "source":
        base = cfg["mount"]["translation_xyz"]
        byaw = np.deg2rad(cfg["mount"]["yaw_deg"])
    else:
        base, byaw = station
    m = mkmodel(tree, base, byaw)
    return m, palm, P, center, G, w, opened, closed, phase, cfg
