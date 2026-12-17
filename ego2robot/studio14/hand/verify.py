"""Check the recorded arm poses and read back the free object and fingertip loads."""

import argparse
import csv
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from experiment import keys, target
from settings import settings


def check(directory, states):
    t = time.time()
    rows = list(csv.DictReader((directory / "trials.csv").open()))
    assert len({(v["id"], v["robot"], v["policy"]) for v in rows}) == len(rows) == 30
    assert {v["id"] for v in rows} == set(keys)
    errors = []
    signals = []
    force_log = {}
    paired = {}
    verified = []
    for row in rows:
        name, robot, policy = (row[k] for k in ("id", "robot", "policy"))
        idx = keys.index(name)
        options = settings(idx, robot)
        if policy == "fixed_span":
            options["spread"] = 0.017
        m, *_, cfg = target(
            idx, **{k: v for k, v in options.items() if k not in ("K", "F", "release", "shift")}
        )
        a = np.load(states / robot / (name + "_" + policy + ".npz"))
        q = a["qpos"]
        ls = a["forces"]
        phase = a["phase"]
        assert q.shape == (int(row["frames"]), 30) and ls.shape == (int(row["substeps"]), 4)
        assert m.nq == 30 and m.neq == 0 and m.jnt_type[23] == mj.mjtJoint.mjJNT_FREE
        assert np.isfinite(q).all() and np.isfinite(ls).all()
        assert np.allclose(q[0, 23:], m.qpos0[23:])
        assert abs(a["torques"]).max() <= 0.45
        paired[(name, robot, policy)] = q
        d = mj.MjData(m)
        palm = m.body("tool_palm").id
        obj = m.body("obj_load").id
        delta = []
        palm_pos = []
        xyz = []
        vertical = []
        peak = 0.0
        for frame, s in enumerate(q):
            d.qpos[:] = s
            mj.mj_forward(m, d)
            xyz.append(d.xpos[obj].copy())
            vertical.append(d.xmat[obj][8])
            R = d.xmat[palm].reshape(3, 3)
            delta.append(
                [
                    np.linalg.norm(d.xpos[palm] - a["palm"][frame]),
                    np.linalg.norm(R - a["orientation"][frame]),
                ]
            )
            palm_pos.append((d.xpos[obj] - d.xpos[palm]) @ R)
            for c in d.contact:
                peak = max(peak, -c.dist)
                n, k = (m.geom_bodyid[g] for g in c.geom)
                assert obj in (n, k)
                h = k if n == obj else n
                assert m.body(h).name in (
                    "world",
                    "obj_target",
                    "tool_ff_tip",
                    "tool_mf_tip",
                    "tool_th_tip",
                )
            if policy == "tripod":
                signals.append(
                    [name, robot, frame, round(frame / 30, 8), phase[frame], *ls[frame * 32], *s]
                )
        assert peak * 1000 <= float(row["peak_overlap_mm"]) + 1.0e-7
        errors.append(np.max(delta, axis=0))
        xyz = np.array(xyz)
        palm_pos = np.array(palm_pos)
        carry = np.flatnonzero(np.isin(phase, ["lift", "turn", "transfer", "lower"]))
        readback = ls[carry[0] * 32 : carry[-1] * 32 + 1, :3]
        weak = (readback.min(axis=1) <= 0.01).sum()
        grip_change = np.linalg.norm(palm_pos[carry] - palm_pos[carry[0]], axis=1).max()
        endpoint = np.linalg.norm(xyz[-1] - cfg["goal"])
        assert abs(float(row["offset_mm"]) - endpoint * 1000) < 1.0e-6
        assert abs(float(row["drift_mm"]) - grip_change * 1000) < 1.0e-4
        assert int(row["weak_substeps"]) == weak
        assert int(row["carry_substeps"]) == len(readback)
        task = (
            xyz[:, 2].max() > 0.05
            and endpoint < 0.009
            and vertical[-1] > np.cos(np.deg2rad(5))
            and ls[-384:].max() < 0.01
            and np.linalg.norm(xyz[-12:] - xyz[-1], axis=1).max() < 0.0006
            and a["support"][-320:].all()
        )
        assert task == (row["task_pass"] == "True")
        strict = (
            task
            and weak == 0
            and grip_change < 0.003
            and float(row["peak_overlap_mm"]) < 1.5
            and int(row["unexpected"]) == 0
            and float(row["joint_overrun_rad"]) == 0
        )
        assert strict == (row["strict_pass"] == "True")
        if strict:
            verified.append([name, robot, policy])
        force_log[robot + "__" + name + "__" + policy] = ls
    for k in keys:
        for r in ["panda", "iiwa"]:
            nominal = paired[(k, r, "tripod")]
            assert np.array_equal(nominal[:, :7], paired[(k, r, "no_preload")][:, :7])
            if keys.index(k) not in (2, 4):
                assert np.array_equal(nominal, paired[(k, r, "fixed_span")])
    assert max(np.max(errors, axis=0)) < 1.0e-6
    header = (
        ["id", "robot", "frame_idx", "timestamp_s", "phase", "index_N", "middle_N", "thumb_N", "ring_N"]
        + [f"arm_{j + 1}_rad" for j in range(7)]
        + [f"{f}_{j}_rad" for f in ("ff", "mf", "rf", "th") for j in range(4)]
        + ["object_" + x for x in ("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz")]
    )
    with (directory / "signals.csv").open("w", newline="") as f:
        data = csv.writer(f)
        data.writerow(header)
        data.writerows(signals)
    np.savez_compressed(directory / "forces_960hz.npz", **force_log)
    report = {
        "checked_trials": len(rows),
        "frames": sum(int(v["frames"]) for v in rows),
        "contact_substeps": sum(int(v["substeps"]) for v in rows),
        "peak_position_residual_m": float(np.max(errors, axis=0)[0]),
        "peak_rotation_frobenius": float(np.max(errors, axis=0)[1]),
        "verified_strict": len(verified),
        "passed": True,
        "wall_s": time.time() - t,
    }
    (directory / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--save", required=True, type=Path)
    args = parser.parse_args()
    check(args.out, args.save)
