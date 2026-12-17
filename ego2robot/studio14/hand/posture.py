"""Fit a three-finger precision grasp with unmodified Allegro capsule geometry."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

D = Path(__file__).resolve().parent
ASSETS = D.parents[1] / "assets/robots"


def fit(width=0.047, spread=0.017, tilt=55, thumb=1.396, verbose=False):
    m = mj.MjModel.from_xml_path(str(ASSETS / "panda_allegro.xml"))
    d = mj.MjData(m)
    ff = [m.body(f"tool_{s}_tip").id for s in ("ff", "mf", "th")]
    ids = [i for i in range(m.ngeom) if m.geom_bodyid[i] in ff and m.geom_contype[i]]
    hand = m.body("tool_palm").id
    d.qpos[15:19] = [-0.18, -0.1, 0.1, 0.5]
    idx = np.r_[7:15, 19:23]
    lo, hi = m.jnt_range[idx].T
    hi[8] = thumb
    seed = np.array([-0.17, 0.5, 0.88, 0.7, 0.15, 0.5, 0.88, 0.7, min(1.32, thumb - 0.05), 0.3, 1.45, 0.9])
    tilt = np.deg2rad(tilt)

    def measure(q, step=0):
        pars = q[:12]
        pos = q[12:15]
        a = q[15]
        R = Rotation.from_euler("y", -a).as_matrix()
        d.qpos[idx] = pars
        mj.mj_fwdPosition(m, d)
        A = d.xmat[hand].reshape(3, 3) @ R.T
        axes = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2] @ A
        tips = (d.geom_xpos[ids] - d.xpos[hand]) @ A + axes * m.geom_size[ids, 1, None]
        dist = width / 2 + 0.012 + step
        target = np.array([[-dist, spread, 0], [-dist, -spread, 0], [dist, 0, 0]])
        return tips - pos - target, axes

    def loss(q):
        diff, axes = measure(q)
        return np.r_[
            diff.ravel() * 1000,
            (axes - [[0.72, 0, 0.68], [0.72, 0, 0.68], [-0.72, 0, 0.68]]).ravel(),
            np.minimum(axes[:, 2] - 0.12, 0) * 10,
            np.minimum(axes[:, 0] * [1, 1, -1] - 0.22, 0) * 10,
            (q[:12] - seed) * 0.12,
            (q[15] - tilt) * 0.5,
        ]

    start = np.r_[seed, 0, 0.02, 0.08, tilt]
    sol = least_squares(
        loss,
        start,
        bounds=(np.r_[lo + 0.03, -0.10, -0.03, 0.045, 0.35], np.r_[hi - 0.03, 0.1, 0.06, 0.16, 1.6]),
        max_nfev=110,
    )
    q = sol.x
    diff, axes = measure(q)
    closed = d.qpos[7:].copy()

    def open_loss(x):
        off, vec = measure(np.r_[x, q[12:]], 0.007)
        return np.r_[
            off.ravel() * 1000,
            (vec - axes).ravel(),
            np.minimum(vec[:, 2] - 0.05, 0) * 10,
            (x - q[:12]) * 0.15,
        ]

    x = least_squares(open_loss, q[:12], bounds=(lo + 0.003, hi - 0.003), max_nfev=100).x
    off, vec = measure(np.r_[x, q[12:]], 0.007)
    opened = d.qpos[7:].copy()
    if verbose:
        print(
            "width",
            width,
            "angle",
            np.degrees(q[-1]),
            "offset",
            q[12:15].round(4),
            "diff mm",
            np.abs(diff).max() * 1000,
            "diff open",
            np.abs(off).max() * 1000,
        )
        print(
            "axes",
            axes.round(2),
            "open",
            vec.round(2),
            "closed",
            closed.round(2),
            "opened",
            opened.round(2),
        )
    return q[12:15], q[-1], closed, opened


if __name__ == "__main__":
    for w in [0.047, 0.035, 0.05, 0.061]:
        fit(w, verbose=True)
