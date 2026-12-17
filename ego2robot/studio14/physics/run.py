"""Single-load extensions to the synchronized arm replay and Jacobian compensator."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio12/robust"))
import stress
import score as score
from compensate import Correction, fk, pulse
from stress import Rot, mj, np, read

DATA = Path(os.environ.get("E2R_EGO5", ROOT / "results/extra_bundle"))
if "E2R_EGO5" not in os.environ and not DATA.exists():
    DATA = ROOT / "lab13/Ego5"
IDS = ["block-27082", "dice-15494", "stapler-8135", "tape_measure-15517", "suz_011"]
HZ = 960
STRIDE = 32


@lru_cache(maxsize=1)
def library():
    path = Path(mj.__file__).resolve().parent
    src = Path(__file__).with_name("replay.c")
    apple = sys.platform == "darwin"
    libpath = sorted(path.glob("libmujoco.*.dylib" if apple else "libmujoco.so*"))[0]
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "dynamics.so"
        flags = ["-dynamiclib"] if apple else ["-shared", "-fPIC"]
        subprocess.run(
            [
                shutil.which("cc"),
                *flags,
                "-O3",
                "-ffp-contract=off",
                "-std=c11",
                "-I" + str(path / "include"),
                "-Wl,-rpath," + str(path),
                str(src),
                str(libpath),
                "-o",
                str(dest),
                "-lm",
            ],
            check=True,
        )
        lib = ct.CDLL(str(dest))
    lib.run.argtypes = [ct.c_void_p] * 8 + [ct.c_int] * 3 + [ct.c_void_p] * 5
    lib.run.restype = ct.c_int
    return lib


class Single(stress.Scene):
    def __init__(self, k):
        assert k in IDS
        p = DATA / k
        self.k = k
        self.family = "single"
        self.z = z = dict(np.load(p / "motion.npz", allow_pickle=False))
        self.digest = hashlib.sha256(
            (p / "scene.xml").read_bytes() + (p / "motion.npz").read_bytes()
        ).hexdigest()
        self.goal = np.array(read(p / "fit.json")["goal"])
        self.m = m = mj.MjModel.from_xml_path(str(p / "scene.xml"))
        self.n = n = len(z["qpos"])
        assert (m.nq, m.nv) == (16, 15) and abs(m.opt.timestep - 1 / HZ) < 1e-11
        assert m.joint("payload").type[0] == mj.mjtJoint.mjJNT_FREE and m.body("right_finger").id == 11
        self.arm = 1
        self.w = z["gripper_setpoint_m"]
        self.ph = z["phase"]
        self.q = z["joints_rad"][:, 0, :]
        self.joints = np.arange(7)[None, :]
        self.lim = m.jnt_range[self.joints]
        self.mount = m.body("link0").pos[None, :].copy()
        self.names = self.targets = ["obj_load"]
        self.target = np.array([m.body("obj_load").id], np.int32)
        self.pads = np.array([m.geom(h + "_pad").id for h in ("left", "right")], np.int32)
        self.obj = np.array([self.target[0], m.geom("table" if k == "suz_011" else "floor").id], np.int32)
        self.base_mass = m.body_mass.copy()
        self.base_inertia = m.body_inertia.copy()
        self.base_friction = m.geom_friction[:, 0].copy()
        self.mask = ["finger" in m.body(b).name for b in m.geom_bodyid]
        self.steps = (n - 1) * STRIDE + 1
        self.knots = np.arange(n) / 30
        self.dt = np.arange(self.steps) / HZ
        self.cmd = self.paths(self.q)
        carry = np.flatnonzero(np.isin(self.ph, ["lift", "transfer", "turn", "lower"]))
        self.carry = slice(carry[0] * STRIDE, carry[-1] * STRIDE + 1)

    def roll(self, delta, mass, friction, cmd=None):
        m = self.m
        d = mj.MjData(m)
        if cmd is None:
            cmd = self.cmd
        m.body_mass[self.target] = self.base_mass[self.target] * mass
        m.body_inertia[self.target] = self.base_inertia[self.target] * mass
        m.geom_friction[self.mask, 0] = self.base_friction[self.mask] * friction
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        d.qpos[:] = self.z["qpos"][0]
        d.qpos[:7] = cmd[0][0, :7]
        d.qpos[9:11] += np.asarray(delta).reshape(2)
        mj.mj_forward(m, d)
        q = np.empty((self.n, m.nq))
        v = np.empty((self.n, m.nv))
        force = np.zeros((self.steps, 2))
        stats = np.zeros(3)
        support = np.zeros(self.steps)
        status = library().run(
            m._address,
            d._address,
            *(x.ctypes.data for x in [*cmd, self.pads, self.target, self.obj]),
            1,
            self.steps,
            1,
            *(x.ctypes.data for x in [q, v, force, stats, support]),
        )
        assert not status and np.isfinite(q).all() and np.isclose(d.time, self.steps / HZ), (
            self.k,
            status,
        )
        return dict(q=q, v=v, force=force, stats=stats, support=support)


class Align(Correction):
    """Translation at pickup only. Fade it out while turning or transferring."""

    def __init__(self, s):
        self.s = s
        self.p, self.R, self.G = fk(s, s.q, True)
        assert np.max(np.abs(self.p - s.z["eef_xyz_world_m"])) < 1e-7
        assert (
            np.max(np.abs(self.R[:, 0] - Rot.from_quat(s.z["eef_quat_xyzw_world"][:, 0]).as_matrix()))
            < 1e-7
        )
        first = np.flatnonzero(s.ph == "approach")
        last = np.flatnonzero(np.isin(s.ph, ["transfer", "turn"]))
        self.scale = pulse(s.n, first, last)[:, None, None]


def evaluate(s, item):
    q = item["q"]
    f = item["force"]
    st = item["stats"]
    xyz = q[:, 9:12]
    axis = Rot.from_quat(np.roll(q[-1, 12:], -1)).apply([0, 0, 1])
    offset = np.linalg.norm(xyz[-1] - s.goal)
    events = dict(
        lifted=xyz[:, 2].max() > 0.05,
        upright=axis[2] > np.cos(np.deg2rad(5)),
        support=np.all(item["support"][-10 * STRIDE :] > 0.01),
        stable=np.linalg.norm(xyz[-12:] - xyz[-1], axis=-1).max() < 0.0006,
        destination=offset < 0.009,
        released=f[-12 * STRIDE :].max() <= 0.01,
    )
    active = f[s.carry].min(axis=1)
    ok = all(events.values())
    checks = dict(
        continuous=(active > 0.01).all(),
        overlap=st[0] <= 0.003,
        allowed=st[1] == 0,
        kinematic=bool(item.get("kinematic", True)),
    )
    return dict(
        task=int(ok),
        continuous=int(checks["continuous"]),
        strict=int(ok and all(checks.values())),
        loaded_contact_fraction=np.mean(active > 0.01),
        min_pad_N=active.min(),
        peak_overlap_mm=st[0] * 1000,
        unexpected_robot_contacts=int(st[1]),
        max_endpoint_error_mm=offset * 1000,
        failure="|".join(k for k, v in {**events, **checks}.items() if not v),
    )


@lru_cache(maxsize=5)
def load(k):
    s = Single(k)
    return s, Align(s)


def simulate(id, dx_m, dy_m):
    """Matched inference protocol, one world-XY anchor displacement in meters."""
    delta = np.array([[dx_m, dy_m]], float)
    if np.linalg.norm(delta) > 0.08:
        return dict(physical_task=0, physical_strict=0, continuous=0, reason="registration_outside_80mm")
    s, u = load(id)
    cmd, extra = u.adjust(delta)
    result = evaluate(s, {**s.roll(np.zeros_like(delta), 1.0, 1.0, cmd), **extra})
    return dict(
        physical_task=result["task"],
        physical_strict=result["strict"],
        continuous=result["continuous"],
        reason=result["failure"],
    )
