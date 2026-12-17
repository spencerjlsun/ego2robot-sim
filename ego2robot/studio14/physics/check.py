"""Compare trial rows and re-score forces, poses and contact flags from raw files."""

import csv
import gzip
import hashlib

from studio14.physics.run import IDS, Single, evaluate, np
from studio14.physics.study import parser, draws, read


def records(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(a, b):
    assert len(a) == len(b)
    for i, (u, v) in enumerate(zip(a, b)):
        assert u.keys() == v.keys()
        for k in u.keys() - {"elapsed_s", "rollout_s"}:
            if u[k] != v[k]:
                assert np.isclose(float(u[k]), float(v[k]), rtol=1e-6, atol=1e-8), (i, k, u[k], v[k])


def verify(args):
    for folder, files in {
        "robust": [
            "exp5_stress_trials.csv",
            "exp5_robustness.csv",
            "stress_paired.csv",
            "stress_by_clip.csv",
        ],
        "control": [
            "single_trials.csv",
            "single_controls.csv",
            "grip_samples.csv.gz",
            "grip_intervals.csv",
            "grip_family.csv",
            "grip_readback.csv",
            "grip_recordings.csv",
        ],
    }.items():
        for path in files:
            compare(records(args.baseline / folder / path), records(args.dest / folder / path))
    stress_rows = records(args.dest / "robust/exp5_stress_trials.csv")
    controls = records(args.dest / "control/single_trials.csv")
    assert len(stress_rows) == 1015 and len(controls) == 50
    steps = 0
    for index, k in enumerate(IDS):
        s = Single(k)
        p = args.raw / "disturbance" / k
        with np.load(p / "nominal.npz") as ref:
            assert np.allclose(ref["q"], s.z["qpos"], atol=1e-5, rtol=0)
            assert evaluate(s, ref)["strict"] == 1
        for j, (dx, mass, friction) in enumerate(draws(s, 5024 + index)):
            for mode in ("fixed", "shifted") if j < 5 else ("fixed",):
                (row,) = [
                    x for x in stress_rows if x["id"] == k and x["mode"] == mode and int(x["draw"]) == j
                ]
                assert int(row["seed"]) == 5024 + index
                with np.load(p / f"{mode}{j:02}.npz") as data:
                    assert np.array_equal(data["dx"], dx)
                    assert data["mass"] == mass and data["friction"] == friction
                    result = evaluate(s, data)
                    assert all(str(value) == row[key] for key, value in result.items())
                steps += s.steps
        for row in (r for r in controls if r["id"] == k):
            assert row["paired_scene_motion_sha256"] == s.digest
            with np.load(args.raw / "controls" / k / (row["variant"] + ".npz")) as data:
                result = evaluate(s, data)
                assert all(str(value) == row[key] for key, value in result.items())
                assert hashlib.sha256(data["commands"][:, :7].tobytes()).hexdigest() == row["arm_sha256"]
                assert hashlib.sha256(data["commands"][:, 7].tobytes()).hexdigest() == row["width_sha256"]
            steps += s.steps
    assert steps == 45 * sum(
        x["steps"] for x in read(args.dest / "robust/stress_summary.json")["parity"] if x["id"] in IDS
    )
    print(f"Verified 175 disturbance trials, 50 single-load controls and {steps:,} physics steps.")


if __name__ == "__main__":
    verify(parser().parse_args())
