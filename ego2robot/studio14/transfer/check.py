"""Independent MuJoCo Python readback and source-video bootstrap of the merged study."""

from run import ROBOTS, configure, np, Path, time, argparse, read, write, table, Clip, mj
from verify import groupby_source, bootstrap, rows, yes
from collections import defaultdict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    work = args.work.resolve()
    out = args.out.resolve()
    configure(work / "iiwa_allegro.xml")
    source = work / "index"
    start = time.time()
    index = read(source / "index.json")
    keys = index["prior"] + index["additional"]
    groups = groupby_source(source, keys)
    a = rows(out / "registration.csv")
    b = rows(out / "transfer.csv")
    d = rows(out / "station.csv")
    e = rows(out / "bottles.csv") + rows(out / "objects.csv")
    assert len(a) == 3840 and len(b) == 640 and len(d) == 320 and len(e) == 126
    report = read(out / "summary.json")
    # Paired shifts, preserved offsets and aggregate counts
    change = defaultdict(list)
    for i, k in enumerate(keys):
        series = a[60 * i : 60 * i + 60]
        seed = 62000 + i
        for j, xy in enumerate(np.random.default_rng(seed).uniform(-0.01, 0.01, (30, 2))):
            f, g = series[2 * j : 2 * j + 2]
            assert f["method"] == "fixed" and g["method"] == "retarget"
            for r in (f, g):
                assert (
                    r["id"] == k
                    and int(r["draw"]) == j
                    and np.array_equal(xy, [float(r["dx_m"]), float(r["dy_m"])])
                )
                assert yes(r["motion_pass"]) == (not r["failures"])
                assert yes(r["all_ik"]) == (
                    float(r["max_tcp_mm"]) <= 1 and float(r["max_angle_rad"]) <= 0.01
                )
            assert abs(1000 * np.linalg.norm(xy) - float(f["rms_tcp_mm"])) < 1e-5
            change[k].append(int(yes(g["motion_pass"])) - int(yes(f["motion_pass"])))
    for method in ("fixed", "retarget"):
        assert (
            sum(yes(v["motion_pass"]) for v in a if v["method"] == method)
            == report["sensitivity"][method]["passed"]
        )
    # Readback in MuJoCo Python, independent from C++ FK and collision measurement.
    seen = set()
    count = 0
    arm_samples = 0
    worst = [0.0, 0.0, 0.0]
    shift = defaultdict(list)
    ranges = []
    for k in keys:
        c = Clip(source / k)
        for r in (r for r in a + b + d + e if r["id"] == k):
            assert r["motion_sha256"] == c.hash
        assert len(c.z["qpos"]) == c.n
        for field, pts in [
            ("tcp_world", c.xyz),
            ("objects_world", c.z["objects_xyz_world_m"]),
            ("tcp_local", c.z["eef_xyz_base_m"]),
        ]:
            vals = pts.reshape(-1, 3)
            ranges.append(
                dict(
                    id=k,
                    field=field,
                    **{
                        ax + "_" + name: fn(vals[:, h])
                        for h, ax in enumerate("xyz")
                        for name, fn in [("min", np.min), ("max", np.max)]
                    },
                )
            )
        for rc in (rr for rr in b if rr["id"] == k):
            key = (k, rc["robot"], rc["protocol"])
            assert key not in seen
            seen.add(key)
            c.use(rc["robot"])
            m = c.s.model
            state = mj.MjData(m)
            with np.load(work / "states" / f"{k}_{rc['robot']}.npz") as z:
                q, x, r, h = [z[rc["protocol"] + "_" + s] for s in ["qpos", "fk", "rotation", "overlap"]]
            assert len(q) == c.n and np.isfinite(q).all()
            X = np.empty_like(x)
            R = np.empty_like(r)
            H = np.zeros(len(q))
            for i, point in enumerate(q):
                state.qpos[:] = point
                mj.mj_forward(m, state)
                X[i] = state.site_xpos[c.sites]
                R[i] = state.site_xmat[c.sites].reshape(c.na, 3, 3)
                if state.ncon:
                    H[i] = max(0.0, -state.contact.dist.min())
            errors = [np.max(np.abs(A - B)) for A, B in ((x, X), (r, R), (h, H))]
            assert max(errors) < 1e-8, (k, key, errors)
            worst = np.maximum(worst, errors)
            goal = c.R.copy()
            for h, v in enumerate(rc["pad_deg"].split("|")):
                if int(v):
                    goal[:, h, :, :2] *= -1
            assessed = c.assess((q, X, R, H), c.xyz, goal, float(rc["clock_factor"]))
            for label, value in assessed.items():
                if isinstance(value, (bool, str)):
                    assert str(value) == rc[label]
                else:
                    assert np.isclose(float(rc[label]), value, atol=1e-8, rtol=1e-9)
            count += c.n
            arm_samples += c.n * c.na
        station = [r for r in d if r["id"] == k]
        assert len(station) == 5
        shift[k].append(int(yes(station[2]["motion_pass"])) - int(yes(station[0]["motion_pass"])))
    table(out / "xyz_ranges.csv", ranges)
    for robot in ROBOTS:
        for label in ["fixed", "replan"]:
            batch = [r for r in b if r["robot"] == robot and r["protocol"] == label]
            assert (
                len(batch) == 64
                and sum(yes(r["motion_pass"]) for r in batch) == report[label][robot]["passed"]
            )
    for st in read(out / "station.json")["stations"]:
        assert st["passed"] == sum(
            yes(r["motion_pass"]) for r in d if float(r["setback_m"]) == st["setback_m"]
        )
    for source_table, batch_size in [("bottles", 16), ("objects", 5)]:
        for v in read(out / (source_table + ".json"))["cases"]:
            trials = [
                r
                for r in rows(out / (source_table + ".csv"))
                if r["robot"] == v["robot"] and float(r["setback_m"]) == v["setback_m"]
            ]
            assert len(trials) == batch_size
            for k in ["motion_pass", "physics_pass", "terminal_pass", "task_and_motion"]:
                assert sum(yes(r[k]) for r in trials) == v[k]
    for r in e:
        assert yes(r["task_and_motion"]) == (yes(r["motion_pass"]) and yes(r["physics_pass"]))
        assert yes(r["physics_pass"]) == (not r["physical_failures"])
        with np.load(
            work / "states" / f"{r['id']}_object_{r['robot']}_{round(float(r['setback_m']) * 1000)}.npz"
        ) as z:
            assert int(r["substeps"]) == len(z["pad_N"]) == 32 * (len(z["qpos"]) - 1) + 1
            assert np.allclose(
                z["qpos"][-1, 9:12], [float(r[s]) for s in ["end_x_m", "end_y_m", "end_z_m"]]
            )
            if yes(r["physics_pass"]):
                assert int(r["weak_contact_substeps"]) == 0 and int(r["unexpected_contacts"]) == 0
                assert float(r["max_drift_mm"]) < 3 and float(r["max_overlap_mm"]) <= 3
                assert not (z["pad_N"][-384:].min(1) > 0.01).any()
                if r["id"] in index["additional"]:
                    assert (
                        np.linalg.norm(z["qpos"][-1, 9:12] - read(source / r["id"] / "fit.json")["goal"])
                        < 0.009
                    )
                    assert float(r["max_overlap_mm"]) < 1.5
                else:
                    assert z["in_basket"][-384:].all()
    assert count == 230560 and arm_samples == 375500
    result = dict(
        verified=True,
        wall_s=time.time() - start,
        transfer_rows=len(seen),
        transfer_frames=count,
        arm_samples=arm_samples,
        max_fk_m=worst[0],
        max_rotation_element=worst[1],
        max_overlap_discrepancy_m=worst[2],
        offset_comparison_rows=len(a),
        station_rows=len(d),
        dynamic_trials=len(e),
        registration_gain_pp=bootstrap(groups, change),
        iiwa_100mm_gain_pp=bootstrap(groups, shift),
        source_groups=groups,
    )
    write(out / "verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
