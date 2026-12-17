"""Paired arm+hand substitutions for 64 episodes, with two different dexterous wrists."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "studio12" / "transfer"))
import measure as benchmark
from measure import (
    Clip,
    read,
    write,
    table,
    evaluate,
    info,
    score,
    group,
    shift,
    REGISTRY,
    replace,
    Rot,
    ProcessPoolExecutor,
    np,
    mj,
    itertools,
    time,
    argparse,
)
import shutil
from station import run as station_test, DISTANCES
from sim.embodiments import ASSETS, load, attach, ET

ROBOTS = ("panda", "iiwa", "ur5e", "dexterous_allegro", "iiwa_allegro")
HANDS = ROBOTS[-2:]


def assemble(path):
    """Match the 95 mm palm depth and task frame on the released Panda–Allegro."""
    arm = load(ASSETS / "iiwa14/iiwa14.xml")
    hand = load(ASSETS / "wonik_allegro/right_hand.xml", "tool_")
    flange = arm.find(".//body[@name='link7']")
    site = flange.find("site[@name='attachment_site']")
    pose = np.fromstring(site.get("pos"), sep=" ")
    assert np.allclose(pose, [0, 0, 0.045])
    palm = attach(arm, flange, hand)
    palm.attrib.update(pos="0 0 .140", quat="1 0 0 0")
    ET.SubElement(palm, "site", name="eef", pos=".055 0 .083", group="4")
    arm.set("model", "iiwa_allegro")
    ET.ElementTree(arm).write(path)
    m = mj.MjModel.from_xml_path(str(path))
    assert m.nq == 23 and m.nu == 23


def configure(path):
    REGISTRY["iiwa_allegro"] = replace(REGISTRY["iiwa"], xml=str(path.resolve()), jaw_width=None)


def prepare(original, extra, out):
    """Create an index with the historical schema. Preserve motion files byte for byte."""
    out.mkdir(parents=True, exist_ok=True)
    prior = sorted(v["id"] for v in read(original / "manifest.json")["tasks"])
    new = sorted(p.parent.name for p in extra.glob("*/motion.npz"))
    assert (len(prior), len(new), len(set(prior + new))) == (59, 5, 64)
    for k in prior:
        link = out / k
        if link.is_symlink():
            link.unlink()
        link.symlink_to(original / k, target_is_directory=True)
    for k in new:
        p = out / k
        p.mkdir(exist_ok=True)
        src = extra / k
        for f in ["fit.json", "scene.xml", "motion.npz"]:
            shutil.copyfile(src / f, p / f)
        meta = read(src / "task_analysis.json")
        meta.update(family="Additional Ego", mode="Supplement")
        write(p / "task_analysis.json", meta)
        write(p / "provenance.json", dict(files=[dict(source_url=meta["source"]["url"])]))
        fit = read(p / "fit.json")
        mount = fit["mount"]
        matrix = Rot.from_euler("z", mount["yaw_deg"], degrees=True).as_matrix()
        write(
            p / "camera.json",
            dict(
                K=fit["K"],
                R_world_to_camera=fit["R"],
                t_world_to_camera_m=fit["t"],
                arm_mounts=dict(
                    arm=dict(R_world_from_base=matrix, t_world_from_base_m=mount["translation_xyz"])
                ),
            ),
        )
    link = out / "model"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(extra / "model", target_is_directory=True)
    write(out / "index.json", dict(prior=prior, additional=new))
    return prior + new


# Identical search to studio12/transfer/measure.target, extending its conditions to both hands.
def target(c, robot, out, save):
    c.use(robot)
    na = c.na
    choices = []
    if robot == "panda":
        choices.append(evaluate(c, [0] * na, "saved"))
    else:
        # A single fixed half turn swaps opposing pads on the same jaw along the entire trajectory.
        allowed = ([180, 0] if robot == "iiwa" else [0, 180]) if robot not in HANDS else [0]
        for a in allowed:
            choices.append(evaluate(c, [a] * na))
            if choices[-1][0]["motion_pass"]:
                break
    fixed = min(choices, key=lambda v: score(v[0]))
    count = len(choices)
    if not fixed[0]["motion_pass"] and robot != "panda":
        allturns = list(itertools.product(allowed, repeat=na))
        for turns in allturns:
            if len(set(turns)) > 1:
                choices.append(evaluate(c, turns))
            choices.append(evaluate(c, turns, "reverse"))
            if choices[-1][0]["motion_pass"]:
                break
        # Two fixed, deterministic null-space seeds. No arm is moved in the world.
        if robot in ("iiwa", *HANDS) and not any(v[0]["motion_pass"] for v in choices):
            for delta in [-0.86, 0.86]:
                for turns in allturns:
                    start = c.q.copy()
                    start[:, c.ji[:, 0]] += delta
                    start[:, c.ji[:, 2]] -= delta
                    choices.append(evaluate(c, turns, "elbow_" + str(delta), start))
                    if choices[-1][0]["motion_pass"]:
                        break
                if choices[-1][0]["motion_pass"]:
                    break

    def retimed(ch):
        row, obs, r, turns, branch = ch
        factor = max(
            1.0, row["max_speed_m_s"] / 0.6, row["max_omega_rad_s"] / 1.5, row["max_joint_rad_s"] / 2.175
        )
        if factor > 1.0 and factor <= 1.5 and row["failures"] == "speed":
            scale = min(1.5, factor * 1.001)
            return c.assess(obs, c.xyz, r, scale), obs, r, turns, branch, scale
        return (*ch, 1.0)

    plans = [retimed(ch) for ch in choices]
    # Preserve the original candidate when it already passes.
    replanned = (
        (*fixed, 1.0)
        if fixed[0]["motion_pass"]
        else min(plans, key=lambda v: (not v[0]["motion_pass"], v[-1], score(v[0])))
    )
    if save:
        data = {}
        for label, choice in [("fixed", fixed), ("replan", replanned)]:
            for key, a in zip(("qpos", "fk", "rotation", "overlap"), choice[1]):
                data[f"{label}_{key}"] = a
        np.savez_compressed(out / "states" / f"{c.k}_{robot}.npz", **data)
    result = []
    for protocol, (row, obs, r, turns, branch, scale), n in [
        ("fixed", (*fixed, 1.0), count),
        ("replan", replanned, len(choices)),
    ]:
        result.append(
            dict(
                **info(c),
                robot=robot,
                reference=robot == "panda",
                protocol=protocol,
                pad_deg="|".join(str(k) for k in turns),
                branch=branch,
                clock_factor=scale,
                candidates=n,
                **row,
            )
        )
    return result


def job(args):
    source, out, k, i = args
    t = time.perf_counter()
    c = Clip(source / k)
    offsets = shift(c, i)
    rows = []
    for robot in ROBOTS:
        rows.extend(target(c, robot, out, True))
    elapsed = time.perf_counter() - t
    stations = station_test((source, out, k, True))
    print(k, round(elapsed, 1), "".join(str(int(r["motion_pass"])) for r in rows), flush=True)
    return (
        offsets,
        rows,
        stations,
        dict(id=k, elapsed_s=elapsed, station_s=time.perf_counter() - t - elapsed),
    )


def summarize(offsets, rows):
    summary = benchmark.summary(offsets, rows)
    for label in ["fixed", "replan"]:
        tests = [r for r in rows if r["protocol"] == label]
        summary[label]["iiwa_allegro"] = group([r for r in tests if r["robot"] == "iiwa_allegro"])
        summary[label]["changed_hands"] = group([r for r in tests if r["robot"] in HANDS])
        summary[label]["changed_original_three"] = group([r for r in tests if r["robot"] in ROBOTS[1:-1]])
    summary["gains"]["iiwa_allegro"] = sum(
        not a["motion_pass"] and b["motion_pass"] and b["clock_factor"] == 1
        for a, b in zip(rows[::2], rows[1::2])
        if a["robot"] == "iiwa_allegro"
    )
    return summary


def stations_summary(results, rows):
    baseline = {r["id"]: r for r in rows if r["protocol"] == "fixed" and r["robot"] == "iiwa"}
    for rr in results:
        r = rr[0]
        assert r["motion_pass"] == baseline[r["id"]]["motion_pass"]
        assert abs(r["max_tcp_mm"] - baseline[r["id"]]["max_tcp_mm"]) < 1e-8
    stats = []
    for i, dist in enumerate(DISTANCES):
        sub = [r[i] for r in results]
        stats.append(
            dict(
                setback_m=dist,
                **group(sub),
                by_family={
                    k: group([r for r in sub if r["category"] == k])
                    for k in sorted(set(r["category"] for r in sub))
                },
                gains=sum(not a[0]["motion_pass"] and a[i]["motion_pass"] for a in results),
                losses=sum(a[0]["motion_pass"] and not a[i]["motion_pass"] for a in results),
            )
        )
    return dict(
        protocol="Both bases move along their local negative X axes. World paths and timing stay fixed.",
        stations=stats,
        any_station=sum(any(r["motion_pass"] for r in a) for a in results),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (work / "states").mkdir(exist_ok=True, parents=True)
    t = time.time()
    source = work / "index"
    keys = prepare(args.source.resolve(), args.extra.resolve(), source)
    model = work / "iiwa_allegro.xml"
    assemble(model)
    with ProcessPoolExecutor(args.workers, initializer=configure, initargs=(model,)) as pool:
        batches = list(pool.map(job, [(source, work, k, i) for i, k in enumerate(keys)]))
    offsets, rows, stations, times = zip(*batches)
    offsets = sum(offsets, [])
    rows = sum(rows, [])
    table(out / "registration.csv", offsets)
    table(out / "transfer.csv", rows)
    table(out / "times.csv", times)
    table(out / "station.csv", sum(stations, []))
    report = stations_summary(stations, rows)
    report["worker_s"] = sum(r["station_s"] for r in times)
    report["timing"] = "Station processing shares the wall interval in summary.json."
    write(out / "station.json", report)
    summary = summarize(offsets, rows)
    summary.update(
        start_epoch=t,
        end_epoch=time.time(),
        wall_s=time.time() - t,
        workers=args.workers,
        episodes=len(keys),
        mujoco=mj.__version__,
        seed_base=62000,
    )
    write(out / "summary.json", summary)
    print("Finished", summary["wall_s"])


if __name__ == "__main__":
    main()
