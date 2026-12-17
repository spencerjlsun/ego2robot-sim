"""Recompute the observed centroid and matched inference results offline, without new model calls."""

import argparse, sys, subprocess, json, os, csv, hashlib, shutil, zipfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
D = R.parent / "docs"
T = R.parent / "paper/tables"
L = R / "lab14"


def run():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--images", action="store_true", help="Also recompute image agreement from original source videos."
    )
    p.add_argument("--masks", action="store_true", help="Rerender robot visibility with OpenGL.")
    p.add_argument("--input", type=Path, default=R / "lab13/videos")
    args = p.parse_args()

    def read(p):
        return json.loads(p.read_text())

    def save(p, x):
        p.write_text(json.dumps(x, indent=2))

    def rows(p):
        return list(csv.DictReader(p.open()))

    def keep(p, d, key):
        a = [x for x in rows(p) if x[key] not in ids]
        with d.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(a[0]))
            w.writeheader()
            w.writerows(a)

    def compare(name):
        a = rows(L / "tables" / name)
        b = rows(T / name)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            for k in x:
                if x[k] != y[k]:
                    assert abs(float(x[k]) - float(y[k])) < 1e-6, (k, x[k], y[k])
        print("verified", name, len(a))

    if (L / "inference/ledger").exists():
        raise RuntimeError("Use a clean checkout for offline verification.")
    ids = {x["id"] for x in rows(T / "supplement/supplement.csv")}
    assert len(ids) == 5
    ref = L / "previous"
    extra = L / "ego5"
    for path in [
        ref / "scale",
        ref / "inference",
        L / "tables/scale",
        L / "tables/inference",
        L / "inference",
    ]:
        path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(D / "Ego5.zip") as z:
        z.extractall(extra)
    os.environ.update(E2R_OLD=str(ref), E2R_EGO5=str(extra), E2R_INPUT=str(args.input.resolve()))
    keep(T / "scale/points.csv", ref / "scale/points.csv", "id")
    for name, key in [("exp4", "id"), ("receipts", "episode_id")]:
        keep(T / "inference" / (name + ".csv"), ref / "inference" / (name + ".csv"), key)
    for rel in [
        "inference/paired.csv",
        "scale/silhouettes.json",
        "inference/design14.json",
        "inference/receipts14.csv",
    ]:
        shutil.copyfile(T / rel, (ref if rel.endswith("paired.csv") else L / "tables") / rel)
    for folder in ["programs14", "references14"]:
        shutil.copytree(
            T / "inference" / folder,
            L / "tables/inference/programs14" if folder == "programs14" else L / "inference",
            dirs_exist_ok=True,
        )
    g = read(T / "inference/design.json")
    g.pop("extension")
    g["selection"] = [t for t in g["selection"] if t["id"] not in ids]
    save(ref / "inference/design.json", g)
    save(
        ref / "inference/references.json",
        {k: v for k, v in read(T / "inference/references.json").items() if k not in ids},
    )
    old = rows(ref / "inference/exp4.csv")
    save(
        ref / "inference/summary.json",
        dict(distinct=len({(x["id"], x["dx"], x["dy"]) for x in old}), simulation_seconds=0.0),
    )

    def invoke(path):
        subprocess.run([sys.executable, str(R / "studio14" / path)], check=True, cwd=R)

    invoke("inference/evaluate14.py")
    compare("inference/exp4.csv")
    compare("inference/policies.csv")
    assert (
        read(L / "tables/inference/summary.json")["distinct"]
        == read(T / "inference/summary.json")["distinct"]
    )
    if args.masks:
        invoke("scale/masks.py")
        assert read(L / "tables/scale/silhouettes.json") == read(T / "scale/silhouettes.json")
    if args.images:
        invoke("scale/agree.py")
        compare("scale/points.csv")
        compare("scale/clips.csv")


if __name__ == "__main__":
    run()
