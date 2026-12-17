"""Rebuild the motion, alignment and free-body transfer tables from the two released archives."""

from pathlib import Path
import argparse
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, required=True, help="Directory containing the original manifest.json."
    )
    p.add_argument("--extra", type=Path, required=True, help="Directory containing the five new episodes.")
    p.add_argument(
        "--work",
        type=Path,
        required=True,
        help="Fresh scratch space for the assembled models and IK states.",
    )
    p.add_argument("--out", type=Path, required=True, help="Destination for CSV and JSON results.")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--figure", action="store_true", help="Render the die-transfer comparison with MuJoCo.")
    args = p.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    if work.exists() and any(work.iterdir()):
        p.error("Choose a fresh work directory for the model index and state traces.")

    def launch(script, *arguments):
        subprocess.run([sys.executable, str(script), *map(str, arguments)], check=True)

    both = ("--work", work, "--out", out)
    shared = (*both, "--workers", args.workers)
    launch(HERE / "run.py", "--source", args.source, "--extra", args.extra, *shared)
    launch(HERE / "contact.py", *shared)
    shutil.copyfile(out / "station.csv", work / "station.csv")
    launch(
        ROOT / "studio12/transfer/bottles.py",
        "--source",
        args.source,
        "--out",
        work,
        "--save",
        "--workers",
        args.workers,
    )
    for filename in ("bottles.csv", "bottles.json"):
        shutil.copyfile(work / filename, out / filename)
    launch(HERE / "check.py", *both)
    launch(HERE / "grasp_frame.py", *shared)
    launch(HERE / "summary14.py", "--out", out)
    if args.figure:
        launch(HERE / "figure.py", "--work", work, "--out", work / "figure")
        shutil.copyfile(work / "figure/profile.json", out / "grasp_profile.json")


if __name__ == "__main__":
    main()
