"""Render the saved no-preload control using the matched 82-degree close-up camera."""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio14/hand"))
from views import render

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, default=Path("results/hand_runs"))
    p.add_argument("--out", type=Path, default=Path("results/study15/videos"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as name:
        path = Path(name)
        (path / "panda").mkdir()
        # The original close-up renderer expects this file name. Only the temporary
        # directory receives an alias. The underlying ablation state is unchanged.
        shutil.copyfile(
            args.states / "panda/dice-15494_no_preload.npz", path / "panda/dice-15494_tripod.npz"
        )
        render(1, "panda", path, 82)
        shutil.copyfile(path / "panda_dice-15494.mp4", args.out / "panda_dice-15494_no_preload.mp4")
