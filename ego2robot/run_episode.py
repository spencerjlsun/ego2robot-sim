"""Distill a local demonstration, optionally process it with the configured model."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import re

from agent.astra_client import ROOT, dump
from agent.keyframe_distiller import distill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--episode", help="Episode ID from the corpus")
    which.add_argument("--video", type=Path, help="Path to a local RGB clip")
    parser.add_argument("--family", help="For a local video, the task_family as in the manifest")
    parser.add_argument("--label", help="For a local video, state the intended object transition")
    parser.add_argument("--robot", help="Embodiment key, defaults to the family's primary robot")
    parser.add_argument("--live", action="store_true", help="Send visual evidence to the configured API")
    parser.add_argument("--render", action="store_true", help="Export videos for a live conversion")
    args = parser.parse_args()
    if args.render and not args.live:
        parser.error("--render requires --live")
    if args.live and not all(os.getenv(k) for k in ("ASTRA_BASE_URL", "OPENAI_API_KEY")):
        parser.error("Set ASTRA_BASE_URL and OPENAI_API_KEY for live calls")
    with (ROOT.parent / "paper/tables/manifest.csv").open(newline="") as f:
        entries = {r["episode_id"]: r for r in csv.DictReader(f)}
    if args.episode:
        if args.episode not in entries:
            parser.error("Unknown episode. See paper/tables/manifest.csv.")
        row = entries[args.episode]
        clip = ROOT / 'corpus' / row['local_path']
    else:
        clip = args.video.resolve()
        primary = {r["task_family"]: r["primary_embodiment"] for r in entries.values()}
        if args.family not in primary or not args.label:
            parser.error("Supply --label and --family from " + ", ".join(sorted(primary)))
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", clip.stem)[:40]
        row = dict(task_family=args.family, task_label=args.label, primary_embodiment=primary[args.family],
                   local_path=str(clip), episode_id="custom_" + name)
    if not clip.is_file():
        parser.error("Clip unavailable. Run build_corpus.py first or supply --video.")
    fingerprint = sha256(clip.read_bytes()).hexdigest()
    if not args.episode:
        row["episode_id"] += "_" + fingerprint[:10]
    robot = args.robot or row['primary_embodiment']
    if robot not in {r["primary_embodiment"] for r in entries.values()}:
        parser.error("Unknown robot. See the embodiment registry in sim/embodiments.py.")
    output = ROOT / "results" / "examples" / robot
    dest = output / row["episode_id"]
    if args.live:
        from agent.pipeline import process_episode
        result = process_episode(row, embodiment_id=robot, out_dir=output, render_video=args.render)
        print("Physics task predicate", result["final"]["task_success"])
        print("Remaining critic checks", result["remaining_issues"])
    else:
        motion = distill(clip, dest)
        dump(dest / "motion.json", motion)
        print("Keyframes", motion["distilled_frame_indices"])
    print("Source SHA-256", fingerprint)
    print("Output", dest)


if __name__ == "__main__":
    main()
