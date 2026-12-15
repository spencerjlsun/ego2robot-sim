"""Check every corpus episode and render a two-frame preview per task family."""

from __future__ import annotations

import argparse
from pathlib import Path
import csv
import re
from collections import Counter, defaultdict
import json
from math import isfinite
import sys

import cv2
import numpy as np

sys.dont_write_bytecode = True
from build_corpus import (
    CACHE_LIMIT, CLIPS, EMBODIMENTS, FIELDS, LICENSES, OPEN_LICENSES, REFERENCES,
    ROOT, allowed_provenance, atomic_json, digest, probe, raw_cache_size, load_plan,
)


def decode_samples(path, video):
    cap = cv2.VideoCapture(str(path))
    samples = {}
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the clip")
        # Sequentially decode the whole clip so index checks also catch dropped video frames.
        for index in range(video.frames):
            ok, frame = cap.read()
            if not ok or frame is None or frame.shape != (video.height, video.width, 3):
                raise ValueError(f"Failed to decode RGB frame {index}/{video.frames - 1}")
            if index in (video.frames // 4, video.frames // 2):
                factor = min(360 / video.width, 202 / video.height, 1)
                samples[index] = cv2.resize(
                    frame, (round(video.width * factor), round(video.height * factor)),
                    interpolation=cv2.INTER_AREA,
                )
        if cap.read()[0]:
            raise ValueError("Decoded more frames than reported")
        return samples[video.frames // 2], samples[video.frames // 4]
    finally:
        cap.release()


def make_grid(previews):
    width, height = 360, 256
    grid = np.full((4 * height, 4 * width, 3), (24, 24, 24), dtype=np.uint8)
    for family_index, family in enumerate(EMBODIMENTS):
        choices = previews[family]
        if choices:
            first_id, first_mid, first_quarter = choices[0]
            last_id, _, last_quarter = choices[-1]
            pair = [(first_id, first_mid), (last_id, last_quarter)] if len(choices) > 1 else [
                (first_id, first_quarter), (first_id, first_mid)
            ]
        else:
            pair = [("No verified episode", None)] * 2
        for column, (episode_id, frame) in enumerate(pair):
            x = (family_index % 2 * 2 + column) * width
            y = family_index // 2 * height
            if frame is not None:
                h, w = frame.shape[:2]
                left = x + (width - w) // 2
                top = y + (202 - h) // 2
                grid[top:top + h, left:left + w] = frame
            cv2.putText(grid, family, (x + 8, y + 222), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(grid, episode_id, (x + 8, y + 244), cv2.FONT_HERSHEY_SIMPLEX,
                        .46, (199, 199, 199), 1, cv2.LINE_AA)
    temp = ROOT / "corpus_preview_grid.tmp.jpg"
    if not cv2.imwrite(str(temp), grid, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError("OpenCV failed to write the contact sheet")
    temp.replace(ROOT / "corpus_preview_grid.jpg")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-only", action="store_true", help="Audit the published metadata without clips")
    ap.add_argument("--open-only", action="store_true", help="Audit the 130 open-source excerpts only")
    ap.add_argument("--clip-dir", type=Path, default=CLIPS, help="Read video files from an alternate location")
    ap.add_argument("--published", action="store_true", help="Compare local clips to the paper hashes")
    args = ap.parse_args()
    published = ROOT.parents[1] / "paper/tables/manifest.csv"
    manifest_file = published if args.manifest_only or args.published else ROOT / "manifest.csv"
    if not manifest_file.is_file():
        ap.error("Run build_corpus.py first, or use --manifest-only to check the published metadata.")
    sources = json.loads((ROOT / "sources.json").read_text())
    plan = load_plan(sources)
    expected = {e["episode_id"]: (sid, e, lo, hi) for sid, group in plan.items()
                for e, lo, hi in group if not args.open_only or sid not in REFERENCES}
    errors = []
    missing = []
    corrupt = []
    metadata_errors = []
    duplicates = []
    previews = defaultdict(list)
    valid_counts = Counter()
    dataset_counts = Counter()
    license_counts = Counter()
    ids, paths, provenance, hashes = set(), set(), set(), set()
    intervals = defaultdict(list)
    all_embodiments = {item for choices in EMBODIMENTS.values() for item in choices}
    decoded_episodes = decoded_frames = 0
    total_duration = 0.0
    verified_references = set()

    with manifest_file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            errors.append("Manifest header does not match the required schema")
            rows = []
        else:
            rows = [r for r in reader if not args.open_only or r["episode_id"] not in REFERENCES]
    if set(expected) != {r["episode_id"] for r in rows}:
        errors.append("Episode IDs differ from the reviewed source plan")

    for row in rows:
        episode_id = row["episode_id"]
        family = row["task_family"]
        initial_duplicate_count = len(duplicates)
        for value, collection, kind in (
            (episode_id, ids, "episode ID"),
            (row["local_path"], paths, "local path"),
        ):
            if value in collection:
                duplicates.append(f"{episode_id}: repeated {kind}")
            collection.add(value)

        initial_metadata_count = len(metadata_errors)
        try:
            start, end = int(row["source_start_frame"]), int(row["source_end_frame"])
            if not 0 <= start <= end:
                raise ValueError("invalid source frame interval")
            source = (row["source_dataset"], row["source_url"])
            if row["license"] not in LICENSES or not allowed_provenance(episode_id, row):
                raise ValueError("unapproved license or source identity")
            if episode_id not in expected:
                raise ValueError("episode absent from the source plan")
            sid, spec, lo, hi = expected[episode_id]
            if (start, end) != (lo, hi - 1) or family != spec["task_family"] or row["task_label"] != spec["task_label"]:
                raise ValueError("episode labels or range differ from the source plan")
            if any(row[k] != sources[sid][k] for k in ("source_dataset", "license", "source_url")):
                raise ValueError("source provenance differs from the pinned catalog")
            if row["local_path"] != f"clips/{episode_id}.mp4":
                raise ValueError("unexpected media path")
            if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
                raise ValueError("invalid SHA-256")
            if not (0 < int(row["width"]) <= 960 and 0 < int(row["height"]) <= 720):
                raise ValueError("invalid dimensions")
            fps, duration = float(row["fps"]), float(row["duration_s"])
            if not (15 <= fps <= 30 and 5 <= duration <= 30
                    and abs(int(row["frames"]) / fps - duration) < .0001):
                raise ValueError("invalid frame rate, frame count or duration")
            key = (*source, start, end)
            if key in provenance:
                duplicates.append(f"{episode_id}: repeated source range")
            provenance.add(key)
            intervals[source].append((start, end, episode_id))
            if family not in EMBODIMENTS or not row["task_label"].strip():
                raise ValueError("invalid task family or missing label")
            primary = row["primary_embodiment"]
            cross = row["cross_embodiments"].split(";") if row["cross_embodiments"] else []
            if primary != EMBODIMENTS[family][0] or row["cross_embodiments"] != (
                    spec.get("cross_embodiments") or ";".join(EMBODIMENTS[family][1:])):
                raise ValueError("robot assignment differs from the plan")
            if primary not in all_embodiments or (
                primary in cross or len(set(cross)) != len(cross) or not set(cross) <= all_embodiments
            ):
                raise ValueError("invalid primary or cross-embodiment mapping")
        except (ValueError, TypeError, AttributeError) as exc:
            metadata_errors.append(f"{episode_id}: {exc}")

        if args.manifest_only:
            if row["sha256"] in hashes:
                duplicates.append(f"{episode_id}: repeated SHA-256")
            hashes.add(row["sha256"])
            if len(metadata_errors) == initial_metadata_count:
                valid_counts[family] += 1
                license_counts[row["license"]] += 1
                dataset_counts[row["source_dataset"]] += 1
                total_duration += duration
                if episode_id in REFERENCES:
                    verified_references.add(episode_id)
            continue
        path = args.clip_dir / Path(row["local_path"]).name
        if path.resolve().parent != args.clip_dir.resolve() or not path.is_file():
            missing.append(f"{episode_id}: invalid or missing clip path {row['local_path']!r}")
            continue
        try:
            video = probe(path)
            frame_mid, frame_quarter = decode_samples(path, video)
            decoded_episodes += 1
            decoded_frames += video.frames
            checksum = digest(path)
        except (ValueError, OSError, cv2.error) as exc:
            corrupt.append(f"{episode_id}: {exc}")
            continue

        if checksum in hashes:
            duplicates.append(f"{episode_id}: repeated clip SHA-256")
        hashes.add(checksum)
        try:
            if checksum != row["sha256"]:
                raise ValueError("SHA-256 differs from manifest")
            if (video.width, video.height, video.frames) != tuple(
                int(row[field]) for field in ("width", "height", "frames")
            ):
                raise ValueError("dimensions or frame count differ from manifest")
            fps, duration = float(row["fps"]), float(row["duration_s"])
            if not (
                isfinite(fps) and abs(fps - video.fps) < .0001
                and isfinite(duration) and abs(duration - video.duration) < .0001
            ):
                raise ValueError("FPS or duration differs from manifest")
            if not (
                15 <= video.fps <= 30 and 5 <= video.duration <= 30
                and video.width <= 960 and video.height <= 720
                and video.codec.lower() in {"avc1", "h264"}
            ):
                raise ValueError("clip violates duration, FPS, dimensions or H.264 requirements")
        except (TypeError, ValueError) as exc:
            metadata_errors.append(f"{episode_id}: {exc}")

        if len(metadata_errors) == initial_metadata_count and len(duplicates) == initial_duplicate_count:
            valid_counts[family] += 1
            dataset_counts[row["source_dataset"]] += 1
            license_counts[row["license"]] += 1
            if episode_id in REFERENCES:
                verified_references.add(episode_id)
            total_duration += video.duration
            if row["license"] in OPEN_LICENSES:
                if len(previews[family]) < 2:
                    previews[family].append((episode_id, frame_mid, frame_quarter))
                else:
                    previews[family][-1] = (episode_id, frame_mid, frame_quarter)

    for ranges in intervals.values():
        furthest_end = -1
        for start, end, episode_id in sorted(ranges):
            if start <= furthest_end:
                duplicates.append(f"{episode_id}: source range overlaps another clip")
            furthest_end = max(end, furthest_end)

    expected_count = 130 if args.open_only else 135
    if len(rows) != expected_count:
        errors.append(f"Expected {expected_count} episodes. Found {len(rows)}.")
    open_episodes = sum(license_counts[license_id] for license_id in OPEN_LICENSES)
    if open_episodes != 130:
        errors.append(f"Expected 130 open episodes. Found {open_episodes}.")
    if not args.open_only and set(REFERENCES) != verified_references:
        errors.append("Local references are missing")
    if args.manifest_only:
        issues = errors + metadata_errors + duplicates
        if issues:
            print("\n".join(issues), file=sys.stderr)
            return 1
        print(f"PASS: {len(rows)} manifest entries, {len(valid_counts)} families, "
              f"{open_episodes} open episodes. Checked source plan, provenance, dimensions, frame "
              "metadata, intervals and digest format. No video files decoded.")
        return 0
    cache_bytes = raw_cache_size()
    if cache_bytes >= CACHE_LIMIT:
        errors.append(f"Raw cache must be smaller than {CACHE_LIMIT} bytes. Found {cache_bytes}.")
    make_grid(previews)
    summary = {
        "corpus": "Ego2Robot-120",
        "passed": not any((errors, missing, corrupt, metadata_errors, duplicates)),
        "delivery_count_ok": len(rows) == expected_count,
        "open_license_episodes": open_episodes,
        "verified_v6_references": sorted(verified_references),
        "raw_cache_bytes": cache_bytes,
        "total_episodes": len(rows),
        "decoded_episodes": decoded_episodes,
        "decoded_frames": decoded_frames,
        "duration_s": round(total_duration, 3),
        "task_family_counts": {family: valid_counts[family] for family in EMBODIMENTS},
        "source_dataset_counts": dict(sorted(dataset_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "missing_clips": missing,
        "corrupted_clips": corrupt,
        "duplicate_clips": duplicates,
        "metadata_errors": metadata_errors,
        "acceptance_errors": errors,
    }
    atomic_json(ROOT / "corpus_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
