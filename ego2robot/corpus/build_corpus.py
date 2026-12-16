"""Build clips from reviewed source ranges in episode_plan.csv."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys

import cv2
import imageio_ffmpeg


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT
CACHE = ROOT / "raw_cache"
CLIPS = ROOT / "clips"
CACHE_LIMIT = 2_800_000_000

FIELDS = (
    "episode_id", "source_dataset", "source_url", "license", "task_family",
    "task_label", "primary_embodiment", "cross_embodiments", "local_path",
    "source_start_frame", "source_end_frame", "width", "height", "fps",
    "frames", "duration_s", "sha256",
)
EMBODIMENTS = {
    "tabletop_rigid": ("panda", "iiwa", "ur5e"),
    "articulated": ("iiwa", "panda", "ur5e"),
    "bimanual": ("dual_panda", "mobile_bimanual"),
    "dexterous": ("dexterous_allegro",),
    "mobile_nav_manip": ("mobile_panda", "mobile_bimanual"),
    "mobile_bimanual": ("mobile_bimanual",),
    "precision": ("precision_panda", "panda"),
    "internet_wild": ("ur5e",),
}
OPEN_LICENSES = {"CC-BY-4.0", "Apache-2.0"}
LICENSES = OPEN_LICENSES | {"Academic-Research", "External-YouTube"}
REFERENCE_FILES = {
    "v6_sort_fruit": "01_sort_fruit.mp4",
    "v6_open_drawer": "02_open_drawer.mp4",
    "v6_erase_board": "03_erase_board.mp4",
}
REFERENCES = {
    episode_id: ("Ego2Robot v6 reference", f"local:{name}", "Academic-Research")
    for episode_id, name in REFERENCE_FILES.items()
}
REFERENCES.update({
    "v6_whisk_batter": ("TornadoLabs/youcook2", "https://www.youtube.com/watch?v=DHpQOhQhW3A", "External-YouTube"),
    "v6_beat_eggs": ("TornadoLabs/youcook2", "https://www.youtube.com/watch?v=xS78EktJZZA", "External-YouTube"),
})


def allowed_provenance(episode_id, source):
    identity = tuple(source[field] for field in ("source_dataset", "source_url", "license"))
    if episode_id in REFERENCES:
        return identity == REFERENCES[episode_id]
    return identity[2] in OPEN_LICENSES and bool(identity[0]) and identity[1].startswith("https://")


def digest(path):
    result = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


@dataclass(frozen=True)
class Video:
    width: int
    height: int
    fps: float
    frames: int
    codec: str

    @property
    def duration(self):
        return self.frames / self.fps


def probe(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV could not open {path.name}")
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        info = Video(
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            fourcc.to_bytes(4, "little", signed=False).decode("ascii", "replace"),
        )
        if min(info.width, info.height, info.frames) < 1 or not (
            isfinite(info.fps) and info.fps > 0
        ):
            raise ValueError(f"Invalid video metadata for {path.name}")
        return info
    finally:
        cap.release()


def checked_id(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise ValueError(f"Invalid ID {value!r}")
    return value


def cache_file(source_id, suffix=".mp4"):
    return CACHE / f"{checked_id(source_id)}{suffix}"


def raw_cache_size(exclude=None):
    return sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file() and p != exclude)


def download(url, path, expected=None):
    if not url.startswith("https://"):
        raise ValueError("Source download requires HTTPS")
    # Reserve space while downloading, including when two staging invocations overlap.
    with (CACHE / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return download_to_cache(url, path, expected)


def download_to_cache(url, path, expected):
    if path.is_file():
        if not expected or digest(path) == expected:
            return path
        raise ValueError(f"Cached checksum mismatch: {path.name}")
    partial = path.with_suffix(path.suffix + ".part")
    limit = CACHE_LIMIT - raw_cache_size(exclude=partial)
    if limit <= 0:
        raise ValueError("Raw cache is full")
    command = [
        "curl", "--fail", "--silent", "--show-error", "--location",
        "--proto", "=https", "--proto-redir", "=https", "--retry", "2",
        "--connect-timeout", "8", "--max-time", "480", "--max-filesize", str(limit),
        "--continue-at", "-", "--output", str(partial), url,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == 33 and partial.is_file():
        partial.unlink()
        result = subprocess.run(command, capture_output=True, text=True)
    if partial.is_file() and partial.stat().st_size > limit:
        partial.unlink()
        raise ValueError(f"Download would exceed the raw-cache limit: {path.name}")
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"curl exited {result.returncode}")
    if not partial.is_file() or not partial.stat().st_size:
        raise ValueError(f"Empty download: {path.name}")
    if expected and digest(partial) != expected:
        partial.unlink()
        raise ValueError(f"Download checksum mismatch: {path.name}")
    if path.suffix == ".mp4":
        try:
            probe(partial)
        except ValueError:
            partial.unlink()
            raise
    partial.replace(path)
    return path


def get_source(source_id, source, allow_download=True):
    local_name = source.get("local_path")
    candidate = PROJECT / local_name if local_name else None
    expected = source.get("sha256")
    if candidate and candidate.is_file():
        if not expected or digest(candidate) == expected:
            return candidate
        print(f"{source_id}: local checksum mismatch, checking the raw cache", file=sys.stderr)
    if source_id in REFERENCES:
        raise ValueError(f"Reference requires the original local source and checksum: {source_id}")
    path = cache_file(source_id)
    if path.is_file() or allow_download:
        return download(source["source_url"], path, expected)
    raise ValueError(f"Source is absent from the local inputs and raw cache: {source_id}")


def load_plan(sources):
    plan = {}
    seen = set()
    with (ROOT / "episode_plan.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            episode_id = checked_id(row["episode_id"])
            source_id = checked_id(row["source_id"])
            source = sources[source_id]
            if episode_id in seen or not allowed_provenance(episode_id, source):
                raise ValueError(f"Duplicate episode ID or unapproved license: {episode_id}")
            if episode_id in REFERENCES and (source_id != episode_id or not source.get("sha256")):
                raise ValueError(f"Reference must use its pinned local source: {episode_id}")
            if row["task_family"] not in EMBODIMENTS or not row["task_label"].strip():
                raise ValueError(f"Invalid task family or label: {episode_id}")
            start = int(row["start_frame"])
            stop = int(row["stop_frame"])
            if not 0 <= start < stop:
                raise ValueError(f"Invalid half-open source range: {episode_id}")
            seen.add(episode_id)
            plan.setdefault(source_id, []).append((row, start, stop))
    ranges = {}
    for source_id, entries in plan.items():
        for _, start, stop in entries:
            ranges.setdefault(sources[source_id]["source_url"], []).append((start, stop))
    for url, intervals in ranges.items():
        intervals.sort()
        if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError(f"Overlapping source ranges: {url}")
    return plan


def clip_filters(source, fps):
    crop = source.get("crop")
    filters = []
    if crop == "left":
        filters.append("crop=iw/2:ih:0:0")
    elif crop == "right_1280":
        filters.append("crop=1280:ih:iw-1280:0")
    elif crop is not None:
        raise ValueError(f"Unknown crop: {crop}")
    filters.extend([
        "scale=w='min(iw,960)':h='min(ih,720)':force_original_aspect_ratio=decrease:"
        "force_divisible_by=2",
        "setsar=1",
        f"fps={fps:.10g}",
    ])
    return ",".join(filters)


def make_clip(src, dst, source, start, stop, video):
    duration = (stop - start) / video.fps
    pad_reference = dst.stem == "v6_sort_fruit" and start == 0 and stop == video.frames and 4.7 <= duration < 5
    if stop > video.frames or (not 5 <= duration <= 30 and not pad_reference):
        raise ValueError(f"Range outside source or 5–30 s: [{start}, {stop})")
    fps = min(30, max(15, video.fps))
    out_frames = round(max(5, duration) * fps)
    filters = clip_filters(source, fps)
    seek = ["-ss", f"{start / video.fps:.9f}"]
    if source.get("exact_frame_trim"):
        seek = []
        filters = f"trim=start_frame={start}:end_frame={stop},setpts=N/({video.fps:.12g}*TB),{filters}"
    if pad_reference:
        filters += ",tpad=stop_mode=clone:stop_duration=0.3"
    temp = dst.with_suffix(".tmp.mp4")
    try:
        result = subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner",
            "-loglevel", "error", "-xerror", "-y", *seek,
            "-threads", "2", "-i", str(src), "-map", "0:v:0", "-map_metadata", "-1",
            "-an", "-sn", "-dn", "-vf", filters,
            "-frames:v", str(out_frames), "-c:v", "libx264", "-threads", "2",
            "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags",
            "+faststart", str(temp),
        ], capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or f"FFmpeg exited {result.returncode}")
        actual = probe(temp)
        if actual.frames != out_frames or not 5 <= actual.duration <= 30:
            raise ValueError(f"Encoder returned {actual.frames} frames, expected {out_frames}")
        temp.replace(dst)
        return actual
    finally:
        temp.unlink(missing_ok=True)


def write_manifest(rows):
    path = ROOT / "generated_manifest.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def build(sources, offline, with_references=False, episode=None, keep_raw=False):
    plan = load_plan(sources)
    if episode:
        clipped = {sid: [item for item in entries if item[0]["episode_id"] == episode]
                   for sid, entries in plan.items()}
        plan = {sid: entries for sid, entries in clipped.items() if entries}
        if not plan:
            raise ValueError("Unknown episode")
        if not with_references and set(plan).intersection(REFERENCES):
            raise ValueError("This episode requires --with-references and a local source")
    if with_references:
        # Refuse to claim a full run if local-only reference inputs are unavailable.
        for key in REFERENCES.keys() & plan.keys():
            get_source(key, sources[key], allow_download=False)
    else:
        plan = {key: value for key, value in plan.items() if key not in REFERENCES}
    state_path = ROOT / "build_state.json"
    old_state = json.loads(state_path.read_text()) if state_path.exists() else {}
    new_state = {}
    rows = []
    errors = []
    for source_id, entries in plan.items():
        source = sources[source_id]
        src = video = None
        raw = cache_file(source_id)
        already_cached = raw.exists()
        signature = source.get("sha256")
        for row, start, stop in entries:
            episode_id = row["episode_id"]
            path = CLIPS / f"{episode_id}.mp4"
            try:
                if signature is None:
                    src = get_source(source_id, source, allow_download=not offline)
                    signature = digest(src)
                key = [signature, source.get("crop"), start, stop]
                old = old_state.get(episode_id, {})
                if path.is_file() and old.get("key") == key and digest(path) == old.get("sha256"):
                    actual = probe(path)
                    checksum = old["sha256"]
                else:
                    if src is None:
                        try:
                            src = get_source(source_id, source, allow_download=not offline)
                        except (OSError, ValueError) as exc:
                            errors.append(f"{source_id}: {exc}")
                            break
                    if video is None:
                        video = probe(src)
                    actual = make_clip(src, path, source, start, stop, video)
                    checksum = digest(path)
                primary, *cross = EMBODIMENTS[row["task_family"]]
                rows.append({
                    **{field: source[field] for field in ("source_dataset", "source_url", "license")},
                    "episode_id": episode_id, "task_family": row["task_family"],
                    "task_label": row["task_label"], "primary_embodiment": primary,
                    "cross_embodiments": row.get("cross_embodiments") or ";".join(cross),
                    "local_path": path.relative_to(ROOT).as_posix(),
                    "source_start_frame": start, "source_end_frame": stop - 1,
                    "width": actual.width, "height": actual.height, "fps": f"{actual.fps:.8f}",
                    "frames": actual.frames, "duration_s": f"{actual.duration:.6f}",
                    "sha256": checksum,
                })
                new_state[episode_id] = {"key": key, "sha256": checksum}
                if old != new_state[episode_id]:
                    old_state[episode_id] = new_state[episode_id]
                    atomic_json(state_path, old_state)
            except (OSError, ValueError) as exc:
                errors.append(f"{episode_id}: {exc}")
        # Reclaim only newly fetched, successfully processed files. Existing user
        # inputs and staged sources remain untouched, even when --keep-raw is absent.
        if (not keep_raw and not already_cached and src == raw and
                all(r["episode_id"] in new_state for r, _, _ in entries)):
            raw.unlink(missing_ok=True)
        print(f"{source_id}: {sum(row['episode_id'] in new_state for row, _, _ in entries)}/{len(entries)} clips", flush=True)
    if not errors and not episode:
        write_manifest(rows)
        atomic_json(state_path, new_state)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print("Incomplete build. Resume after supplying missing sources. Manifest unchanged.", file=sys.stderr)
    elif episode:
        print(f"Wrote {episode} to clips/. Full manifest unchanged.")
    else:
        print(f"Wrote {len(rows)} clips to generated_manifest.csv", flush=True)
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", help="Prepare only this episode without replacing the full manifest")
    parser.add_argument("--keep-raw", action="store_true", help="Retain raw files downloaded during this build")
    parser.add_argument("--with-references", action="store_true",
                        help="Include the five pinned local recordings from references/")
    parser.add_argument("--offline", action="store_true", help="Only use local sources and the raw cache")
    parser.add_argument("--stage", nargs="+", metavar="SOURCE_ID", help="Fetch source videos and available annotations for review")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    CLIPS.mkdir(exist_ok=True)
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    if args.stage:
        if args.offline:
            parser.error("--stage requires network access")
        failures = []
        for source_id in args.stage:
            try:
                source = sources[source_id]
                print(get_source(source_id, source), flush=True)
                if annotation := source.get("annotations_url"):
                    download(annotation, cache_file(source_id, ".jsonl"))
            except (OSError, ValueError, KeyError) as exc:
                failures.append(f"{source_id}: {exc}")
        for failure in failures:
            print(failure, file=sys.stderr)
        return bool(failures)
    try:
        return build(sources, args.offline, args.with_references, args.episode, args.keep_raw)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
