"""Get five source clips at the exact dataset revisions used in this study.

Run from the project code directory with Python 3.10 or newer. The reference
environment used duckdb 1.4.5, imageio-ffmpeg 0.8.2 and OpenCV 5.1.0.95.
The default first run downloads about 112 MB via curl. Use --offline for
a local-only run with the four MP4 files and the original Parquet shard.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2 as cv
import duckdb
import imageio_ffmpeg

KAVIN = "Kavin60606/ego-data-by-object"
KREV = "bd1b0335dbf38bc0338cec360860b76167f54054"
SUZ = "suz22/egocentric_adjust_bottle"
SREV = "0f74665ce1d981e3f2ca677a44126c10e39c01c5"
PARQUET = "data/chunk-000/file-000.parquet"
PARQUET_SHA = "76f91f0fe8f451e06b0da0785909bdb44f1b301bf1539d8d0cf3fba81a0b602e"
PNG_SHA = "ba9695c88057959eaae5033b69c73c201e298c4ed2b0861939ef8af74aa554b5"
MP4_SHA = "b91105db16e79a3bf24d3fae520ea0aa5306cfd1003ab8e7ee331a6e419f6819"
CLIPS = {
    "block-27082": ("f4c7a4bb7fbfd33bf0af4630fb6fc1d0cc3421503c683c670171b6e69d421bdd", 69),
    "dice-15494": ("ebe042c08ec33b5bb75f576e214917b03598980999fd6b74b5b0ba9cc67a2566", 132),
    "stapler-8135": ("77bbc9914527eba098bff8ba8b38ac87de8d801b3eb88585861a53323792d69e", 104),
    "tape_measure-15517": ("5d5453a9989c34fe6d5bd2c9fe5142dfb2e6425e4d4407f16063d80e51444bb8", 273),
}


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dataset_url(dataset, rev):
    return f"https://huggingface.co/datasets/{dataset}/resolve/{rev}/"


def fetch(path, url, digest, offline):
    if not path.exists() and not offline:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            blob = Path(tmp) / "download"
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "2",
                    "--max-time",
                    "300",
                    url,
                    "-o",
                    str(blob),
                ],
                check=True,
            )
            if sha(blob) != digest:
                raise ValueError(f"Unexpected source hash for {url}")
            blob.rename(path)
    if sha(path) != digest:
        raise ValueError(f"Unexpected local hash for {path}")


def bottle(shard, video):
    rows = duckdb.execute(
        'SELECT frame_index, "observation.images.cam_high".bytes '
        "FROM read_parquet(?) WHERE episode_index=11 ORDER BY frame_index",
        [str(shard)],
    ).fetchall()
    if [n for n, _ in rows] != list(range(76)):
        raise ValueError("Episode 11 has a non-contiguous frame index")
    pngs = b"".join(im for _, im in rows)
    if hashlib.sha256(pngs).hexdigest() != PNG_SHA:
        raise ValueError("Unexpected PNG bytes for episode 11")
    with tempfile.TemporaryDirectory(dir=video.parent) as tmp:
        f = Path(tmp) / "episode.mp4"
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-threads",
                "2",
                "-f",
                "image2pipe",
                "-framerate",
                "15",
                "-i",
                "-",
                "-crf",
                "15",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(f),
            ],
            input=pngs,
            check=True,
        )
        if video.exists() and sha(video) != sha(f):
            raise FileExistsError(f"Existing {video} uses a different encoding. Select a new --out directory.")
        if not video.exists():
            f.rename(video)


def audit(path, expect):
    v = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    if not v.isOpened():
        raise OSError(path)
    width, height, hz = [int(round(v.get(i))) for i in (3, 4, 5)]
    n = 0
    while v.read()[0]:
        n += 1
    v.release()
    if (width, height, hz, n) != expect:
        raise ValueError(f"Unexpected video geometry or length for {path}")
    return dict(id=path.stem, width=width, height=height, fps=hz, frames=n, sha256=sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("lab13/videos"))
    parser.add_argument("--parquet", type=Path, default=Path("lab13/sources/suz.parquet"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    entries = []
    for key, (digest, frames) in CLIPS.items():
        video = args.out / f"{key}.mp4"
        url = dataset_url(KAVIN, KREV) + key.replace("-", "/") + ".mp4"
        fetch(video, url, digest, args.offline)
        entries.append(
            dict(
                **audit(video, (1920, 1080, 30, frames)),
                dataset=KAVIN,
                attribution="Kavin60606, derived from angkul07/ego-data",
                license="MIT",
                revision=KREV,
                url=url,
                license_url=f"https://huggingface.co/datasets/{KAVIN}/blob/{KREV}/README.md",
            )
        )
    url = dataset_url(SUZ, SREV) + PARQUET
    fetch(args.parquet, url, PARQUET_SHA, args.offline)
    video = args.out / "suz_011.mp4"
    bottle(args.parquet, video)
    record = audit(video, (320, 240, 15, 76))
    entries.append(
        dict(
            **record,
            dataset=SUZ,
            attribution="suz22",
            revision=SREV,
            url=url,
            license="Apache-2.0",
            license_url=f"https://huggingface.co/datasets/{SUZ}/blob/{SREV}/README.md",
            episode_index=11,
            column="observation.images.cam_high",
            parquet_sha256=PARQUET_SHA,
            png_stream_sha256=PNG_SHA,
            matches_reference_encoding=record["sha256"] == MP4_SHA,
        )
    )
    (args.out / "source_manifest.json").write_text(json.dumps(entries, indent=2) + "\n")
    print("Verified", len(entries), "episodes,", sum(e["frames"] for e in entries), "source frames.")
    if not entries[-1]["matches_reference_encoding"]:
        print("The source PNG digest matches. The H.264 bitstream differs across encoder builds.")


if __name__ == "__main__":
    main()
