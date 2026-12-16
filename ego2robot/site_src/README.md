# Project website

The static page pairs each source excerpt with a robot replay on one shared clock. It loads motion telemetry and videos only for the selected episode. Search and filtering run locally. The two external cooking references use a direct YouTube link and an optional player loaded on request.

## Build from one run

Use Python 3.10+, Pillow, OpenCV and imageio-ffmpeg. Set ROOT to the project folder containing the current corpus manifest and experiment results. Use a separate destination for each release.

```sh
ROOT=..
DOCS="$ROOT/release/docs"
python encode.py --episodes "$ROOT/results/native/episodes" --manifest "$ROOT/corpus/manifest.csv" --docs "$DOCS" --check
python transfer.py --results "$ROOT/results" --docs "$DOCS"
python study.py --root "$ROOT" --docs "$DOCS"
python supplements.py --root "$ROOT" --docs "$DOCS"
python build.py --docs "$DOCS"
```

For concurrent rendering, run `python follow.py --root "$ROOT" --docs "$DOCS"` while the renderer is active. It waits for each episode’s validation record, then checks its source identity and packages the three camera tracks. A final encoder pass reuses current transcodes. The transfer step applies to the cross-robot experiment with paired still images.

The aggregation step reads the current run’s paired outcomes, native verification table, trial results, held-out measurements and conversion accounting. It writes identical `study.json` files to the results and public data folders. It removes private source paths from the public manifest. Earlier protocols are exported separately from the main cohort. The published website only needs the final build step when media and public data are already present.

The final encoder pass with `--check` decodes the entire release and writes `data/media-checks.csv`. SHA-256 columns identify the original source, validation record, two motion exports and available site videos. Pass `--refresh` followed by episode IDs to rebuild selected clips after new renders. Use `--force` for a complete media rebuild.

Both video commands accept `--videotoolbox` for optional Apple H.264 acceleration and use libx264 by default. Encoded bytes vary by encoder and device. The checksums identify the published files.

Supply the seven paper figures as `assets/fig1.webp` through `assets/fig7.webp`, the bibliography as `citation.bib`, the paper as `Ego2Robot_Paper.pdf`, the project film as `film.mp4` and the film attribution table as `data/film-credits.csv` under DOCS. The final build can take `--featured` followed by current episode IDs to choose the opening cases. For local development, `--preview` allows pending paper or film outputs.

## Check playback

Install `playwright-core` and point `CHROME_BIN` at the local Chrome executable. Run `node qa.cjs "$DOCS/index.html"` or pass the served project URL. The test checks initial requests, episode search, synchronized frame stepping, both cameras, trajectory links, target-robot changes, the experimental tabs, enlarged figures, film playback and responsive layouts. Use `--sample` for a reduced player test or `--preview` to skip the publication checks.

Keep source and film credits, license links, font notices and model provenance with distributions. The page uses no conversion API during playback.
