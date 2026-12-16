# Ego2Robot project page

The static site uses local JavaScript data files so it also runs directly from disk. A web server with byte-range support gives reliable video seeking. A viewer can opt into a YouTube player for the external cooking example.

## Rebuild

Use Python 3.10 or later with Pillow, OpenCV and imageio-ffmpeg. Run these commands from this directory and adjust the paths to match your checkout.

```sh
ROOT=..
DOCS="$ROOT/../docs"
python encode.py --episodes "$ROOT/results/native/episodes" --manifest "$ROOT/corpus/manifest.csv" --docs "$DOCS" --check
python transfer.py --results "$ROOT/results" --docs "$DOCS"
python build.py --docs "$DOCS"
```

The first two commands are optional when the media, trajectories and case metadata are already present in the published docs folder. The first transcodes muted H.264 tracks without changing their dimensions or frame counts. It writes one JSON and CSV trajectory per episode, the inline position samples, poster frames and source credits. The external whisking case exports only the robot views. Its source camera stays on YouTube. The second command packages the native transfer CSV and the synchronized ego and wide stills for each target. The header decoration is an isometric projection of two recorded tool paths.

The final command embeds the supplied study summary and bibliography, installs the site assets and creates a link preview. It expects the paper, film, citation, figures, public study tables and media credits under the documentation root. See the required files in `build.py`. Rebuild after changing the study data or citation. Use `--preview` for player development while supplementary files are still being produced. Keep the historical `v6/` directory alongside the current site to retain old deep links.

## Check the release

Install `playwright-core` and set `CHROME_BIN` to the local Chromium or Chrome executable. Then run

```sh
node qa.cjs "$DOCS/index.html"
```

The test checks every camera pair, frame stepping, media downloads, all native transfer images, responsive widths, deep links, experiment tabs, figure dialogs and film playback. Pass `--preview` to skip paper and film tests. Tests work with a served site URL in place of the file path.

## Attribution

Retain the gallery and film credits, source license links and font licenses when distributing this site. Source imagery, adapted simulation footage and robot assets retain their respective attribution requirements.
