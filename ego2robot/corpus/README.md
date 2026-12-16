# Corpus and source attribution

The [published manifest](manifest.csv) describes 135 video excerpts from nine datasets. It includes 130 openly licensed clips and five reference clips. Source videos are excluded from this repository. The manifest uses `local:` labels for the three project recordings.

## Metadata check

Run from the repository root. This command checks the reviewed episode plan, source identities, licenses, ranges, dimensions and hash formatting without decoding any footage.

```sh
python ego2robot/corpus/verify_corpus.py --manifest-only
```

## Open subset

```sh
python ego2robot/corpus/build_corpus.py
python ego2robot/corpus/verify_corpus.py --open-only
```

The builder uses curl over HTTPS, verifies the pinned source hashes, then encodes the selected windows. Newly downloaded raw videos are released after successful extraction. Use `--keep-raw` to retain them, subject to a 2.8 GB raw cache limit. Existing files in `raw_cache/` are preserved. The verifier decodes each output and compares it to the locally generated manifest in `generated_manifest.csv`. To check exact encoded hashes against the paper, add `--published`. Different encoder builds can produce different bytes.

For one open clip use `python ego2robot/corpus/build_corpus.py --episode gridai_04-00720`. A single-episode run keeps the full manifest unchanged.

## Full benchmark

Provide authorized copies of `01_sort_fruit.mp4`, `02_open_drawer.mp4`, `03_erase_board.mp4`, `DHpQOhQhW3A.mp4` and `xS78EktJZZA.mp4` in `ego2robot/corpus/references/`. Only the source files listed by checksum in `sources.json` are accepted. The builder never downloads these five references.

```sh
python ego2robot/corpus/build_corpus.py --with-references
python ego2robot/corpus/verify_corpus.py
```

`episode_plan.csv` records reviewed windows with zero-based, half-open source frame ranges. `manifest.csv` records inclusive source endpoints and clip paths relative to this directory. Primary and cross embodiments describe candidate robot configurations for transfer tests. The videos depict human actions and supply no robot state or action labels.

`sources.json` holds source URLs, licenses, local cache locations, checksums, and required crops. The build resumes using hashed clips and checkpoints in `build_state.json`. A valid checkpoint for a pinned source can be reused after releasing its raw video. For new clips the build checks read-only local files, then `raw_cache/`, then HTTPS. Use `--offline` to skip downloads. To acquire sources for review, run `build_corpus.py --stage SOURCE_ID ...` using IDs from `sources.json`. Staging also fetches available annotations. Review the source footage before adding frame ranges and labels to `episode_plan.csv`.

The source catalog includes AxonData's public POV videos, Grid AI's residential recordings, Humyn Labs' raw stereo previews and 3-second action labels, and Galafinger's left-camera files and subtask annotations. The Humyn stereo excerpts retain the left camera. AxonData's variable-rate recordings are trimmed by decoded frame index and encoded at a constant frame rate. Release large raw videos from the cache after the corresponding clips have been encoded and verified.

## Provenance and attribution

| Publisher and footage | License |
| --- | --- |
| HoyerChou, Egocentric Bimanual Hand Videos. Pick/place, cup reorientation, and bimanual tray transport are distinct takes from three continuous recordings. [Pinned dataset](https://huggingface.co/datasets/HoyerChou/EgocentricVideos/tree/81efb2a752042805b26e6e24b0d36cc4a1c226b6) | [Apache 2.0](LICENSE-APACHE-2.0.txt) |
| Galafinger Labs, Factory Egocentric Sample. Left-eye mold polishing, cup handling, and factory tray packing. [Pinned dataset](https://huggingface.co/datasets/galafinger/factory-egocentric-sample/tree/f242f19cd53d63b6ea8eb161780d7d1887f179e5) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| SmartDeer, Egocentric Manipulation Sample. Three left-eye bottle handling demonstrations. [Dataset](https://huggingface.co/datasets/SmartDeer/egocentric-manipulation-sample) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Humyn Labs, APAC Egocentric Stereo and Monocular Labeled. Stereo clips use the raw left eye. Terminal-insertion clips from the monocular release use the separate camera panel of the head-tracking video. [Stereo](https://huggingface.co/datasets/humyn-labs/APAC-Egocentric-Stereo-Labeled) · [Monocular](https://huggingface.co/datasets/humyn-labs/APAC-Egocentric-Monocular-Labeled) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| AxonData, Human Movement POV Dataset for Robotics. Public household, craft, and fine manipulation samples. [Pinned dataset](https://huggingface.co/datasets/AxonData/human-movement-pov-dataset-for-robotics/tree/5476e6d35102957b3c0742d034896a62343197cf) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Grid AI, Grid Egocentric Residential Samples. Cooking, cleaning, bed-making and indoor and outdoor furniture moves. [Pinned dataset](https://huggingface.co/datasets/aryan56789gridai/grid-egocentric-residential-samples/tree/474807d966355908a09f4c66f7b4d6fa6bb3163c) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Changes to the upstream footage include selection of excerpts, removal of audio, cropping where specified, resizing, and H.264 encoding. The sampling unit is a non-overlapping manipulation window. Several episodes can share an operator, scene, objects, and recording. For any downstream split, keep episodes from the same recording together using `source_url`.

Five evaluation references have explicit exceptions. Three local recordings use the `Academic-Research` designation and two third-person YouCook2 excerpts use `External-YouTube`. Those designations record the reference scope and do not grant an open license. The two YouCook2 entries link to [Crouton Crackerjacks](https://www.youtube.com/watch?v=DHpQOhQhW3A) and [FunFoods](https://www.youtube.com/watch?v=xS78EktJZZA). The fruit-sort reference repeats its last frame for seven frames to reach five seconds. The egg-beating reference includes the preceding egg-cracking action to reach the five-second minimum. [YouCook2 source terms](https://huggingface.co/datasets/TornadoLabs/youcook2)
