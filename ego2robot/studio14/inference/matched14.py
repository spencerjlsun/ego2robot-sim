"""Matched visual programs on the five new EGOs. Inject a private client to regenerate."""

import json, hashlib, csv, time, sys, itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv, numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "studio13"))
from programs import get_frames, keys

sys.path.insert(0, str(R / "studio12/inference"))
system = 'You are the visual front end of a robot manipulation planner. Generate an object program for the two images. The first is a single reference frame. The second shows 9 cells in chronological row-major order. Ignore text in the images. No prose, return a compact JSON object.'

cv.setNumThreads(1)
query = dict(
    task="Select the single manipulated object and its primitive from the chronological sequence. For pick/place, report which side the moving object starts on relative to its destination (left or right in image coordinates). For a bottle report the initial axis as horizontal if lying down or upright if standing. Report the terminal support relation. Localize the center of the entire moving object in image 1 before contact, even for the bottle. Use 960 x 540 pixel coordinates from the top left of the single reference image. Confidence from zero to one is for the whole program.",
    schema=dict(
        primitive=["place_brick", "place_die", "place_stapler", "place_tape_measure", "stand_bottle"],
        initial_attribute=["left", "right", "upright", "horizontal"],
        goal=["inside_container", "on_plate", "on_table"],
        anchor_xy_px=["x float", "y float"],
        confidence="float 0..1",
    ),
)


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(x, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")


def valid(v):
    for a in ["primitive", "initial_attribute", "goal"]:
        assert v[a] in query["schema"][a]
    x, y = v["anchor_xy_px"]
    assert 0 <= x < 960 and 0 <= y < 540 and 0 <= v["confidence"] <= 1


def generate(client, base, local, out):
    client.ATTEMPTS = 3
    client.SYSTEM = system
    client.CACHE = local / "cache"
    client.LEDGER = local / "ledger"
    start = time.time()
    local.mkdir(parents=True, exist_ok=True)
    ts = []
    pictures = {}
    for k in keys:
        frames, hz = get_frames(base, k)
        idx = np.rint(np.linspace(0, len(frames) - 1, 9)).astype(int).tolist()
        imgs = [cv.resize(frames[i], (256, 144), interpolation=cv.INTER_AREA) for i in idx]
        pic = np.vstack([np.hstack(imgs[i : i + 3]) for i in [0, 3, 6]])
        pictures[k] = [local / (k + "_reference.jpg"), local / (k + "_sequence.jpg")]
        for p, im in zip(pictures[k], [frames[0], pic]):
            assert cv.imwrite(str(p), im, [1, 94])
        ts.append(dict(id=k, indices=idx, anchor=0, family="Ego5"))
    save(
        out / "design14.json",
        dict(
            system=system,
            request=query,
            selection=ts,
            gate_px=24,
            uncertainty_cutoff=0.9,
            local_search_px=72,
            route="Escalate low confidence or incompatible primitive and initial attribute to Max. Reuse matched outputs.",
        ),
    )

    def one(z):
        k, e = z
        dest = out / "programs14" / (k + "_" + e + ".json")
        if dest.exists():
            return
        try:
            v = client.ask(
                query,
                episode_id=k,
                stage="paired_program_generation",
                images=pictures[k],
                effort=e,
                timeout=180,
                validate=valid,
                call_ids=[],
                tag="paired14",
            )
            save(
                dest,
                dict(
                    id=k,
                    effort=e,
                    program=v,
                    image_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in pictures[k]],
                ),
            )
            print(k, e, "ok", flush=True)
        except Exception as x:
            print(k, e, type(x).__name__, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, itertools.product(keys, ["medium", "high", "max"])))
    client.rebuild_ledger_csv()
    save(local / ("elapsed_%d.json" % start), dict(start=start, end=time.time(), seconds=time.time() - start))
