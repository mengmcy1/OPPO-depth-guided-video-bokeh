"""Post hoc DAVIS object-level interpretation, distinct from union IoU.

A distractor may receive a reasonable mask of a different labeled instance.
Pick the same object ID across all 25 frames, and never feed that choice back.
The evaluation is agnostic to what a user might have chosen as a target.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ff_video_io import dump

from .extra_metrics import signals
from .stats import read
from .subject_vote import tracks


def compute(arrays, annotations):
    # Pixel counts over a fixed time interval. Never average a changing
    # best-matched ID chosen separately at each time instant.
    fields = {key: np.zeros(256, np.float64) for key in arrays}
    mass = np.zeros(256, np.float64)
    scene = []
    for j, file in enumerate(annotations):
        with Image.open(file) as im:
            truth = cv2.resize(np.asarray(im), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
        if truth.ndim != 2:
            raise ValueError(file)
        valid = truth != 255
        mass += np.bincount(truth[valid], minlength=256)
        for k, q in arrays.items():
            mask = cv2.resize(q[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            fields[k] += np.bincount(truth[mask & valid], minlength=256)
        scene.append(int(np.count_nonzero(np.unique(truth[valid]))))
    labels = np.flatnonzero(mass[1:]) + 1
    if not len(labels):
        raise ValueError("No labeled object")
    results = {}
    for tag, obs in fields.items():
        n = obs.sum()
        visible = obs[labels]
        union = mass[labels] + n - visible
        overlap = visible / union
        choose = overlap.argmax()
        selected = int(labels[choose])
        results[tag] = dict(
            best_id=selected,
            instance_iou=float(overlap[choose]),
            instance_coverage=float(obs[selected] / mass[selected]),
            pixel_iou=float(visible.sum() / (mass[labels].sum() + n - visible.sum())),
            labeled_fraction=float(visible.sum() / max(1, n)),
            coverage=float(visible.sum() / mass[labels].sum()),
            objects_half_covered=int((visible >= 0.5 * mass[labels]).sum()),
        )
    return dict(identities=len(labels), median_visible=float(np.median(scene)), scores=results)


def process(item):
    args, program, code = item
    out = args.out / "instances" / program / (code + ".json")
    if out.is_file():
        return
    cv2.setNumThreads(1)
    if program == "first":
        mask_a, mask_b = tracks(args.data / "davis/controls" / code)
        selection = read(args.first / "veto-subject/choice.json")[code]
        include = read(args.first / "links/first.json").get(code, {}).get("co_motion", False)
        old = mask_b if selection["previous"] else mask_a
        new = mask_b if selection["use_expanded"] else mask_a
        proposals = dict(previous=old, linked=mask_a | mask_b if include else new)
        dataset = args.davis
    else:
        bundle, choice = signals(args.out, code, program)
        proposals = {key: bundle[key] for key in ("previous", "linked", "single", "multiple")}
        dataset = args.extra
    labels = [dataset / f"Annotations/Full-Resolution/{code}/{j:05}.png" for j in range(25)]
    scores = compute(proposals, labels)
    dump(out, dict(clip=code, **scores))
    print(
        program, code, scores["identities"], round(scores["scores"]["linked"]["instance_iou"], 3), flush=True
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("davis", "extra", "data", "guard", "first", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    plans = read(args.out / "controls/plan.json")
    tasks = [(args, "first", k) for k in sorted(read(args.guard))]
    for p in ("vda", "dpL"):
        for r in plans:
            if not (args.out / "selection" / p / (r["code"] + ".json")).is_file():
                raise RuntimeError("Complete the frozen choices first")
            tasks.append((args, p, r["code"]))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(process, tasks))
