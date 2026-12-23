"""Score sparse whole-column edits after reconstruction, reusing untouched images.

The archive contains RGB8 deltas even for focus pulls. All changed frames
are scored against the identical per-lens disocclusion and intersection
weights used by the original dynamic-order study.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .motion_variants import PRIORS, frame_path
from .order_measure import measured, prediction, truth, zones
from .order_scene import LENSES
from .signed_measure import collect
from .stats import read


def outputs(archive, root, code, p, j, arms):
    base = prediction(frame_path(archive / "replay", code, p, j))[0]["base"]
    path = frame_path(root, code, p, j)
    images = {}
    if path.is_file():
        with np.load(path) as f:
            for k in arms:
                images[k] = {t: base[t] + f[k + "_" + t] for t in LENSES}
    else:
        images = dict.fromkeys(arms, base)
    return base, images


def score(job):
    args, code, p = job
    cv2.setNumThreads(1)
    folder = args.root / "native" / args.name
    path = folder / "scores" / code / (p + ".json")
    marker = folder / code / "done.json"
    if path.is_file() or args.available and not marker.is_file():
        return
    info = read(marker)
    assert info["pin_max"] <= 1 and info["reference_max"] <= 1
    base = read(args.dev / "scores" / code / (p + ".json"))
    items = []
    diff = dict.fromkeys(info["arms"], 0)
    for j, r in enumerate(base["frames"]):
        frame = dict(j=j + 1, iou=r["iou"], role={})
        if frame_path(folder, code, p, j).is_file():
            old, images = outputs(args.dev, folder, code, p, j, info["arms"])
            pin, truths, weight = truth(args.dev / f"dev/{code}/truth/{j + 1:02}.npz")
            for arm, out in images.items():
                diff[arm] += int(any(not np.array_equal(out[t], old[t]) for t in LENSES))
            for t in LENSES:
                m = zones(pin, weight[t])
                gt = truths[t]
                checks = measured(old[t], gt, m)
                for k, z in checks.items():
                    np.testing.assert_allclose(z, r[t]["base"][k], rtol=1e-8)
                frame[t] = dict(base=r[t]["base"])
                frame[t].update({k: measured(ims[t], gt, m) for k, ims in images.items()})
        else:
            for t in LENSES:
                frame[t] = dict.fromkeys(("base", *info["arms"]), r[t]["base"])
        items.append(frame)
    if diff != info["changes"][p]:
        raise ValueError((p, code, diff, info["changes"][p]))
    dump(path, dict(code=code, kind=base["kind"], metrics=items, p=p))
    print(code, p, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dev"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--name", default="join")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--available", action="store_true")
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(
            pool.map(
                score, [(args, item["code"], p) for item in read(args.dev / "plan.json") for p in PRIORS]
            )
        )
    if not args.available:
        collect(args)
