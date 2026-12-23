"""Disaggregate the fixed union score by identity, without choosing a method by score.

The same ID is used for both renderers and depth priors. It maximizes 25-frame
overlap with the previously chosen common VDA track. This is an analysis on
lossless images only. Always retain the full official MP4 metric separately.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ff_video_io import dump

from .motion_variants import PRIORS
from .stats import read
from .subject_objects import correlation, edge, mask


def one(job):
    args, name = job
    cv2.setNumThreads(1)
    out = args.root / f"roles/{name}.json"
    if out.is_file():
        return
    for side in ("atb", "render"):
        for p in PRIORS:
            src = args.root / f"scores/{side}/{p}/{name}.json"
            if not src.is_file():
                if args.available:
                    return
                raise FileNotFoundError(src)
    det = read(args.root / f"instances/vda/{name}.json")
    match = det["scores"]["linked"]
    chosen = match["best_id"]
    values = {p: {"base": {}, "atb": {}, "tent": {}} for p in PRIORS}
    sizes = {}
    for j in range(25):
        rgb = cv2.imread(str(args.raw / f"JPEGImages/Full-Resolution/{name}/{j:05}.jpg"))
        ref = edge(cv2.resize(rgb, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1])
        with Image.open(args.raw / f"Annotations/Full-Resolution/{name}/{j:05}.png") as z:
            ids = np.asarray(z)
        if np.max(ids) == 255:
            raise ValueError("Unexpected unlabeled region in extension")
        domain = mask(ids > 0)
        target = mask(ids == chosen) & domain
        groups = dict(all=domain, object=target, others=domain & ~target)
        for k, reg in groups.items():
            sizes[k] = sizes.get(k, 0) + int(reg.sum())
        for p in PRIORS:
            atb = cv2.imread(str(args.root / f"atb/{p}/{name}/{j:05}.png"))
            with np.load(args.root / f"render/{p}/{name}/{j:05}.npz") as f:
                b = f["base"]
                images = dict(base=b, atb=atb[:, :, ::-1], tent=b + f["tent"] if "tent" in f else b)
                for tag, x in images.items():
                    edges = edge(x)
                    for region, w in groups.items():
                        if w.any():
                            values[p][tag].setdefault(region, []).append(correlation(ref, edges, w))
    means = {}
    for p in PRIORS:
        means[p] = {}
        for method, nums in values[p].items():
            full = {k: float(np.mean(v)) for k, v in nums.items()}
            source = "atb" if method == "atb" else "render"
            frozen = read(args.root / f"scores/{source}/{p}/{name}.json")["arms"][method]["VEPI_png"]
            np.testing.assert_allclose(full["all"], frozen, atol=1e-10, rtol=0.0)
            means[p][method] = full
    dump(
        out,
        dict(
            clip=name,
            id=int(chosen),
            observations=sizes,
            mean=means,
            match_iou=match["instance_iou"],
            rejected_for_diagnostic=bool(match["instance_iou"] < 0.1),
        ),
    )
    print(name, round(match["instance_iou"], 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--available", action="store_true")
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(one, [(args, r["code"]) for r in read(args.root / "controls/plan.json")]))
