"""Pre-lens selection audit. Load only frozen depth controls, no output labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_disparity import RADIUS
from src.ff_repeated_posts import detect, ordered
from src.ff_video_io import dump

from .davis import EXAMPLES
from .metrics import resize
from .motion_variants import PRIORS
from .stats import read


def one(args, item):
    dataset, clip, p = item
    if dataset == "davis":
        if p == "vda":
            q = np.load(args.data / f"davis/controls/{clip}/vda.npy", mmap_mode="r")
        else:
            root = args.original if clip in EXAMPLES else args.survey
            with np.load(root / f"depth/{clip}/disparity.npz") as f:
                q = f["q"]
        scales = [
            cv2.resize(d.astype("d") / 255.0, (1024, 576), interpolation=cv2.INTER_LINEAR).astype("f")
            for d in q
        ]
    else:
        with np.load(args.data / f"more/{clip}/camera-cluster-{p}.npz") as f:
            q = f["q"]
        scales = [resize(d.astype("f") / 255.0) for d in q]
    assert len(scales) == 25
    rows = []
    for guide in scales:
        # A common additive focus has no effect on the top-hat ridge detector.
        lines = detect(guide * (0.8 * RADIUS))
        rows.append(dict(n=len(lines), active=ordered(lines, guide.shape)))
    return dict(dataset=dataset, clip=clip, p=p, rows=rows, n=sum(r["active"] for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "guard", "survey", "original"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    plan = [
        (name, k, p)
        for name, names in [
            ("davis", sorted(read(args.guard))),
            ("motion", [f"take-{i:02}" for i in range(48)]),
        ]
        for k in names
        for p in PRIORS
    ]
    for data, clip, p in plan:
        if data == "motion" and not (args.data / f"more/{clip}/camera-cluster-{p}.npz").is_file():
            raise FileNotFoundError(clip)
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda item: one(args, item), plan))
    dump(args.out / "all.json", rows)
    for dataset in ("davis", "motion"):
        print(dataset, [(r["clip"], r["p"], r["n"]) for r in rows if r["dataset"] == dataset and r["n"]])
