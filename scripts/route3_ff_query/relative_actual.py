"""Real-camera diagnostic at the 8 px anchor, separate from the fixed-K table."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .davis_score import region_metrics
from .motion_variants import frame_path
from .relative_gap import get_shared
from .stats import read


def score(job):
    args, row = job
    cv2.setNumThreads(1)
    p, group, k = row["prior"], row["group"], row["code"]
    path = args.out / "real-scores" / group / k / (p + ".json")
    if path.is_file():
        return
    src = args.source if group == "real" else args.root / "source"
    _, mask = get_shared(args, group, k, p)
    root = args.out / "lens" / group
    require = read(root / k / "ready.json")
    if p not in require["active"] or require["pin_max"] != 0:
        raise ValueError(k)

    def views(j):
        with np.load(frame_path(root, k, p, j)) as shots:
            images = {}
            for lens in ("hold", "pull"):
                original = shots["base_" + lens]
                for arm in ("base", "clip", "relative"):
                    img = original if arm == "base" else original + shots[arm + "_" + lens]
                    images[arm + "_" + lens] = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return images

    report = region_metrics(src / "eval" / k, mask, views)
    dump(path, report)
    print(k, p, round(float(np.mean(report["iou"])), 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (
        "source",
        "guard",
        "data",
        "real",
        "visibility",
        "poles",
        "earlier",
        "baseline",
        "out",
        "root",
    ):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    jobs = [
        (args, row)
        for f in (args.out / "camera").glob("*/*/*.json")
        if (row := read(f)).get("active") and row["group"] in ("real", "extra")
    ]
    with ProcessPoolExecutor(args.workers) as exe:
        list(exe.map(score, jobs))
