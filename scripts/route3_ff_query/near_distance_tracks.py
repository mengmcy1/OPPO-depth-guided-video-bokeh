"""Plan the offline geometry intervention using the archived predicted sheets."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_disparity import RADIUS
from src.ff_switch_surface import calibrate
from src.ff_video_io import dump

from .continuity_inputs import parser
from .motion_variants import PRIORS, frame_path
from .near_distance import inputs
from .stats import read


def plan(args, k):
    group = "dynamic" if args.dynamic else "extra" if args.extension else args.series
    home = args.out / ("native/distance" if args.dynamic else "distance/" + group)
    status = read(home / k / ("done.json" if args.dynamic else "ready.json"))
    dest = args.out / ("area-choices" if args.area else "track-choices") / group / (k + ".json")
    if dest.exists():
        return
    video = None
    table = {}
    for p in PRIORS:
        row = status["info"][p]
        active = np.zeros(25, bool)
        active[[v["j"] - 1 for v in row]] = True
        decisions, tracks = [{} for _ in active], []
        if active.sum() >= 3 and np.diff(active).sum() >= 2:
            if video is None:
                video, cameras = inputs(args, k)
            c = cameras[p]
            signed = [(z - f) * (0.8 * RADIUS) for z, f in zip(c.guide, c.anchors, strict=True)]
            masks, observed = [], []
            for j, flag in enumerate(active):
                if flag:
                    with np.load(frame_path(home, k, p, j)) as z:
                        masks.append(z["opacity"])
                        observed.append(z["learned"].astype("f") / 256.0)
                else:
                    masks.append(None)
                    observed.append(None)
            decisions, tracks = calibrate(video, signed, masks, observed, area=args.area)
        table[p] = dict(choices=decisions, tracks=tracks, hits=sum(bool(r) for r in decisions))
    dump(dest, table)
    print(group, k, *(z["hits"] for z in table.values()), flush=True)


def task(job):
    cv2.setNumThreads(1)
    plan(*job)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument("--extension", type=Path)
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--area", action="store_true")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(task, [(args, k) for k in dict.fromkeys(args.clips)]))
