"""Count likely signed depth jumps without treating a depth prior as ground truth.

One common, lens-independent sensor test for the 50 real controls, 48 static
order clips and 24 dynamic clips. No labels or rendered images enter it.
Use the 50-clip diagnostic also at the end-user calibration setting.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump
from src.ff_video_priors import lens_profile

from .continuity_inputs import parser
from .motion_replay import Capture
from .motion_variants import PRIORS
from .overall_real import control
from .signed_strength import UNIT
from .stats import read


def candidates(depth, mask):
    if depth.shape != mask.shape or depth.dtype != np.float32:
        raise ValueError("Unaligned sensor")
    k3 = np.ones((3, 3), "uint8")
    k9 = np.ones((9, 9), "uint8")
    high = cv2.dilate(depth, k3)
    low = cv2.erode(depth, k3)
    clear = ~cv2.dilate(mask.astype("uint8"), np.ones((33, 33), "uint8")).astype(bool)
    stable = (high - low < 1.1) & clear

    def near(x):
        return cv2.dilate(x.astype("uint8"), k9) > 0

    crossing = clear & (high - low > 1.15) & near(stable & (depth > 2.0)) & near(stable & (depth < -2.0))
    sharp = crossing & (np.abs(depth) <= 1.0)
    return int(clear.sum()), int(crossing.sum()), int(sharp.sum())


def aligned(q, m, z):
    for d, a, c in zip(q, m, z, strict=True):
        mask = cv2.resize(a.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        guide = cv2.resize(d.astype("f") / 255.0, (1024, 576), interpolation=cv2.INTER_LINEAR)
        yield candidates((guide - float(c)) * UNIT, mask)


def one(info):
    args, code = info
    cv2.setNumThreads(1)
    kind = "real" if args.series == "real" else ("dynamic" if args.dynamic else "synth")
    dest = args.out / "survey" / kind / (code + ".json")
    if dest.exists():
        return read(dest)
    item = {}
    for p in PRIORS:
        if kind == "real":
            _, m, q, z = control(args, code, p)
            cal, a, _ = lens_profile(q, m)
            item[p] = dict(fixed=list(aligned(q, m, z)), normalized=list(aligned(cal, m, a)))
        else:
            root = (args.dev / "dev" if args.dynamic else args.data / "more") / code
            c = Capture(root, p)
            item[p] = dict(
                normalized=[
                    candidates((d - float(a)) * UNIT, t)
                    for d, a, t in zip(c.guide, c.anchors, c.masks, strict=True)
                ]
            )
    dump(dest, item)
    return item


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--dev", required=True, type=Path)
    cli.add_argument("--dynamic", action="store_true")
    args = cli.parse_args()
    if len(args.clips) != len(set(args.clips)):
        raise ValueError("Duplicate clip")
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(one, [(args, k) for k in args.clips]))
    for p in PRIORS:
        for k in results[0][p]:
            a = np.asarray([v[p][k] for v in results])
            assert a.shape == (len(args.clips), 25, 3)
            print(
                p,
                k,
                "clips",
                len(a),
                "pixels",
                a.sum((0, 1)).tolist(),
                "clips with >=100 pixel-frames each",
                (a.sum(1) >= 100).sum(0).tolist(),
                "examples",
                [(args.clips[i], a[i, :, 2].sum()) for i in a[:, :, 2].sum(1).argsort()[-4:]],
            )
