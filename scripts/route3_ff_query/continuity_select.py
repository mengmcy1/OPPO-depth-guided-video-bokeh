"""Measure which of the current candidates can be carried across frames.

Use sensor video only. The subsequent score reads annotations separately.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from src.ff_continuity import associate
from src.ff_video_io import dump

from .continuity_inputs import frames, load, parser
from .davis import rgb_only
from .motion_replay import images
from .motion_variants import PRIORS, frame_path, store_arrays
from .stats import read


def sequence(args, code):
    if args.series == "real":
        return np.stack(
            [
                cv2.resize(im, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
                for im in rgb_only(code, source=args.source)
            ]
        )
    z = images(args.data / "more" / code, range(25))
    return np.stack([z[j] for j in range(25)])


def observations(args, code, p):
    src = args.out / "observations" / args.series
    rows = [load(frame_path(src, code, p, j)) for j in range(25)]
    return [np.stack(x) for x in zip(*rows, strict=True)]


def select(args, code):
    src = args.out / "observations" / args.series / code / "ready.json"
    dst = args.out / ("cross" if args.cross else "select") / args.series / code
    if (dst / "ready.json").exists():
        return code
    if not src.is_file():
        if args.available:
            return None
        raise FileNotFoundError(src)
    if read(src)["frames"] != 25:
        raise ValueError(code)
    rgb = None
    cameras = None
    meta = {}
    for p in PRIORS:
        alpha, _, base, _, wide = observations(args, code, p)
        if base.any() and (wide & ~base).any():
            if rgb is None:
                if args.cross:
                    rgb, cameras = frames(args, code)
                else:
                    rgb = sequence(args, code)
            early, tracked = associate(
                rgb, base, wide, subject=np.asarray(cameras[p].masks) if args.cross else None
            )
        else:
            early = tracked = base.copy()
        values = (
            dict(base=base, single=early, cross=tracked)
            if args.cross
            else dict(base=base, loose=wide, forward=early, track=tracked)
        )
        assert not (base & ~early).any() and not (early & ~tracked).any()
        assert not (tracked & ~(base | wide)).any()
        info = {}
        for k, v in values.items():
            change = v ^ base
            info[k] = dict(
                active=int(v.any(axis=(1, 2)).sum()),
                different=int(change.any(axis=(1, 2)).sum()),
                added=int((v & ~base).sum()),
                removed=int((base & ~v).sum()),
            )
        meta[p] = info
        path = dst / (p + ".npz")
        if not path.exists():
            store_arrays(path, {k: np.packbits(v, axis=-1) for k, v in values.items()})
    dump(dst / "ready.json", meta)
    print(code, [m["cross" if args.cross else "track"]["different"] for m in meta.values()], flush=True)
    return code


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--cross", action="store_true")
    cli.add_argument("--available", action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    start = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda code: select(args, code), args.clips))
    print("completed", sum(x is not None for x in results), round(time.monotonic() - start, 1))
