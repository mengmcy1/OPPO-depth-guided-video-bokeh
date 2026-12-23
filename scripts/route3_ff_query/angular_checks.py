"""Compare captured training targets to independent integrated renders.

The camera-control frames are fixed before look-up. The opposite-focus
negative control reuses exactly the same target colors. No score is used
to filter samples or control training.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_motion import linear, srgb
from src.ff_video_io import dump

from .angular_targets import validate_capture
from .angular_train import selected
from .stats import db, read

LUT = linear(np.arange(256, dtype="f") / 255.0)


def evaluate(job):
    args, i, k = job
    cv2.setNumThreads(1)
    home = args.out / "captures" / k
    item = args.batch / "batch" / k
    if validate_capture(args.out, k, read(item / "settings.json")) != selected(i):
        raise ValueError(k)
    rgb = np.load(home / "rgb.npy", mmap_mode="r")
    if rgb.shape != (2, 8, 512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError(k)
    vis = np.load(args.out / "visibility" / (k + ".npy"), mmap_mode="r")
    if vis.shape != (2, 16, 512, 64, 3):
        raise ValueError(k)
    u = srgb(np.stack([LUT[v].mean(0) for v in rgb]))
    t = (
        np.load(item / "optics.npy", mmap_mode="r")
        .reshape(512, 512, 4, 3)[:, :, [0, 2]]
        .transpose(2, 0, 1, 3)
        / 255.0
    )
    err = np.square(u - t).mean()
    wrong = np.square(u - t[::-1]).mean()
    return dict(
        code=k, mean_db=db(1.0, err), reversed_focus_db=db(1.0, wrong), moments=[float(err), float(wrong)]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("split", "batch", "out"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cfg = cli.parse_args()
    names = read(cfg.split)
    assert len(set(names["train"])) == 265 and not set(names["train"]) & set(names["validation"])
    with ProcessPoolExecutor(cfg.workers) as ex:
        rows = list(ex.map(evaluate, [(cfg, i, k) for i, k in enumerate(names["train"])]))
    m = np.array([[r["mean_db"], r["reversed_focus_db"]] for r in rows])
    scores = dict(
        medians=np.median(m, 0).tolist(),
        pooled=[db(1.0, q) for q in np.mean([v["moments"] for v in rows], 0)],
        preferred=int((m[:, 0] > m[:, 1]).sum()),
        count=len(rows),
    )
    target = cfg.out / "checks.json"
    if target.exists():
        assert read(target) == dict(scores=scores, records=rows)
    else:
        dump(target, dict(scores=scores, records=rows))
    print(scores, flush=True)
