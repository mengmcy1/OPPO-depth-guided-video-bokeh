"""Ablate temporal and texture support without another lens pass.

The study uses saved 8-bit endpoints so each frame is independent of
an image codec. The video CLI blends the same endpoints at full precision.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, origin, put

from route3_ff_motion.cache import CODES, RUN
from route3_ff_motion.guard import pixels
from route3_ff_motion.movie_inputs import KEYS, MOVIE
from route3_ff_motion.new import NEW, POINTS
from src.ff_shutter import local_evidence
from src.ff_subject import distance_at, pair


def infer(rgb, d, movement, focused, offset):
    def image(x):
        return torch.from_numpy(np.ascontiguousarray(x)).float().permute(2, 0, 1)[None] / 255

    def dist(x):
        return torch.as_tensor(x).float()[None, None]

    a, b = image(focused), image(offset)
    if movement is not None:
        v, h = local_evidence(image(rgb), dist(d), dist(movement[0]), dist(movement[1]), movement[2])
    else:
        v = h = torch.zeros_like(a[:, :1])
    return {k: pixels(torch.lerp(a, b, w))[0] for k, w in [("moving", v), ("smooth", h), ("adaptive", v * h)]}


def clip(code, mode):
    movie = mode == "movie"
    root = MOVIE / code if movie else NEW / code if code in POINTS else origin(code)
    rgb = (root if movie or code in POINTS else OUT / code) / "input"
    joint = (root / "vda/joint") if movie else RUN / "joint" / code
    out = (root / "vda/evidence") if movie else RUN / "evidence" / code
    out.mkdir(exist_ok=True, parents=True)
    masks = np.load(root / "track.npz")["masks"]
    dist = distance_at(masks)
    for i in range(len(masks)):
        name = f"{i if movie else i + 1:03d}.npz"
        dest = out / name
        if dest.exists():
            continue
        raw = cv2.imread(str(rgb / f"{i + 1:05d}.png"))[:, :, ::-1]
        with np.load(joint / name) as a:
            result = infer(raw, dist(i), pair(masks, i, dist), a["joint"], a["offset"])
        temp = dest.with_suffix(".part.npz")
        np.savez(temp, **result)
        temp.replace(dest)


def main(mode):
    start = time.monotonic()
    for code in KEYS if mode == "movie" else list(POINTS) if mode == "extra" else CODES:
        clip(code, mode)
        print(code, round(time.monotonic() - start, 2), flush=True)
    (RUN / "evidence").mkdir(exist_ok=True)
    put(RUN / "evidence" / (mode + ".json"), {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["old", "extra", "movie"])
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    main(p.parse_args().mode)
