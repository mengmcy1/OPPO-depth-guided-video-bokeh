"""Measure the effect of disagreeing local and extrapolated background depths.

The near-subject fallback is an independent ablation. Source images,
inferred disparities and pre-encoded candidates suffice for generation.
"""

import argparse
import time

import numpy as np
import torch
from route3_ff_atb import OUT, origin, put
from route3_ff_controlled import RADIUS

from route3_ff_motion.cache import CODES, RUN
from route3_ff_motion.movie_inputs import KEYS, MOVIE
from route3_ff_motion.new import NEW, POINTS
from src.ff_alpha import distance
from src.ff_shutter import exterior_conflict


def array(path, key):
    with np.load(path) as f:
        return f[key]


def estimate(signed, dist, adaptive, low):
    d = torch.from_numpy(dist)
    r = torch.from_numpy(signed)
    w = exterior_conflict(r[None, None], d[None, None])[0, 0].numpy()
    return np.rint(adaptive * (1 - w[..., None]) + low * w[..., None]).astype("uint8"), w


def run(code, mode):
    movie = mode == "movie"
    horse = mode == "horse"
    root = MOVIE / code if movie else RUN / code if horse else NEW / code if code in POINTS else origin(code)
    control = root if movie or horse or code in POINTS else OUT / code
    masks = array(root / "track.npz", "masks")
    with np.load(control / "input/controls.npz") as x:
        q, fd = x["q"], x["focus"]
    dest = root / "vda/conflict" if movie else RUN / "conflict" / code
    dest.mkdir(exist_ok=True, parents=True)
    for i, mask in enumerate(masks):
        name = f"{i if movie else i + 1:03d}.npz"
        out = dest / name
        if out.exists():
            continue
        if movie:
            low = array(root / "vda" / name, "low")
            adaptive = array(root / "vda/evidence" / name, "adaptive")
        elif horse:
            with np.load(root / "joint-horse" / f"{i:03d}.npz") as x:
                low, adaptive = x["low"], x["adaptive"]
        else:
            low = array(RUN / "guard" / code / name, "low")
            adaptive = array(RUN / "evidence" / code / name, "adaptive")
        signed = RADIUS * (q[i].astype("f") / 255 - float(fd[i]))
        res, w = estimate(signed, distance(mask), adaptive, low)
        if horse and i == 12 and not (dest / "weight.npy").exists():
            np.save(dest / "weight.npy", w)
        tmp = out.with_suffix(".part.npz")
        np.savez(tmp, conflict=res)
        tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["old", "extra", "movie", "horse"])
    mode = p.parse_args().mode
    t = time.monotonic()
    torch.set_num_threads(3)
    for code in {"horse": ["horse"], "old": CODES, "extra": list(POINTS), "movie": KEYS}[mode]:
        run(code, mode)
        print(code, round(time.monotonic() - t, 2), flush=True)
    (RUN / "conflict").mkdir(exist_ok=True)
    put(RUN / "conflict" / (mode + ".json"), {"seconds": time.monotonic() - t})
