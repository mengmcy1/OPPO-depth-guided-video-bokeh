"""Falsification check for spatially modulating one projection in place of two.

This approximation changes the inferred geometry at transitions. Compare a
spatially constant reduction to a true stop change before interpreting the
locally varying results. The original disparity and masks remain read-only.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.input_aperture_budget import aggregate, fields
from route3_ff_motion.input_aperture_equal import DEST, OUT, REQUEST, SETS, optics, row
from route3_ff_motion.input_aperture_eval import read_input
from route3_ff_motion.movies import load_assets
from route3_ff_motion.post_factors import simulator
from route3_ff_motion.rack_probe import measure, pole_masks, resize, zones
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS
from src.ff_input_aperture import adjusted, discontinuity, single

SAVE = DEST / "localized"


def score(key, base, net):
    q, f, m, s = optics(key)
    used = read(OUT / (key + ".json"))["estimates"]["aug"]["used"]
    folder = base / ("sequence-" + key[-2:])
    bar = load_assets(row(key))[-1]
    cx = round(0.8 * row(key)["pole_x"])
    strength = 0.8 * RADIUS * s["gain"]
    radius = 0.8 * REQUEST
    side = 2 * int(np.ceil(radius)) + 1
    scores = []
    times = []
    last = None
    for j, mask, z, adj in fields(q, m):
        bgr = read_input(base / key, j)
        raw = resize(bgr)[:, :, ::-1]
        start = time.monotonic()
        focus = float(f[j])
        gate = discontinuity((z - focus) * strength, mask, radius)
        setup = time.monotonic() - start
        views = dict(raw=raw)
        dt = {}
        for label, g in (
            ("global", np.zeros_like(z)),
            ("local", gate),
            ("feather", cv2.blur(gate, (side, side))),
        ):
            begin = time.monotonic()
            y = net(
                bgr,
                None,
                None,
                mask,
                adjusted(z, focus, used, g),
                focus,
                adjacent=adj,
                samples=32,
                scheme="split",
                strength=strength,
            )["adaptive"]
            if label != "global":
                y = single(raw, y, used, g)
            dt[label] = time.monotonic() - begin + setup
            views[label] = y
        truth = resize(cv2.imread(str(folder / f"{j + 1:05}.png"))[:, :, ::-1])
        subject = np.load(folder / f"{j + 1:05}.npy")
        region = zones(subject * (1 - bar[..., 3]))
        region.update(
            {
                k: w
                for k, w in pole_masks(bar, subject).items()
                if k in ("near_edge", "over_subject", "over_far")
            }
        )
        d, last = measure(views, truth, region, last)
        scores.append(d)
        times.append(dt)
        if j == 5 and not (SAVE / f"{key}-f06.npz").exists():
            tile = np.s_[138:438, cx - 115 : cx + 115]
            with (SAVE / f"{key}-f06.npz").open("xb") as fp:
                np.savez_compressed(fp, **{k: v[tile] for k, v in views.items() if k != "raw"})
    result = aggregate(scores, views, times)
    old = read(OUT / (key + "-metrics.json"))
    np.testing.assert_allclose(result["metrics"]["full"]["raw"], old["metrics"]["full"]["raw"])
    print(
        key,
        "full",
        np.round([v[0] for v in result["metrics"]["full"].values()], 3),
        "near",
        np.round([v[0] for v in result["metrics"]["near_edge"].values()], 3),
        flush=True,
    )
    put(SAVE / (key + ".json"), result)


@torch.inference_mode()
def run(base):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    SAVE.mkdir(exist_ok=True)
    net = simulator(("adaptive",))
    for key in SETS:
        if not (SAVE / (key + ".json")).exists():
            score(key, base, net)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
