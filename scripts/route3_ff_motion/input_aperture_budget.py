"""Control the total number of pupil samples when comparing one and two exposures."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.input_aperture_edge import SAVE
from route3_ff_motion.input_aperture_equal import DEST, OUT, REQUEST, SETS, optics, row
from route3_ff_motion.input_aperture_eval import blade, read_input
from route3_ff_motion.movies import load_assets
from route3_ff_motion.post_factors import simulator
from route3_ff_motion.rack_probe import SIZE, measure, pole_masks, resize, stats, zones
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS
from src.ff_input_aperture import LUT, discontinuity, dual
from src.ff_motion import byte, srgb
from src.ff_subject import distance_at, pair

BASE = DEST / "budget"


def variants(net, raw, m, q, focus, strength, radius, used, adj, *, all_sizes=True):
    signed = (q - focus) * strength
    gate = discontinuity(signed, m, radius * 0.8)
    views = dict(raw=resize(raw)[:, :, ::-1])
    timing = {}

    def invoke(size, stop):
        return net(
            raw,
            None,
            None,
            m,
            q,
            focus,
            adjacent=adj,
            strength=strength,
            samples=size,
            scheme="split",
            stop=stop,
        )["adaptive"]

    for n in [16, 32, 64] if all_sizes else [16, 64]:
        start = time.monotonic()
        comp = invoke(n, blade(used))
        timing["comp" + str(n)] = time.monotonic() - start
        views["comp" + str(n)] = comp
        if n != 64:
            orig = invoke(n, 1.4)
            views["full" + str(n)] = orig
            views["dual" + str(n)] = dual(views["raw"], orig, comp, used, gate)
            timing["dual" + str(n)] = time.monotonic() - start
        if n == 32:
            views["mix"] = byte(srgb(LUT[views["raw"]] * used + LUT[orig] * (1 - used)))
            views["misplaced"] = dual(views["raw"], orig, comp, used, np.roll(gate, gate.shape[1] // 2, axis=1))
    return views, timing


def fields(q, m):
    mask = np.stack([cv2.resize(t.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for t in m])
    dist = distance_at(mask)
    for j in range(len(q)):
        yield j, mask[j], resize(q[j].astype("f") / 255.0), pair(mask, j, dist)


def aggregate(rows, views, times):
    timing = {k: float(np.median([r[k] for r in times[1:]])) for k in times[0]}
    return dict(
        keys=list(views),
        metrics=stats(rows, list(views)),
        seconds_median=timing,
        totals={k: np.sum([z[k] for z in rows], 0).tolist() for k in rows[0]},
    )


def static(key, base, net):
    q, f, m, s = optics(key)
    used = read(OUT / (key + ".json"))["estimates"]["aug"]["used"]
    folder = base / ("sequence-" + key[-2:])
    bar = load_assets(row(key))[-1]
    scores = []
    times = []
    last = None
    for j, mask, depth, adj in fields(q, m):
        raw = read_input(base / key, j)
        v, t = variants(
            net, raw, mask, depth, float(f[j]), RADIUS * 0.8 * s["gain"], REQUEST, used, adj, all_sizes=False
        )
        subject = np.load(folder / f"{j + 1:05}.npy")
        reference = resize(cv2.imread(str(folder / f"{j + 1:05}.png"))[:, :, ::-1])
        region = zones(subject * (1 - bar[..., 3]))
        region.update(
            {
                k: w
                for k, w in pole_masks(bar, subject).items()
                if k in ("near_edge", "over_subject", "over_far")
            }
        )
        d, last = measure(v, reference, region, last)
        scores.append(d)
        times.append(t)
    result = aggregate(scores, v, times)
    old = read(SAVE / f"{key}.json")
    np.testing.assert_allclose(result["metrics"]["full"]["raw"], old["metrics"]["full"]["raw"])
    print(key, np.round([a[0] for a in result["metrics"]["near_edge"].values()], 3), flush=True)
    put(BASE / f"{key}.json", result)


@torch.inference_mode()
def run(folder):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    BASE.mkdir(exist_ok=True)
    net = simulator(("adaptive",))
    for key in SETS:
        if not (BASE / (key + ".json")).exists():
            static(key, folder, net)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
