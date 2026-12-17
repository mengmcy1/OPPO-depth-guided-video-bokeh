"""Test a single-exposure and a two-exposure treatment of depth discontinuities.

Keep the same predicted input aperture. In a patch spanning both sides of focus,
the stationary disk approximation is questionable. Compare a local alternative,
a spatially misregistered version of the same gate, and a global blend.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.input_aperture_equal import DEST, OUT, REQUEST, SETS, optics, row
from route3_ff_motion.input_aperture_eval import blade, read_input
from route3_ff_motion.movies import load_assets
from route3_ff_motion.post_factors import simulator
from route3_ff_motion.rack_probe import SIZE, measure, pole_masks, resize, stats, zones
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS
from src.ff_input_aperture import discontinuity
from src.ff_motion import byte, linear, srgb
from src.ff_subject import distance_at, pair

SAVE = DEST / "edges"


def combine(raw, full, comp, used, gate):
    lut = linear(np.arange(256, dtype="f") / 255.0)
    x, y, z = lut[raw], lut[full], lut[comp]
    a = x * used + y * (1 - used)
    g = gate[..., None]
    shifted = np.roll(g, gate.shape[1] // 2, axis=1)

    def blend(z, alt, w):
        return byte(srgb(z + (alt - z) * w))

    return dict(
        raw=raw,
        full=full,
        comp=comp,
        mix=byte(srgb(a)),
        global_copy=blend(z, x, used),
        single=blend(z, x, g * used),
        shifted_single=blend(z, x, shifted * used),
        dual=blend(z, a, g),
        shifted_dual=blend(z, a, shifted),
    )


def test(key, base, net):
    q, f, m, s = optics(key)
    masks = np.stack(
        [cv2.resize(t.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for t in m]
    )
    dist = distance_at(masks)
    used = read(OUT / (key + ".json"))["estimates"]["aug"]["used"]
    old = read(OUT / (key + "-metrics.json"))["metrics"]
    strength = RADIUS * 0.8 * s["gain"]
    folder = base / ("sequence-" + key[-2:])
    bar = load_assets(row(key))[-1]
    cx = round(row(key)["pole_x"] * 0.8)
    scores = []
    responses = []
    last = None
    for j in range(len(q)):
        raw = read_input(base / key, j)
        inputs = (raw, None, None, masks[j], resize(q[j].astype("f") / 255.0), float(f[j]))
        options = dict(strength=strength, adjacent=pair(masks, j, dist), samples=32, scheme="split")
        signed = (inputs[4] - inputs[5]) * strength
        g = discontinuity(signed, masks[j], REQUEST * 0.8)
        v = combine(
            resize(raw)[:, :, ::-1],
            net(*inputs, **options)["adaptive"],
            net(*inputs, **options, stop=blade(used))["adaptive"],
            used,
            g,
        )
        subject = np.load(folder / f"{j + 1:05}.npy")
        reference = resize(cv2.imread(str(folder / f"{j + 1:05}.png"))[:, :, ::-1])
        zones_all = zones(subject * (1 - bar[..., 3]))
        zones_all.update(
            {
                k: w
                for k, w in pole_masks(bar, subject).items()
                if k in ("near_edge", "over_subject", "over_far")
            }
        )
        d, last = measure(v, reference, zones_all, last)
        scores.append(d)
        responses.append(
            [float(g.mean()), float((g * zones_all["near_edge"]).sum() / zones_all["near_edge"].sum())]
        )
        if j == 5 and not (SAVE / f"{key}-f06.npz").exists():
            tile = np.s_[138:438, cx - 115 : cx + 115]
            with (SAVE / f"{key}-f06.npz").open("xb") as fp:
                np.savez_compressed(
                    fp, g=g[tile], **{k: v[k][tile] for k in ("single", "dual", "shifted_single")}
                )
    metrics = stats(scores, list(v))
    for name, original in (("full", "S32"), ("comp", "aug"), ("mix", "mix")):
        for area in ("full", "near_edge"):
            np.testing.assert_allclose(metrics[area][name], old[area][original], atol=2e-5, rtol=0)
    print(key, np.round([a[0] for a in metrics["near_edge"].values()], 3), flush=True)
    put(
        SAVE / (key + ".json"),
        dict(
            keys=list(v),
            metrics=metrics,
            gate=np.mean(responses, 0).tolist(),
            totals={k: np.sum([z[k] for z in scores], 0).tolist() for k in scores[0]},
        ),
    )


@torch.inference_mode()
def run(folder):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    SAVE.mkdir(exist_ok=True)
    net = simulator(("adaptive",))
    for key in SETS:
        if not (SAVE / (key + ".json")).exists():
            test(key, folder, net)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
