"""Paired checks for the optional small projection over the full K96 lens."""

from time import monotonic

import cv2
import numpy as np
import torch
from route3_ff_expand import MIDDLE, RUN, SCENES, write
from route3_ff_expand_render import build, display, inputs, project
from route3_ff_model import load_frozen, load_layers
from route3_ff_pupil import encode, render_frame
from route3_ff_pupil import inputs as tracked
from route3_ff_video import DEFAULT

from src.ff_small_splat import SmallSplat


def compare(net, fast, name, j):
    synthetic = name in SCENES
    if synthetic:
        obs = inputs(net, name, MIDDLE)
        gs = build(*obs)

        def evaluate(kernel):
            return display(project(gs, obs[-1], kernel))
    else:
        obs = next(tracked(name, {j}))[1:]

        def evaluate(kernel):
            return encode(render_frame(*obs, front_raster=kernel)[0])

    start = monotonic()
    ref = evaluate(None)
    t = monotonic()
    count = fast.fallbacks
    image = evaluate(fast)
    end = monotonic()
    error = np.abs(image.astype("f") - ref)
    report = {
        "name": name,
        "frame": j,
        "ref_s": t - start,
        "fast_s": end - t,
        "mae": float(error.mean()),
        "max": int(error.max()),
        "changed": int((error > 0).sum()),
        "fallbacks": fast.fallbacks - count,
        "elements": int(error.size),
    }
    print(report, flush=True)
    return report


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = (*load_frozen(), load_layers(DEFAULT / "layers-v3/step-2400.pt"))
    fast = SmallSplat(RUN / "kernel")
    data = [compare(net, fast, name, 13) for name in SCENES]
    for name, j in [("goat", 10), ("swan", 16), ("dog", 34), ("libby", 27)]:
        data.append(compare(net, fast, name, j))
    write(RUN / "accelerator-256.json", data)


if __name__ == "__main__":
    main()
