"""Render several candidates in one pass with unquantized intermediate layers."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_controlled import RADIUS
from route3_ff_expand import read
from route3_ff_video import from_cache

from route3_ff_motion.cache import RUN
from route3_ff_motion.movie_render import WEIGHTS
from route3_ff_motion.movies import MOVIE, N
from route3_ff_motion.render import Render
from route3_ff_motion.tilt import FOCUS, KEYS, TILT
from src.ff_subject import distance_at, pair

ARMS = ("base", "low", "joint", "offset", "adaptive")


def known(root):
    path = root / "input/known.npz"
    if path.exists():
        return
    controls = []
    for i in range(N):
        with np.load(root / "frames" / f"{i:03}.npz") as item:
            controls.append(item["control"])
    np.savez(path, q=np.stack(controls), focus=np.full(N, FOCUS))


def render(net, root, mode, *, native576=False):
    source = root / "input"
    path = root / ("joint-" + mode + ("-576" if native576 else ""))
    path.mkdir(exist_ok=True)
    masks = np.load(root / "track.npz")["masks"]
    n = len(masks)
    with np.load(source / ("known.npz" if mode == "known" else "controls.npz")) as z:
        q = z["q"].astype("f") / 255.0
        focus = z["focus"]
    if native576:
        # Keep exactly the same inputs and strength convention as endtoend.
        masks = np.stack(
            [
                cv2.resize(m.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for m in masks
            ]
        )
        q = np.stack([cv2.resize(v, (1024, 576), interpolation=cv2.INTER_AREA) for v in q])
    dist = distance_at(masks)
    for i, small, fields in from_cache(root, n):
        dest = path / f"{i:03}.npz"
        if dest.exists():
            continue
        image = cv2.imread(str(source / f"{i + 1:05}.png"))
        opts = {"strength": RADIUS * (0.8 if native576 else 1.0), "adjacent": pair(masks, i, dist)}
        values = (image, small, fields, masks[i], q[i], float(focus[i]))
        if i == 0:
            closed = net(*values, stop=float("inf"), **opts)
            reference = cv2.resize(image, (1024, 576), interpolation=cv2.INTER_AREA) if native576 else image
            dif = {k: int(abs(v.astype("i") - reference[:, :, ::-1]).max()) for k, v in closed.items()}
            if any(dif.values()):
                raise ValueError(("closed aperture", dif))
            if not (path / "zero.json").exists():
                put(path / "zero.json", dif)
        out = net(*values, **opts)
        if root.name == "horse":
            old = cv2.imread(str(root / f"frames/{i + 1:05}.png"))
            np.testing.assert_allclose(out["low"], old[:, :, ::-1], atol=1)
        tmp = dest.with_suffix(".part.npz")
        np.savez(tmp, **out)
        tmp.replace(dest)
    assert len(list(path.glob("???.npz"))) == n
    return read(path / "zero.json")


@torch.inference_mode()
def main(mode, accelerate):
    start = time.monotonic()
    weights = {**WEIGHTS, "shutter": RUN / "shutter/plates/fit/net.pt"}
    native576 = mode in ("flat576", "tilt576")
    if native576 and not accelerate:
        raise ValueError("Run native 576p with --gpu-controls, as timed")
    model = Render(RUN / "kernel", weights, ARMS, device_controls=accelerate, prune=native576)
    data = {}
    if mode == "flat576":
        roots = sorted(MOVIE.glob("sequence-??"))
        assert len(roots) == 16
    else:
        roots = [RUN / "horse"] if mode == "horse" else [TILT / code for code in KEYS]
    for root in roots:
        if mode == "known":
            known(root)
        data[root.name] = render(model, root, "vda" if native576 else mode, native576=native576)
        print(mode, root.name, round(time.monotonic() - start, 2), flush=True)
    put(
        RUN / (mode + "-arms.json"),
        {
            "zero": data,
            "accelerated": accelerate,
            "native576": native576,
            "seconds": time.monotonic() - start,
            "fallbacks": model.fast.fallbacks,
            "cuda_calls": model.fast.calls,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["horse", "known", "vda", "flat576", "tilt576"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    p.add_argument("--gpu-controls", action="store_true")
    args = p.parse_args()
    main(args.mode, args.gpu_controls)
