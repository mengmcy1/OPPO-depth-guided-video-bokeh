"""Use confidence from adjacent frames to attenuate updates to the optical scene.

This is an ablation of a frozen scene model, not video filtering. All
lens settings share the same adjustment. Reproduce the unmodified model's
stored output before interpreting the two attenuated alternatives.
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch
from route3_ff_motion.rack_atb import REAL
from route3_ff_motion.rack_probe import measure, stats
from route3_ff_motion.rack_video import predict
from route3_ff_motion.render import restore
from route3_ff_optics.data import OUT, dump
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.motion import load_occluder

from src.ff_disparity import RADIUS
from src.ff_exposure_query import (
    ExposureQuery,
    adjustment,
    limit_update,
    motion_consensus,
)
from src.ff_quadrature import pupil

from .davis_score import temporal
from .inputs import DEST, save
from .metrics import CODES
from .transfer import Video, decode, dest, layers

VARIANTS = ["mv-check", "mv-half"]


def local_flows(x, y):
    xy, ok = temporal(x, y)
    delta = cv2.absdiff(x, cv2.remap(y, xy, None, cv2.INTER_LINEAR))
    confidence = ok.astype("f") / (1 + (delta.astype("f") / 24.0) ** 2)
    uv = (xy + 0.5) * np.array([2 / x.shape[1], 2 / x.shape[0]], "f") - 1
    return torch.as_tensor(uv[None], device="cuda"), torch.as_tensor(confidence[None, None], device="cuda")


def entries(c, nets):
    baseline, top, refiner = nets
    window = deque()
    for j in range(len(c.t)):
        raw, m, d, x = c.frame(j)
        prior = predict(
            baseline,
            raw[:, :, ::-1].copy(),
            m,
            d,
            float(c.anchors[j]),
            0.8 * RADIUS,
            blocker=top if c.enabled else None,
        )
        base = layers(prior)
        revised = refiner(base, x, c.bank(j))[0]
        window.append((j, cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY), base, revised, adjustment(base, revised)))
        if j > 0:
            yield window[-2], [a for a in window if a[0] != j - 1]
            if len(window) == 3:
                window.popleft()
    yield window[-1], [window[-2]]


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    nets = (
        load_model(OUT, "init").shutter,
        load_occluder(),
        restore(ExposureQuery(), DEST / "moving/motion/ema.pt"),
    )
    t0 = time.monotonic()
    for name in args.clips or [*REAL, *CODES]:
        path = DEST / "pulls" / ("consensus-real" if name in REAL else "consensus") / f"{name}.json"
        if path.is_file():
            continue
        c = Video(name, "vda")
        original = np.load(dest(name) / "mv.npy", mmap_mode="r")
        store = {a: [] for a in VARIANTS}
        previous = None
        history = []
        weights = []
        maxima = []
        for (j, grey, base, revision, delta), others in entries(c, nets):
            neighbours = [(extra, *local_flows(grey, other)) for _, other, _, _, extra in others]
            scale = motion_consensus(delta, neighbours)
            active = delta.abs().amax(1, keepdim=True) > 0.02
            weights.append([int(active.sum()), float((scale * active).sum())])
            models = {
                a: limit_update(base, revision, factor)
                for a, factor in zip(VARIANTS, [scale, torch.full_like(scale, 0.5)], strict=True)
            }
            if j in (0, len(c.t) // 2, len(c.t) - 1):
                frame = decode(revision, float(c.t[j]), disk, "adaptive", True)
                maxima.append(int(cv2.absdiff(frame, original[j]).max()))
                if maxima[-1] > 1:
                    raise ValueError(("Base reconstruction changed", name, j, maxima))
            rendered = {a: decode(v, float(c.t[j]), disk, "adaptive", True) for a, v in models.items()}
            if j == 0:
                source = cv2.resize(
                    cv2.imread(str(c.folder / "input/00001.png")), (1024, 576), interpolation=cv2.INTER_AREA
                )[:, :, ::-1]
                for v in models.values():
                    np.testing.assert_array_equal(
                        decode(v, 0.0, disk[:1], "adaptive", True, radius=0.0), source
                    )
            if c.real:
                for key in VARIANTS:
                    store[key].append(rendered[key])
            else:
                ground, masks = c.truth(j)
                values, previous = measure(rendered, ground, masks, previous)
                history.append(values)
        if len(weights) != len(c.t):
            raise ValueError((len(weights), len(c.t)))
        out = {
            "args": {"prior": "vda", "arms": VARIANTS},
            "meta": c.info,
            "controls": weights,
            "anchors": maxima,
        }
        if c.real:
            for key, frames in store.items():
                target = dest(name) / (key + ".npy")
                if not target.exists():
                    save(target, np.stack(frames))
                else:
                    np.testing.assert_array_equal(np.load(target, mmap_mode="r"), np.stack(frames))
        else:
            out["scores"] = stats(history, VARIANTS)
            out["totals"] = {k: np.sum([v[k] for v in history], 0).tolist() for k in history[0]}
        dump(path, out)
        print(name, round(time.monotonic() - t0, 2), maxima, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+")
    run(p.parse_args())
