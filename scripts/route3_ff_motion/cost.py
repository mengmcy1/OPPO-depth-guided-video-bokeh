"""Warm-cache, one-GPU stage comparisons on the frozen 25-frame efficiency input."""

import argparse

import cv2
import numpy as np
import torch
from route3_ff_alpha_cost import WORK, N, frames, sizes, start
from route3_ff_atb import ROOT, put
from route3_ff_controlled import RADIUS
from route3_ff_motion_video import RUN, VERSIONS
from route3_ff_video import from_cache

from route3_ff_motion.render import Render


@torch.inference_mode()
def benchmark(version, side, tag, accelerate, prune):
    if side not in (1024, 1280):
        raise ValueError(side)
    w, h = side, side * 9 // 16
    dest = RUN / tag / (version + str(side))
    dest.mkdir(parents=True)
    params = {
        "alpha": ROOT / "outputs/route3-ff-alpha-2026-12-16/fit/alpha.pt",
        "weights": RUN / "shutter/weights/net.pt",
        "shutter": RUN / "shutter/plates/fit/net.pt",
    }
    arm = VERSIONS[version]
    torch.cuda.reset_peak_memory_stats()
    t0 = start()
    method = Render(RUN / "kernel", params, (arm,), device_controls=accelerate, prune=prune)
    out = []
    times = []
    with np.load(WORK / "controls.npz") as d:
        q = d["q"]
        fd = d["focus"]
    masks = np.load(WORK / "mask.npy")
    extra = 0.0
    if arm == "adaptive":
        from src.ff_subject import distance_at, pair

        tr = start()
        tracked = np.stack(
            [cv2.resize(v.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for v in masks]
        )
        distances = distance_at(tracked)
        extra = start() - tr
    t1 = start()
    for bgr, (i, small, f) in zip(frames(), from_cache(WORK, N), strict=True):
        t = start()
        m = cv2.resize(masks[i].astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        control = cv2.resize(q[i].astype("f") / 255, (w, h), interpolation=cv2.INTER_AREA)
        out.append(
            method(
                bgr,
                small,
                f,
                m,
                control,
                float(fd[i]),
                strength=RADIUS * w / 1280,
                adjacent=pair(tracked, i, distances) if arm == "adaptive" else None,
            )[arm]
        )
        times.append(start() - t)
        if not i % 5:
            print(version, side, i + 1, round(start() - t1, 2), flush=True)
    end = start()
    rgb = np.stack(out)
    assert rgb.shape == (N, h, w, 3)
    qa = {}
    if accelerate:
        old = np.load(RUN / "cost" / (version + str(side)) / "frames.npy")
    if version == "A" and not accelerate:
        old = np.load(WORK / (("hq" if w == 1024 else "hq720") + "-rgb.npy"))
    if accelerate or version == "A":
        delta = abs(rgb.astype("f") - old)
        qa.update(mae=float(delta.mean()), maximum=int(delta.max()), over_one=int((delta > 1).sum()))
    np.save(dest / "frames.npy", rgb)
    np.save(dest / "times.npy", times)
    report = {
        "version": version,
        "device_controls": accelerate,
        "prune": prune,
        "shape": [w, h],
        "n": N,
        **sizes(),
        "ready_s": end - t1 + extra,
        "elapsed_s": end - t0,
        "core_s": sum(times) + extra,
        "adjacent_setup_s": extra,
        "steady_frame_s": float(np.median(times[1:])),
        "vs_reference": qa,
        "fallbacks": method.fast.fallbacks,
        "calls": method.fast.calls,
    }
    put(dest / "summary.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=VERSIONS)
    p.add_argument("--side", type=int, default=1024)
    p.add_argument("--tag", default="cost")
    p.add_argument("--accelerate", action="store_true")
    p.add_argument("--prune", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    benchmark(args.version, args.side, args.tag, args.accelerate, args.prune)
