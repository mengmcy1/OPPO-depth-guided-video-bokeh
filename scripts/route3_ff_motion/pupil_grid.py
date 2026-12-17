"""Pupil integration and controlled image scores, independent of the disk fit."""

import argparse
import math
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera import CATEGORIES, HOME, NETS, RUN, Clip, image_delta
from route3_ff_motion.render import Render
from src.ff_quadrature import disk_loss, pupil

RULES = [(n, scheme) for n in [32, 48, 64, 96] for scheme in ("legacy", "golden", "disk")]


def audit():
    rows = {}
    from scipy.special import j1

    # Independent frequencies and analytic occlusion by a half-plane.
    a = np.linspace(0.003, np.pi + 0.003, 239, endpoint=False)
    r = np.arange(0.13, 61.0, 0.37)
    directions = np.stack([np.cos(a), np.sin(a)])
    half = np.linspace(-1, 1, 231)
    oracle = (np.arccos(-half) + half * np.sqrt(np.maximum(0, 1 - half**2))) / np.pi
    spectral = 2 * j1(r) / r
    for n, scheme in RULES:
        p = pupil(n, 1.0, device="cpu", dtype=torch.float64, scheme=scheme).numpy()
        positions = p @ directions
        fill = (positions[:, :, None] <= half).mean(axis=0)
        gain = np.cos(positions[:, :, None] * r).mean(0)
        prior = np.exp(-0.5 * (0.675 * r) ** 2 / n)
        response = gain * prior
        rows[scheme + str(n)] = {
            "disk_loss": float(disk_loss(p[: n // 2].reshape(-1))[0]),
            "radial_moment": float((p * p).sum() / n),
            "moment_with_filter": float((p * p).sum() / n + 2 * 0.675**2 / n),
            "occlusion_rmse": float(np.mean((fill - oracle) ** 2) ** 0.5),
            "transfer_rmse": float(np.mean((response - spectral) ** 2) ** 0.5),
            "unfiltered_rmse": float(np.mean((gain - spectral) ** 2) ** 0.5),
            "center": float(np.linalg.norm(p.mean(0))),
        }
        print(scheme, n, *[round(v, 5) for v in rows[scheme + str(n)].values()])
    put(HOME / "quadrature.json", rows)


@torch.inference_mode()
def run(group):
    gs = Render(RUN / "kernel", NETS, ("adaptive",), device_controls=True, prune=True)
    folder = HOME / "pupil"
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    for code in CATEGORIES[group]:
        target = folder / (code + ".json")
        if target.exists():
            continue
        clip = Clip(code)
        raw, m, q, focus, adj = clip.frame(5)
        imgs = {}
        times = {}
        for n, scheme in RULES:
            key = scheme + str(n)
            t = time.monotonic()
            imgs[key] = gs(
                raw, None, None, m, q, focus, adjacent=adj, strength=clip.strength, samples=n, scheme=scheme
            )["adaptive"]
            times[key] = time.monotonic() - t
        scores = clip.score(imgs, 5)
        if code in ("tilt-05", "sequence-05", "sequence-10"):
            probe = folder / (code + ".npz")
            if not probe.exists():
                np.savez_compressed(probe, **{k: imgs[k] for k in ("legacy96", "disk96", "disk48", "legacy48")})
        delta = {k: image_delta(a, imgs["legacy96"]) for k, a in imgs.items()}
        put(target, {"sse": scores, "times": times, "vs_legacy96": delta})
        print(
            code,
            round(time.monotonic() - start, 2),
            [round(10 * math.log10(v[0] / v[1]), 3) for v in scores.values()],
            flush=True,
        )
    print("done", gs.fast.fallbacks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["flat", "tilt", "analysis"])
    choice = p.parse_args().group
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if choice == "analysis":
        audit()
    else:
        run(choice)
