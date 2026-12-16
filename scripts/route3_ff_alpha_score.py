"""Evaluate soft coverage against held-out AM-2k annotations with real SAM2 guides."""

import json
import time

import cv2
import numpy as np
import torch
from route3_ff_alpha_data import RUN, SEED
from route3_ff_alpha_train import motion_blur
from route3_ff_atb import put

from src.ff_alpha import CoverageNet, distance, predict
from src.ff_matte import estimate_silhouette


def model():
    net = CoverageNet()
    net.load_state_dict(torch.load(RUN / "fit/alpha.pt", map_location="cpu", weights_only=True))
    return net.to("cuda", memory_format=torch.channels_last).eval()


def old_estimate(rgb, m):
    # The old colour solver has no depth on these photographs. Give it clean
    # layer ordering on exactly the same coarse guide, foreground at one unit.
    c = rgb.astype("f") / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    matte = estimate_silhouette(c, m, np.where(m, 1.0, 2.0).astype("f"), 1.0, 1.0, 20.0, 0.5)
    if matte is None:
        return m.astype("f")
    return np.where(
        matte.confidence > 0,
        m * (1 - matte.confidence) + (1 - matte.transmittance[..., 0]) * matte.confidence,
        m,
    )


def scores(alpha, out, regions):
    return {
        name: {key: float(abs(v - alpha)[sel].mean()) for key, v in out.items()}
        for name, sel in regions.items()
        if sel.any()
    }


def summarize(rows):
    result = {}
    for area in ["whole", "band", "partial", "far"]:
        vals = [r[area] for r in rows if area in r]
        if not vals:
            continue
        shape = {key: np.array([r[key] for r in vals]) for key in vals[0]}
        result[area] = {
            "n": len(vals),
            "mean": {k: float(v.mean()) for k, v in shape.items()},
            "learned_over_blur_wins": int((shape["learned"] < shape["blur"]).sum()),
            "median_learned_minus_blur": float(np.median(shape["learned"] - shape["blur"])),
        }
    return result


@torch.inference_mode()
def score():
    dest = RUN / "dev"
    dest.mkdir()
    rows = json.loads((RUN / "guides/dev/index.json").read_text())
    net = model()
    rng = np.random.default_rng(SEED + 1)
    results = {"photo": [], "motion": []}
    begin = time.monotonic()
    for idx, row in enumerate(rows):
        a = np.load(RUN / "guides/dev" / row["name"])
        rgb = a[:, :, :3].copy()
        alpha = a[..., 4].astype("f") / 255
        m = a[..., 3] > 0
        d = distance(m)
        for arm, observations in results.items():
            if arm == "motion":
                blurred = motion_blur(np.dstack((rgb.astype("f") / 255, alpha)), 10.0, rng.uniform(0, np.pi))
                rgb = (blurred[..., :3] * 255 + 0.5).clip(0, 255).astype("uint8")
                alpha = blurred[..., 3].clip(0, 1)
            out = {
                "binary": m.astype("f"),
                "blur": cv2.GaussianBlur(m.astype("f"), (0, 0), 2.0),
                "colour": old_estimate(rgb, m),
                "learned": predict(net, rgb, m),
            }
            regions = {
                "whole": np.ones_like(m),
                "band": abs(d) <= 8,
                "partial": (alpha > 0.05) & (alpha < 0.95),
                "far": abs(d) > 12,
            }
            record = scores(alpha, out, regions)
            observations.append(dict(key=row["key"], iou=row["iou"], **record))
        if idx % 30 == 0:
            print(idx + 1, round(time.monotonic() - begin, 2), flush=True)
    put(dest / "each.json", results)
    summary = {}
    for arm, part in results.items():
        summary[arm] = {
            group: summarize(samples)
            for group, samples in [
                ("all", part),
                ("low", [r for r in part if r["iou"] < 0.6]),
                ("rest", [r for r in part if r["iou"] >= 0.6]),
            ]
        }
        print(arm, summary[arm]["all"], flush=True)
    put(dest / "summary.json", summary)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    score()
