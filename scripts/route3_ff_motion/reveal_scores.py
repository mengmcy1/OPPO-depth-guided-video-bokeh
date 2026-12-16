"""Common-resolution evaluation for observed background transfer; no new masks."""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.metrics import MOVIE, RUN, N, models, quality, summarize
from src.ff_alpha import distance

HOME = RUN.parent / "route3-ff-reveal-2026-12-17"


def pred(root, i, arms):
    name = f"{i + 1:03}.npz"
    imgs = []
    for folder, key in arms:
        with np.load(HOME / folder / root.name / name) as d:
            imgs.append(d[key])
    return imgs


def sample(root, arms):
    shape = (1024, 576)
    stats = {}
    batch = []
    ious = []
    peak = 0
    summed = 0
    masks = np.load(root / "track.npz")["masks"]
    for i in range(N):
        with np.load(root / "frames" / f"{i:03}.npz") as f:
            ref = cv2.resize(f["ref"], shape, interpolation=cv2.INTER_AREA)
            alpha = f["subject"].astype("f")
        mask = alpha > 0.5
        ious.append(float(np.sum(mask & masks[i]) / max(1, np.sum(mask | masks[i]))))
        d = distance(mask)
        with np.load(root / "joint-vda-576" / f"{i:03}.npz") as z:
            prev = z["adaptive"]
        results = pred(root, i, arms)
        delta = abs(prev.astype("i") - results[0])
        peak = max(peak, int(delta.max()))
        summed += int(delta.sum())
        frame = np.stack([ref, *results])
        batch.append(frame)
        err = ((frame[1:].astype("f") - ref) / 255.0) ** 2
        regions = {
            "boundary": abs(d) <= 4,
            "exterior": (d >= -12) & (alpha < 0.02),
            "mixed": (alpha >= 0.02) & (alpha <= 0.98),
            "interior": (d < 12) & (alpha > 0.98),
        }
        for label, support in regions.items():
            w = cv2.resize(support.astype("f"), shape, interpolation=cv2.INTER_AREA)
            row = np.hstack(
                (w.sum(dtype="float64"), (w[None, :, :, None] * err).sum((1, 2, 3), dtype="float64"))
            )
            stats[label] = stats.get(label, 0) + row
    return (
        np.stack(batch),
        {k: a.tolist() for k, a in stats.items()},
        float(np.mean(ious)),
        {"max": peak, "mae": summed / (N * 1024 * 576 * 3)},
    )


@torch.inference_mode()
def run(tag, arms):
    names = tuple(k for _, k in arms)
    if names[0] != "copy" or len(set(names)) != len(names):
        raise ValueError("First arm should be copy, followed by distinct arms")
    dest = HOME / tag
    dest.mkdir(exist_ok=True)
    start = time.monotonic()
    nets = models()
    records = []
    for key, folder, pattern in [("flat", MOVIE, "sequence-??"), ("tilt-vda", RUN / "tilt", "tilt-??")]:
        for root in sorted(folder.glob(pattern)):
            file = dest / (root.name + ".json")
            if file.exists():
                v = json.loads(file.read_text())
                assert list(v["mean"]) == list(names)
            else:
                batch, areas, iou, replay = sample(root, arms)
                info = quality(batch, nets, names)
                prior = json.loads((RUN / "metrics" / (key + "-576") / (root.name + ".json")).read_text())
                assert prior["edge"]["boundary"][0] == areas["boundary"][0]
                v = {"code": root.name, "iou": iou, "edge": areas, "mean": info, "replay": replay}
                put(file, v)
                print(
                    root.name,
                    round(time.monotonic() - start, 1),
                    [(k, round(r["PSNR"], 3)) for k, r in info.items()],
                    flush=True,
                )
            records.append(v)
    assert len(records) == 27
    result = {}
    for label, items in [("combined", records), ("flat", records[:16]), ("tilt", records[16:])]:
        group = summarize(items, names)
        group.pop("ious")
        result[label] = group
    put(dest / "summary.json", result)
    print(result["combined"]["means"], result["combined"]["regions"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("arms", nargs="+", help="folder/key, e.g. direct/copy")
    opt = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    run(opt.tag, [s.split("/") for s in opt.arms])
