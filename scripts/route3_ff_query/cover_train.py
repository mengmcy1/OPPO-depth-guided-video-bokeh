"""Optical training of a near surface, with a temporal and a matched planar control.

The observed plate underneath the occluder is treated as one layer in this
auxiliary training problem only. At inference the ordinary motion Query
still splits and renders the tracked subject and the backing separately.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.ff_motion_cover import TEMPORAL, MotionCover
from src.ff_optical_gs import display, pull_views
from src.ff_query_surfaces import sheet, splat
from src.ff_video_io import dump

from .cover_samples import COUNT, CROP
from .exposure import disk


def stack(crops):
    b, c, h, w = crops.shape
    return crops.transpose(0, 1).reshape(c, b * h, w)


def optics(pred, labels, points, target, method):
    """Stack vertically for gsplat. Ignore 24 px at *each* tile boundary.

    Largest centre displacement in training is 6.5 * (1 + 1.60).
    Even a 3-sigma footprint at the allowed axial width fits in the guard.
    """
    n = len(labels)
    focus = points.new_full((len(points),), target)
    top, plate, gap = stack(labels).split((4, 3, 1))
    with torch.no_grad():
        truth = pull_views(top, 1 + 1.6 * gap[0], points, focus)
        underneath = pull_views(plate, torch.ones_like(gap[0]), points, focus)
        correct = truth[:, :3] + (1 - truth[:, 3:]) * underneath
    v = stack(pred.axes)
    depth = 1 + stack(pred.lead)[0]
    rgba = stack(torch.cat([pred.premultiplied, pred.opacity], 1))
    moving = splat(depth, rgba, v, sheet(depth, v, method), method, points, focus)
    under = pull_views(stack(pred.behind), torch.ones_like(depth), points, focus)
    output = moving[:, :3] + (1.0 - moving[:, 3:]) * under

    def tiles(score):
        return score.reshape(n, 1, CROP, CROP)[:, :, 24:-24, 24:-24]

    coverage = tiles((moving[:, 3:] - truth[:, 3:]).abs().mean(0))
    mean = tiles((display(output.mean(0)) - display(correct.mean(0))).abs().mean(0))
    return mean, coverage


def objective(estimate, labels, points, target, method):
    _pm, alpha, behind, lead = labels.split([3, 1, 3, 1], 1)
    zone = F.max_pool2d(alpha, 13, 1, 6)
    edge = (zone + F.max_pool2d(-alpha, 13, 1, 6)).clamp(0, 1)
    w = 0.3 + zone + edge

    def cost(diff, weights=w):
        return (diff * weights).sum() / weights.sum().clamp_min(16)

    color, projected = optics(estimate, labels, points, target, method)
    keep = w[:, :, 24:-24, 24:-24]
    terms = {
        "matte": cost((estimate.opacity - alpha).abs()),
        "classification": cost(F.binary_cross_entropy_with_logits(estimate.logits, alpha, reduction="none")),
        "gap": cost((estimate.lead - 1.6 * lead).abs(), alpha + 0.25 * zone),
        "plate": cost((estimate.behind - behind).abs().mean(1, keepdim=True)),
        "color": cost(color, keep),
        "projected": cost(projected, keep),
        "shape": estimate.axes.square().mean(),
    }
    loss = (
        0.50 * terms["matte"] + 0.18 * terms["classification"] + 0.14 * terms["gap"]
        + 0.14 * terms["plate"] + terms["color"] + 0.38 * terms["projected"] + 0.0001 * terms["shape"]
    )
    return loss, terms


def run(args):
    folder = args.output / args.name
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    net = MotionCover().to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, fused=True)
    ema = {k: v.detach().clone() for k, v in net.named_parameters()}
    # Keep only the current training set in host memory, never optical footage.
    data = np.empty((args.blocks * COUNT, 5 + TEMPORAL + 8, CROP, CROP), np.uint8)
    for b in range(args.blocks):
        data[b * COUNT : (b + 1) * COUNT] = np.load(args.samples / f"block-{b:04d}.npy", mmap_mode="r")
    dump(folder / "config.json", {
        k: v for k, v in vars(args).items() if not isinstance(v, Path)
    } | {"params": sum(p.numel() for p in net.parameters()), "examples": len(data)})
    start = time.monotonic()
    with (folder / "loss.jsonl").open("x") as f:
        for i in range(1, args.steps + 1):
            if (i - 1) % (len(data) // args.batch) == 0:
                order = iter(rng.permutation(len(data))[:len(data) // args.batch * args.batch].reshape(-1, args.batch))
            batch = torch.as_tensor(data[next(order)], device="cuda")
            batch = batch.rot90(int(rng.integers(4)), (-2, -1))
            if rng.integers(2):
                batch = batch.flip(-1)
            raw, y = batch.split((5 + TEMPORAL, 8), 1)
            labels = y.float() / 255
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = 0.0006 * min(i / 100, 1.0) * (0.55 + 0.45 * math.cos(i * math.pi / args.steps))
            pred = net(raw, temporal=not args.single)
            nodes = disk(8, rng) * rng.uniform(2.5, 6.5)
            loss, terms = objective(pred, labels, nodes, float(rng.integers(2)), args.project)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.values()), list(net.parameters()), max(0.02, 1 / i))
            if i in (1, 25, args.steps) or i % 200 == 0:
                row = {k: round(float(v.detach()), 7) for k, v in dict(terms, loss=loss, norm=norm).items()}
                row.update(step=i, seconds=round(time.monotonic() - start, 2))
                print(json.dumps(row), file=f, flush=True)
                print(i, row["seconds"], row["matte"], row["gap"], row["color"], flush=True)
    torch.save({k: v.cpu() for k, v in ema.items()}, folder / "ema.pt")
    dump(folder / "time.json", {"seconds": time.monotonic() - start, "peak_gib": torch.cuda.max_memory_reserved() / 2**30})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--project", choices=["adaptive", "push", "fixed", "push_gated"], default="adaptive")
    p.add_argument("--single", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=144)
    p.add_argument("--steps", type=int, default=3800)
    p.add_argument("--seed", type=int, default=220412)
    p.add_argument("--batch", type=int, default=4)
    run(p.parse_args())
