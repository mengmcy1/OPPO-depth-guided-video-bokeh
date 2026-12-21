"""Synthesize occluders on independent training assets and run the frozen RAFT.

Intermediate files contain 8-bit crops and targets, never the motion fields.
Each example is seeded independently so sharding cannot change the scene.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.aperture_renderer import srgb_to_linear
from src.ff_defocus import box
from src.ff_motion_cover import encode, evidence
from src.ff_optical_gs import display
from src.ff_ordered_query import warp
from src.ff_video_models import load_raft

from .exposure import byte
from .inputs import save
from .stack_train import Training

COUNT = 32
SEED = 4081221
CROP = 128


def simulate(data, index):
    """Five independently composited times, noisy tracker and a disturbed depth prior."""
    rng = np.random.default_rng(SEED + index)
    device = data.fg.device
    h, w = data.fg.shape[-2:]

    def gpu(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    def velocity(limit):
        angle = rng.uniform(-math.pi, math.pi)
        return gpu([math.cos(angle), math.sin(angle)]) * rng.uniform(0, limit)

    def texture(collection):
        patch = collection[rng.integers(len(collection))].float() / 255
        if rng.integers(2):
            patch = patch.flip(-1)
        return patch.rot90(int(rng.integers(4)), (-2, -1))

    # The centre is not always the middle of the available interval.
    times = gpu(rng.choice([[0, -12, 12, -4, 4], [0, -2, 12, -1, 4], [0, -12, 2, -4, 1]]))
    shutter = float(rng.uniform(0.15, 1.0))

    def material(x, speed):
        taps = ((torch.arange(8, device=device) + 0.5) / 8 - 0.5) * shutter
        blurred = warp(x[None].expand(8, -1, -1, -1), -taps[:, None] * speed, pad="border").mean(0)
        return warp(blurred[None].expand(len(times), -1, -1, -1), -times[:, None] * speed, pad="border")

    subject = texture(data.fg)
    subject = torch.cat([srgb_to_linear(subject[:3]) * subject[3:], subject[3:]], 0)
    person = material(subject, velocity(8.0))
    wall = material(srgb_to_linear(texture(data.bg)), velocity(2.5) if rng.random() < 0.5 else gpu([0, 0]))
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    x = xx - (w - 1) * 0.5
    y = yy - (h - 1) * 0.5
    theta = rng.uniform(0, math.pi)
    nx, ny = math.cos(theta), math.sin(theta)
    along, across = nx * y - ny * x, nx * x + ny * y
    bend = rng.uniform(-8, 8) if rng.random() < 0.45 else 0.0
    axis = across - rng.uniform(-37, 37) + bend * torch.sin(along / rng.uniform(13, 55))
    width = math.exp(rng.uniform(math.log(1.5), math.log(23)))
    if rng.random() < 0.32:
        axis = torch.minimum(axis.abs(), (axis - rng.choice([-1, 1]) * (2 * width + rng.uniform(20, 85))).abs())
    gap = width - axis.abs()
    if rng.random() < 0.25:
        gap = torch.minimum(gap, rng.uniform(25, 88) - along.abs())
    alpha = (gap / rng.uniform(0.65, 2.1) + 0.5).clamp(0, 1)
    color = torch.lerp(texture(data.bg), gpu(rng.uniform(0.05, 0.94, size=(3, 1, 1))), float(rng.uniform(0, 0.85)))
    if rng.random() < 0.13:
        extra = texture(data.fg)
        alpha, color = extra[3], extra[:3]
    slab = material(torch.cat([srgb_to_linear(color) * alpha, alpha[None]], 0), velocity(3.2))
    kind = rng.choice(["front", "back", "absent"], p=[0.60, 0.22, 0.18])
    if kind == "absent":
        slab = torch.zeros_like(slab)
    if kind != "front":
        wall = slab[:, :3] + (1 - slab[:, 3:]) * wall
    plate = person[:, :3] + (1 - person[:, 3:]) * wall
    top = slab if kind == "front" else torch.zeros_like(slab)
    rgb = byte(display(top[:, :3] + (1 - top[:, 3:]) * plate)).float() / 255
    # Allow the tracker to bridge a true gap, jitter its contour or lose a limb.
    rough = person[:, 3:]
    if rng.random() < 0.8:
        rough = rough * (1 - top[:, 3:])
    rough = box(rough, int(rng.choice([1, 3, 5, 9, 13])))
    offset = gpu(rng.normal(size=(len(times), 2)) * rng.uniform(0.15, 1.75))
    masks = (warp(rough, offset, pad="border") > rng.uniform(0.23, 0.76)).float()
    # Only the observed central depth guide is fed to the estimator. Simulate
    # smooth errors, loss of contrast, occasional inversions and false bumps.
    lead = rng.uniform(0.16, 1.43)
    base = (box(person[:1, 3:], int(rng.choice([5, 11, 21, 39]))) - 1) * rng.uniform(0.35, 1.55)
    if kind == "front":
        apparent = lead * math.exp(rng.normal(0, 0.45))
    else:
        apparent = rng.uniform(-1.2, 0.0)
    if rng.random() < 0.24:
        apparent = rng.uniform(-0.65, 1.10)
    contrast = rng.uniform(0.0, 0.35) if rng.random() < 0.4 else rng.uniform(0.65, 1.0)
    footprint = box(slab[:1, 3:], int(rng.choice([1, 3, 7, 15, 29])))
    footprint = warp(footprint, gpu(rng.normal(0, 1.7, (1, 2))), pad="border")
    if kind == "back":
        footprint *= (1 - person[:1, 3:])
    guide = torch.lerp(base, torch.full_like(base, apparent), contrast * footprint)
    noise = gpu(rng.normal(0, rng.uniform(0.03, 0.32), (1, 1, 6, 6)))
    guide += F.interpolate(noise, (h, w), mode="bilinear", align_corners=False) + rng.normal(0, 0.09)
    labels = torch.cat([top[:1], plate[:1], torch.full_like(guide, lead / 1.6)], 1)
    return rgb, masks, guide, byte(labels)


def draw(data, raft, transform, index):
    rgb, masks, guide, truth = simulate(data, index)
    a, b = transform(rgb[:1].expand_as(rgb[1:]), rgb[1:])
    flow = raft(a, b)[-1].permute(0, 2, 3, 1)
    fields = encode(rgb[:1], masks[:1], guide, evidence(rgb, masks, flow))
    start = data.start
    return torch.cat([fields, truth], 1)[0, :, start : start + CROP, start : start + CROP]


@torch.inference_mode()
def run(args):
    data = Training(SEED, CROP, training_dir=args.training_dir)
    raft, transform = load_raft()
    t0 = time.monotonic()
    for number in range(args.part, args.blocks, args.parts):
        path = args.out / f"block-{number:04d}.npy"
        if path.exists():
            continue
        samples = torch.stack([draw(data, raft, transform, number * COUNT + j) for j in range(COUNT)])
        save(path, samples.cpu().numpy())
        print(number, round(time.monotonic() - t0, 1), round(torch.cuda.max_memory_reserved() / 2**30, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--blocks", type=int, default=144)
    torch.set_num_threads(2)
    run(p.parse_args())
