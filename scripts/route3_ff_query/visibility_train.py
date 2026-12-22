"""Depth-width ablation. Train from individual rays and their lens averages.

Paired 2D/3D networks see the same images in the same order. Only centers and
covariances change. This controlled experiment supplies central coverage,
hence it is an optics diagnostic, not an end-to-end video evaluation.
"""

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_aperture_axes import ApertureAxes, context, reproject
from src.ff_aperture_visibility import ray_block
from src.ff_quadrature import pupil
from src.ff_sparse_pupil import assemble, directions
from src.ff_video_io import dump

from .visibility_surface import Scene, make, sample_coords
from .visibility_video import local_plate


def example(rng, disk, step):
    seed = int(rng.integers(500000, 3000000))
    k = int(rng.integers(12))
    scene = Scene(seed, k, disk.device)
    center = sample_coords(128, seed + 17, disk.device)
    raw, truth, a, area = make(scene, center)
    plate = local_plate(raw, a)
    use_known = step % 2 == 0
    if use_known:
        plate = truth
    amp = 0.0 if step % 4 in (0, 3) else rng.uniform(0.015, 0.055)
    near, far = [scene.depth(i) + amp * scene.residual[i] for i in (0, 1)]
    bank = assemble(near, far, a, raw, plate, near * a + far * (1 - a), 10.0, directions(disk))
    radius = float(rng.uniform(3.0, 10.0))
    focus = float(rng.choice([1.0, 0.9, 0.4, 0.18, 0.05]))
    # Fixed pixel integration per query, randomized aperture orientation.
    theta = float(rng.uniform(-math.pi, math.pi))
    rot = disk.new_tensor([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    xy = disk[rng.choice(len(disk), 6, replace=False)] @ rot
    q = sample_coords(16, seed + 19, disk.device)
    targets = []
    for pos in xy:
        q[:, :2] = pos
        targets.append(scene.integrate(q, focus, radius))
    focus_weight = area.float() + 0.15
    focus_weight[:13] = focus_weight[-13:] = 0.0
    focus_weight[:, :13] = focus_weight[:, -13:] = 0.0
    return bank, context(bank, plate), xy * radius, focus, torch.stack(targets), focus_weight


def objective(x, model, volume):
    bank, features, points, focus, target, w = x
    act = model(features)
    predicted = reproject(bank, act, volume=volume)
    rendered = ray_block(predicted.cloud, points, focus, bank.raw, bank.depth)["group"]
    residual = rendered - target

    def robust(x):
        return ((x.square().mean(-1) + 1.0e-5).sqrt() * w).sum() / w.sum()

    # Same optimizer, schedule and regularizer for both model families.
    loss = robust(residual) / len(points) + robust(residual.mean(0)) + 0.0001 * act.square().mean()
    return loss


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = args.out
    if (out / "summary.json").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    flat = ApertureAxes().cuda()
    deep = ApertureAxes().cuda()
    deep.load_state_dict(flat.state_dict())
    opt = torch.optim.AdamW([*flat.parameters(), *deep.parameters()], lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(args.steps, 2), eta_min=0.00015)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    log = []
    for step in range(args.steps):
        with torch.no_grad():
            data = example(rng, disk, step)
        opt.zero_grad(set_to_none=True)
        losses = []
        for model, volume in [(flat, False), (deep, True)]:
            loss = objective(data, model, volume)
            loss.backward()
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            losses.append(float(loss))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        log.append(losses)
        if step in (0, 9) or (step + 1) % 100 == 0:
            print(step + 1, np.mean(log[-100:], 0), round(time.monotonic() - start, 2), flush=True)
    for name, net in (("flat", flat), ("deep", deep)):
        torch.save(net.state_dict(), out / (name + ".pt"))
    dump(out / "loss.json", log)
    dump(
        out / "summary.json",
        dict(
            steps=args.steps,
            seed=args.seed,
            parameters=sum(p.numel() for p in flat.parameters()),
            start_loss=np.mean(log[:100], 0).tolist(),
            end_loss=np.mean(log[-100:], 0).tolist(),
            seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=7952)
    run(p.parse_args())
