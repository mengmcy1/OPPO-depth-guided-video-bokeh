"""Controlled multi-plane training with clean asset separation from the proxy.
Only the simulated input video, quantized visible disparity and noisy estimated
translations enter the network. The exact planes are for label generation only.
"""

import argparse
import json
import math
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump
from torch.nn import functional as F

from src.aperture_renderer import srgb_to_linear
from src.ff_optical_gs import display
from src.ff_ordered_query import (
    LayerQuery,
    oracle_disk,
    render_stack,
    transmittance,
    warp,
    witnesses,
)
from src.ff_quadrature import paired_seed

from .planes import WORK


def encode(rgba):
    alpha = rgba[:, :, 3:]
    weights = transmittance(alpha.transpose(0, 1)).transpose(0, 1) * alpha
    image = display((srgb_to_linear(rgba[:, :, :3]) * weights).sum(1))
    index = (alpha[:, :, 0] > 0.50).float().argmax(1)
    return (image * 255).round() / 255, index


class Training:
    def __init__(self, seed, size, *, training_dir=None):
        source = WORK / "train" if training_dir is None else training_dir
        self.rng = np.random.default_rng(seed)
        self.fg = (
            torch.as_tensor(np.load(source / "actors.npy"), device="cuda")
            .flatten(0, 1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        self.bg = (
            torch.as_tensor(np.load(source / "backgrounds.npy"), device="cuda")
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        self.size = size
        self.start = (self.fg.shape[-1] - size) // 2

    def draw(self):
        rng = self.rng
        v = rng.integers(len(self.fg), size=2).tolist()
        fore = self.fg[v].float() / 255.0
        back = self.bg[rng.integers(len(self.bg)) :][:1].float() / 255.0
        if rng.random() < 0.5:
            fore = fore.flip(3)
        if rng.random() < 0.5:
            fore = fore.flip(2)
        if rng.random() < 0.25:
            fore = fore.transpose(-1, -2)
        # About a third of examples have just one active near plane.
        if rng.random() < 0.32:
            fore[1, 3] = 0
        f = torch.cat([fore, torch.cat([back, torch.ones_like(back[:, :1])], 1)], 0)
        side = self.size
        a = self.start
        offsets = rng.integers(-36, 37, size=(4, 3, 2))
        if rng.random() < 0.68:
            offsets[:, -1, :] = 0
        # Each observation comes from an independently moving stack.
        real = torch.as_tensor(offsets, device="cuda", dtype=torch.float32)
        data = warp(f.repeat(4, 1, 1, 1), -real.flatten(0, 1), mode="nearest", pad="border").unflatten(
            0, (4, 3)
        )
        others, which = encode(data)
        truth = f[:, :, a : a + side, a : a + side]
        x, idx = encode(truth[None])
        # Corrupt registrations independently. The estimators trained here
        # do not receive exact optical flow or any source-frame alpha.
        scale = rng.choice([0.02, 0.25, 1.5, 5.0, 12.0], p=[0.50, 0.13, 0.15, 0.14, 0.08], size=(4, 3, 1))
        unreliable = rng.normal(size=scale.shape) * 0.18
        confidence = np.clip(1 / (1 + scale * 0.45) + unreliable, 0.025, 1.0)
        measured = offsets + rng.normal(size=offsets.shape) * scale
        reg = torch.as_tensor(
            np.concatenate([measured, confidence], axis=2), device="cuda", dtype=torch.float32
        )
        obs = witnesses(others, which, reg, shape=(side, side), origin=(a, a))
        # Physical inverse depths independent of camera settings.
        d = np.array([rng.uniform(0.57, 1.0), rng.uniform(0.17, 0.53), rng.uniform(0.002, 0.12)], "f")
        planes = torch.as_tensor(d, device="cuda")
        quantized = (planes * 255).round() / 255
        focus = planes[rng.integers(3)]
        scale = planes.new_tensor(rng.choice([4.0, 8.0, 12.0, 16.0, 24.0, 32.0]))
        return x[0], idx[0], quantized, obs, truth, planes, focus, scale


def run(args):
    root = WORK / "weights" / args.name
    root.mkdir(parents=True)
    tic = time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(args.seed + 29)
    data = Training(args.seed, args.size)
    net = LayerQuery().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=True, weight_decay=1.0e-4)
    ema = {k: v.detach().clone() for k, v in net.named_parameters()}

    def disk(n):
        half = paired_seed(n)
        return torch.as_tensor(np.vstack([half, -half]), device="cuda", dtype=torch.float32)

    label_pupil = disk(80)
    render_pupil = disk(args.samples)

    def rotated(p):
        t = rng.uniform(0, math.pi)
        c, s = math.cos(t), math.sin(t)
        return p @ p.new_tensor([[c, -s], [s, c]])

    cfg = dict(
        **vars(args),
        params=sum(v.numel() for v in net.parameters()),
        actors=len(data.fg) // 6,
        backgrounds=len(data.bg),
    )
    dump(root / "config.json", cfg)
    print(cfg)
    with (root / "log.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            opt.param_groups[0]["lr"] = (
                args.lr
                * min(1.0, step / 100)
                * (0.10 + 0.9 * (0.5 + 0.5 * math.cos(step * math.pi / args.steps)))
            )
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                raw, index, d, obs, layers, levels, focus, strength = data.draw()
                label_color = srgb_to_linear(layers[:, :3]) if args.linear else layers[:, :3]
                ref = oracle_disk(
                    label_color, layers[:, 3:4], levels, focus, strength, rotated(label_pupil)
                )
                alpha = layers[:, 3:4]
                reveal = transmittance(alpha)
                distance = F.max_pool2d(reveal, 25, 1, 12)
                edge = F.max_pool2d(alpha, 7, 1, 3) + F.max_pool2d(-alpha, 7, 1, 3)
                zone = edge.amax(0)
            pred = net(raw, index, d, obs, mode=args.mode, linear=args.linear)
            im = render_stack(
                pred,
                d,
                focus,
                strength,
                rotated(render_pupil),
                method=args.project,
                scale=1.25,
                chunk=32,
                truncate=False,
            )
            diff = display(im) - display(ref) if args.linear else im - ref
            focus_weight = torch.ones_like(zone) + 2 * zone
            margin = 20

            def crop(v, margin=margin):
                return v[..., margin:-margin, margin:-margin]

            def mean(v, weight):
                return (crop(v) * crop(weight)).sum() / crop(weight).sum().clamp_min(16)

            terms = {}
            terms["photo"] = mean((diff.abs() + 2 * diff.square()).mean(0), focus_weight)
            terms["edge"] = sum(
                mean((diff - diff.roll(1, i)).abs().mean(0), focus_weight) for i in [-1, -2]
            )
            w = distance * (0.15 + 0.85 * edge)
            terms["coverage"] = mean((pred.alpha - alpha).abs(), w)
            appearance = display(pred.colors) if args.linear else pred.colors
            terms["back"] = mean(
                (appearance - layers[:, :3]).abs().mean(1, keepdim=True),
                distance * alpha * (0.08 + 1.0 - reveal),
            )
            terms["shape"] = pred.axes.square().mean()
            loss = (
                terms["photo"]
                + 0.12 * terms["edge"]
                + args.mask * terms["coverage"]
                + args.color * terms["back"]
                + 0.00016 * terms["shape"]
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.values()), list(net.parameters()), max(0.025, 1 / step))
            if step in (1, 10, 40, args.steps) or step % 200 == 0:
                center = (transmittance(pred.alpha) * pred.alpha * pred.colors).sum(0)
                closed = (center - (srgb_to_linear(raw) if args.linear else raw)).abs().max()
                if closed > 5.0e-5:
                    raise ValueError(("centre error", float(closed)))
                row = {
                    k: round(float(v.detach()), 7)
                    for k, v in dict(terms, norm=norm, loss=loss, closed=closed).items()
                }
                row.update(step=step, seconds=round(time.monotonic() - tic, 3))
                print(step, row["seconds"], row["loss"], row["coverage"], row["back"], flush=True)
                print(json.dumps(row), file=log, flush=True)
    torch.save({k: v.cpu() for k, v in ema.items()}, root / "ema.pt")
    dump(
        root / "time.json",
        {"seconds": time.monotonic() - tic, "peak_gib": torch.cuda.max_memory_reserved() / 2**30},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=1220)
    p.add_argument("--steps", type=int, default=4200)
    p.add_argument("--lr", type=float, default=0.00065)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--project", default="adaptive", choices=["adaptive", "pull", "push", "fixed"])
    p.add_argument("--mode", default="full", choices=["full", "none", "uniform"])
    p.add_argument(
        "--linear", action="store_true", help="Train the sensor and pupil mixture in linear light"
    )
    p.add_argument("--mask", type=float, default=0.03)
    p.add_argument("--color", type=float, default=0.025)
    run(p.parse_args())
