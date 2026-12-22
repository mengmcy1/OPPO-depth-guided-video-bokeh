"""Train a small RGB-disparity occlusion head on independent synthetic crops.

Only the sources in the existing proxy/train pool are used. Split by identity
before cropping. The internal holdout is for this head only. Other frozen
models may have seen those assets. The real videos are never loaded here.
"""

import argparse
import copy
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_defocus import box
from src.ff_depth_step import StepHead, features, pair_labels, peak
from src.ff_video_io import dump

from .stats import read


class Examples:
    def __init__(self, root, side=72):
        self.side = side
        index = read(root / "assets.json")

        def bank(kind):
            x = torch.as_tensor(np.load(root / (kind + ".npy")), device="cuda")
            assert len(set(index[kind])) == len(index[kind]) == len(x)
            return x

        self.actors = bank("actors")
        self.tex = bank("backgrounds")
        v = torch.arange(side, device="cuda").float() - (side - 1) / 2
        self.y, self.x = torch.meshgrid(v, v, indexing="ij")
        self.i = torch.arange(side, device="cuda")
        self.base = torch.stack([self.x, self.y], -1) * (2.0 / side)

    def batch(self, n, *, held=False):
        device = self.x.device

        def r(c=1):
            return torch.rand((n, c, 1, 1), device=device)

        def sample(bank):
            split = len(bank) * 9 // 10
            lo, hi = (split, len(bank)) if held else (0, split)
            ids = torch.randint(lo, hi, (n,), device=device)
            y, x = torch.randint(0, bank.shape[-2] - self.side + 1, (2, n, 1, 1), device=device)
            index = [ids[:, None, None]]
            if bank.ndim == 5:
                index.append(torch.randint(0, bank.shape[1], (n, 1, 1), device=device))
            index.extend([y + self.i[:, None], x + self.i])
            return bank[tuple(index)].permute(0, 3, 1, 2).float() / 255

        near, far = sample(self.tex), sample(self.tex)
        # Straight, curved and fine edges at all angles. Soft transitions model
        # sensor coverage. No special rock or scene-specific colors.
        theta = 2 * math.pi * r()
        x = self.x * theta.cos() + self.y * theta.sin()
        y = self.y * theta.cos() - self.x * theta.sin()
        v = x + (r() - 0.5) * self.side * 0.5 + (r() - 0.5) * y.square() * 0.022
        v = v + r() * 3 * (y * (0.05 + 0.42 * r()) + theta).sin()
        v = torch.where(r() < 0.16, 1.0 + r() * 6 - v.abs(), v)
        a = (0.5 + v / (0.75 + 1.9 * r())).clamp(0, 1)
        actor = sample(self.actors)
        frac = actor[:, 3:].mean((2, 3), keepdim=True)
        natural = (r() < 0.24) & (frac > 0.08) & (frac < 0.92)
        a = torch.where(natural, actor[:, 3:], a)
        near = torch.where(natural, actor[:, :3], near)
        # Include genuine slopes, texture edges without depth steps, and
        # spurious steps in the input. Only true occlusions have pair labels.
        kind = r()
        continuous = kind < 0.17
        slope = kind < 0.075
        false_step = (kind >= 0.075) & (kind < 0.135)
        a = torch.where(continuous, torch.zeros_like(a), a)
        front, back = srgb_to_linear(near), srgb_to_linear(far)
        raw = front * a + back * (1 - a)
        texture = (0.5 + x / 1.5).clamp(0, 1)
        raw = torch.where(slope, raw * (1 - 0.65 * texture), raw)
        rgb = linear_to_srgb(raw).clamp(0.0, 1.0)
        rgb = torch.lerp(rgb, box(rgb, 3), r() * 0.3)
        rgb = (rgb + torch.randn_like(rgb) * r() * 0.013).clamp(0, 1).mul(255).round() / 255
        # Perturb disparity independently from RGB: offsets, mixed depths,
        # spreading, omissions and low-frequency shape errors.
        occ = torch.where(false_step, texture, a)
        hard = (occ > 0.5).float()
        prior = torch.lerp(occ, hard, r())
        drift = (r(2) - 0.5) * (1.0 + 4.0 * r())
        error = (
            F.interpolate(
                torch.randn(n, 2, 6, 6, device=device),
                size=occ.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            * r()
            * 0.75
        )
        grid = self.base + (drift + error).permute(0, 2, 3, 1) * (2.0 / self.side)
        prior = F.grid_sample(prior, grid, padding_mode="border", align_corners=False)
        prior = torch.lerp(prior, box(prior, 3), r())
        prior = torch.lerp(prior, box(prior, 7), r().square())
        prior = torch.where(slope, (0.5 + x / (9 + 52 * r())).clamp(0, 1), prior)
        noise = F.interpolate(
            torch.randn(n, 1, 6, 6, device=device), size=occ.shape[2:], mode="bilinear", align_corners=False
        )
        gap = 2.0 + 14 * r()
        height = (prior - 0.5) * gap + x * (r() - 0.5) * 0.08 + noise * 0.32 * r()
        height = (height + torch.randn_like(a) * r() * 0.08).mul(13).round() / 13
        return rgb, height, a, front, back, continuous


def crop(x):
    return x[..., 10:-10, 10:-10]


def loss(logits, links, target, continuous, cues, aux):
    labels = pair_labels(target)
    edge = (labels > 0).any(1, keepdim=True).float()
    zone = peak(edge, 9)
    errors = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weight = (zone * 4 + 0.15 * (cues.width > 1.5)) * (~continuous)
    alpha = crop(errors * weight).sum() / crop(weight).sum().clamp_min(1)
    prob = logits.sigmoid()
    slope = (prob - target).diff(dim=-1).abs().mean() + (prob - target).diff(dim=-2).abs().mean()
    pair = F.cross_entropy(
        crop(links.flatten(0, 1)),
        crop(labels.flatten(0, 1)),
        weight=links.new_tensor([1.0, 12.0, 12.0]),
        ignore_index=-1,
    )
    return alpha + 1.25 * slope + aux * pair


@torch.inference_mode()
def validate(source, model, batches=16):
    data = {}

    def add(name, values):
        row = torch.stack([v.double().sum() for v in values])
        data[name] = data.get(name, 0.0) + row

    # Fixed seed and identity-disjoint texture bank.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(19023)
        for _ in range(batches):
            rgb, height, a, _, _, cont = source.batch(24, held=True)
            cues = features(rgb, height)
            y, pred = model(cues)
            truth = pair_labels(a)
            band = (peak((truth > 0).any(1, keepdim=True).float(), 9) > 0.5) & ~cont
            for k, alpha in (
                ("binary", (cues.sign >= 0).float()),
                ("linear", cues.depth_fraction),
                ("color", cues.matte),
                ("net", y.sigmoid()),
            ):
                e = abs(a - alpha)
                add(k, (crop(band), crop(band * e)))
            for k, edges in (
                ("depth", pair_labels(height)),
                ("net_pair", pred.argmax(2)),
                ("net_alpha", pair_labels(y.sigmoid())),
            ):
                positive = edges > 0
                # Suppress ties on flat fields only in the fixed difference detector.
                if k == "depth":
                    delta = torch.stack([(height - height.roll(-1, dim))[:, 0] for dim in (-1, -2)], 1)
                    positive = abs(delta) > 1.0
                    edges = torch.where(delta > 0, 1, 2)
                add(
                    k,
                    (
                        crop(positive),
                        crop(truth > 0),
                        crop((truth == edges) & positive),
                        crop(positive & cont),
                    ),
                )
    result = {}
    for k, v in data.items():
        if len(v) == 2:
            result[k] = dict(count=int(v[0]), alpha_mae=float(v[1] / v[0]))
        else:
            result[k] = dict(
                precision=float(v[2] / v[0].clamp_min(1)),
                recall=float(v[2] / v[1]),
                exact_directed_f1=float(2 * v[2] / (v[0] + v[1])),
                false_pairs_negative=int(v[3]),
            )
    return result


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    source = Examples(args.data)
    net = StepHead().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, fused=True)
    args.out.mkdir(parents=True)
    start = time.monotonic()
    for i in range(1, args.steps + 1):
        rgb, h, a, _, _, continuous = source.batch(args.batch)
        cues = features(rgb, h)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, links = net(cues)
        objective = loss(logits, links, a, continuous, cues, args.aux)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = 0.0001 + 0.00045 * (1 + math.cos(i * math.pi / args.steps))
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.012, 1.0 / i))
        if i == 1 or i % 250 == 0 or i == args.steps:
            print(i, round(objective.item(), 5), round(time.monotonic() - start, 2), flush=True)
    result = validate(source, ema)
    torch.save(ema.state_dict(), args.out / "head.pt")
    dump(
        args.out / "scores.json",
        dict(
            seed=args.seed,
            steps=args.steps,
            batch=args.batch,
            aux=args.aux,
            params=sum(x.numel() for x in net.parameters()),
            validation=result,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            seconds=time.monotonic() - start,
        ),
    )
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2212)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--aux", type=float, default=0.25)
    run(p.parse_args())
