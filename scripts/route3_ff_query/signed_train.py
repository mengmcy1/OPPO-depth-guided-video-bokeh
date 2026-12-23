"""Controlled training of ordered Gaussians on synthetic optical observations."""

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_signed_layers import OrderedGaussians, optical
from src.ff_signed_observations import FEATURES
from src.ff_video_io import dump

from .exposure import disk
from .motion_variants import PRIORS
from .signed_scene import TOTAL, TRAIN
from .signed_targets import FRAMES, LENSES, N_PATCH, SIZE

PAD = 32
CORE = (..., slice(PAD, -PAD), slice(PAD, -PAD))


class Dataset:
    def __init__(self, root, indices):
        self.indices = list(indices)
        count = len(self.indices) * len(FRAMES) * N_PATCH
        self.sensor = np.empty((count, 2, FEATURES, SIZE, SIZE), "uint8")
        self.labels = np.empty((count, 22, SIZE, SIZE), "uint8")
        self.gap = np.empty((count, 2), "f")
        self.lens = np.empty(count, "i")

        def receive(k):
            i = self.indices[k]
            width = len(FRAMES) * N_PATCH
            target = slice(k * width, (k + 1) * width)
            with np.load(root / "labels" / f"{i:03}.npz") as f:
                self.labels[target] = f["labels"].reshape(width, 22, SIZE, SIZE)
                self.gap[target] = np.repeat(f["gap"], N_PATCH, axis=0)
                self.lens[target] = np.repeat(f["lens"], N_PATCH)
            with np.load(root / "features" / f"{i:03}.npz") as f:
                for j, p in enumerate(PRIORS):
                    self.sensor[target, j] = f[p].reshape(width, FEATURES, SIZE, SIZE)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(receive, range(len(self.indices))))
        self.groups = [np.flatnonzero(self.lens == i) for i in range(len(LENSES))]

    def batch(self, n, rng, *, device="cuda", prior=None, augment=True):
        draw = int(rng.integers(len(LENSES)))
        ix = rng.choice(self.groups[draw], size=n, replace=False)
        ids = rng.integers(2, size=n) if prior is None else np.full(n, prior)
        x = torch.as_tensor(self.sensor[ix, ids], device=device)
        y = torch.as_tensor(self.labels[ix], device=device)
        gap = torch.as_tensor(self.gap[ix], device=device)
        if augment:
            if rng.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if rng.random() < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            if rng.random() < 0.25:
                x, y = x.transpose(2, 3), y.transpose(2, 3)
        return x, y.float() / 255.0, gap, LENSES[draw]


def known(y):
    near, actor, mid, bg, coverage, truth = y.split([4, 4, 4, 3, 4, 3], 1)
    ones = torch.ones_like(near[:, :1])
    layers = torch.stack([near, actor, mid, torch.cat((bg, ones), 1)])
    return layers[:, :, :3], layers[:, :, 3:], coverage, truth


def error(pred, y, gap, lens, unit, *, method="adaptive", aperture=1.0, prefilter_scale=0.0):
    pm, alpha, w, truth = known(y)
    f, scale = lens
    obj = torch.cat([alpha[0], alpha[2]], 1)
    active = 1 - (1 - alpha[0]) * (1 - alpha[2])
    role = alpha[0] / active.clamp_min(0.003)
    zone = F.max_pool2d(active, 21, 1, 10)
    contour = F.max_pool2d(alpha[1], 11, 1, 5) + F.max_pool2d(-alpha[1], 11, 1, 5)
    m = 0.11 + 0.55 * zone + 0.4 * contour + active

    def avg(value, weight):
        return (value * weight).sum() / weight.sum().clamp_min(20)

    def bce(x, target):
        return F.binary_cross_entropy_with_logits(x, target, reduction="none")

    cover, side, subject = pred.logits.split(1, 1)
    terms = {
        "detect": avg(bce(cover, active), 0.24 + 0.56 * zone + active),
        "order": avg(bce(side, role), active),
        "subject": avg(bce(subject, alpha[1]), 0.12 + contour + active),
        "alpha": avg((pred.alpha - alpha).abs().sum(0), m),
        "gap": avg((pred.gaps - gap[:, :, None, None]).abs(), obj + 0.16 * F.max_pool2d(obj, 15, 1, 7)),
        "color": avg((pred.colors * alpha - pm).abs().mean(2).sum(0, keepdim=False)[:, None], m),
        "shape": pred.gauss[:, :, :5].square().mean(),
    }
    regular = (
        0.33 * terms["detect"]
        + 0.10 * terms["order"]
        + 0.23 * terms["subject"]
        + 0.65 * terms["alpha"]
        + 0.42 * terms["gap"]
        + 0.48 * terms["color"]
        + 0.00012 * terms["shape"]
    )
    if not aperture:
        return regular, terms
    rendered, owner = optical(pred, unit * scale, f, method=method, prefilter_scale=prefilter_scale)
    mask = m[CORE]
    terms["image"] = avg((rendered[CORE] - truth[CORE]).abs().mean(1, keepdim=True), mask)
    terms["rays"] = avg((owner[CORE] - w[CORE]).abs().sum(1, keepdim=True), mask)
    loss = regular + aperture * (3.5 * terms["image"] + 0.7 * terms["rays"])
    return loss, terms


def validate(net, data, args):
    # Repeat the exact same validation crops and lens settings for each checkpoint.
    with torch.no_grad():
        rng = np.random.default_rng(41230)
        score = {}
        for j in range(args.probe):
            x, y, gap, lens = data.batch(args.batch, rng, prior=j % 2, augment=False)
            pred = net(x, use_query=not args.no_query)
            unit = disk(args.views, rng)
            loss, terms = error(pred, y, gap, lens, unit, method=args.method, prefilter_scale=args.prefilter)
            for k, t in dict(loss=loss, **terms).items():
                score[k] = score.get(k, 0.0) + float(t) / args.probe
        return score


def train(args):
    if not 1 <= args.count <= TRAIN or args.count > args.val_start or args.val_start + args.val_count > TOTAL:
        raise ValueError("Overlapping or invalid train and probe groups")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = time.monotonic()
    data = Dataset(args.root, range(args.count))
    dev = Dataset(args.root, range(args.val_start, args.val_start + args.val_count))
    dest = args.root / "weights" / args.run
    net = OrderedGaussians().to("cuda", memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=True)
    dest.mkdir(parents=True, exist_ok=False)
    dump(
        dest / "config.json",
        dict(
            **{k: v for k, v in vars(args).items() if k != "root"},
            params=sum(a.numel() for a in net.parameters()),
            size=SIZE,
            guard=PAD,
            settings=LENSES,
            priors=PRIORS,
            input_channels=FEATURES,
            labels="A train, joint 64, 16 shutter",
        ),
    )
    print("loaded", args.run, round(time.monotonic() - start, 2), flush=True)
    with (dest / "metrics.jsonl").open("x") as log:
        group = {}
        length = 0
        for i in range(1, args.steps + 1):
            x, y, gap, lens = data.batch(args.batch, rng)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = (
                args.lr
                * min(i / min(120, args.steps * 0.10), 1.0)
                * (0.55 + 0.45 * math.cos(i * math.pi / args.steps))
            )
            pred = net(x, use_query=not args.no_query)
            unit = disk(args.views, rng)
            loss, terms = error(
                pred,
                y,
                gap,
                lens,
                unit,
                method=args.method,
                aperture=args.optics if i > args.warmup else 0.0,
                prefilter_scale=args.prefilter,
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), [p.detach() for p in net.parameters()], max(0.015, 2.0 / (i + 1))
                )
            for k, t in dict(**terms, loss=loss, norm=norm).items():
                group[k] = group.get(k, 0) + t.detach()
            length += 1
            if i in (1, 20, args.steps) or i % args.log == 0:
                rec = dict(step=i, train={k: round(float(v / length), 7) for k, v in group.items()})
                if args.probe and (i == args.steps or i % args.interval == 0):
                    rec["probe"] = validate(ema, dev, args)
                rec.update(
                    seconds=round(time.monotonic() - start, 2),
                    peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                )
                print(json.dumps(rec, allow_nan=False), file=log, flush=True)
                print(
                    i,
                    rec["seconds"],
                    rec["train"]["alpha"],
                    rec["train"]["gap"],
                    rec["train"].get("image"),
                    round(rec.get("probe", {}).get("image", 0.0), 5),
                    rec["peak_mib"],
                    flush=True,
                )
                group = {}
                length = 0
            if i == args.steps or i % args.interval == 0:
                name = "ema.pt" if i == args.steps else f"ema-{i:05}.pt"
                torch.save(ema.state_dict(), dest / name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--run", required=True)
    cli.add_argument("--count", type=int, default=TRAIN)
    cli.add_argument("--val-start", type=int, default=TRAIN)
    cli.add_argument("--val-count", type=int, default=TOTAL - TRAIN)
    cli.add_argument("--seed", type=int, default=232612)
    cli.add_argument("--steps", type=int, default=4000)
    cli.add_argument("--interval", type=int, default=1000)
    cli.add_argument("--warmup", type=int, default=300)
    cli.add_argument("--batch", type=int, default=6)
    cli.add_argument("--log", type=int, default=100)
    cli.add_argument("--probe", type=int, default=24)
    cli.add_argument("--lr", type=float, default=0.00048)
    cli.add_argument("--views", type=int, default=8)
    cli.add_argument(
        "--method", choices=("adaptive", "fixed", "push", "push_gated", "pull"), default="adaptive"
    )
    cli.add_argument("--optics", type=float, default=1.0)
    cli.add_argument("--prefilter", type=float, default=0.0)
    cli.add_argument("--no-query", action="store_true")
    train(cli.parse_args())
