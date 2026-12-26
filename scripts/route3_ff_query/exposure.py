"""Train with measured, exposure-averaged inputs and independent shutter/occlusion simulation.

Training correspondences are noisy simulated displacements. At application
time use the same unlabelled observation format measured by RAFT and VDA.
No proxy or development frames enter this code.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump
from route3_ff_optics.train import init_model
from torch.nn import functional as F

from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import Layers, display, pull_views
from src.ff_ordered_query import warp
from src.ff_quadrature import paired_seed
from src.ff_query_surfaces import render
from src.ff_shutter import background_radius

from .data import local
from .inputs import DEST
from .stack_train import Training
from .train import average


def disk(n, rng):
    u = paired_seed(n)
    theta = rng.uniform(0, math.pi)
    c, s = math.cos(theta), math.sin(theta)
    points = np.vstack((u, -u)) @ np.array([[c, s], [-s, c]])
    return torch.tensor(points, device="cuda", dtype=torch.float32)


def byte(x):
    return (x.clamp(0, 1) * 255).round().byte()


class Samples(Training):
    # Longest motion blur in pixels. None keeps the original range of 16 and a still camera.
    # A video at twice the size, followed by a panning camera, blurs both layers and further.
    longest = None
    # Share of subjects shown small, for tails and limbs that are thinner than their blur.
    thin = 0.0

    def exposure(self, plate):
        rng = self.rng
        size = self.size
        off = self.start
        crop = (..., slice(off, off + size), slice(off, off + size))
        fg = self.fg[rng.integers(len(self.fg))].float() / 255
        bg = self.bg[rng.integers(len(self.bg))].float() / 255
        if rng.random() < 0.5:
            fg = fg.flip(2)
        if rng.random() < 0.5:
            fg = fg.flip(1)
        if rng.random() < 0.5:
            fg = fg.transpose(1, 2)
        base = srgb_to_linear(bg)
        raw = torch.cat([srgb_to_linear(fg[:3]) * fg[3:], fg[3:]], 0)

        def gpu(v):
            return torch.as_tensor(v, device="cuda", dtype=torch.float32)

        if self.thin and rng.random() < self.thin:
            whole = raw.shape[-1]
            side = round(whole * rng.uniform(0.25, 0.7))
            top, left = rng.integers(0, whole - side + 1, 2)
            small = F.interpolate(raw[None], (side, side), mode="area")[0]
            raw = F.pad(small, (int(left), int(whole - side - left), int(top), int(whole - side - top)))
        angle = rng.uniform(-math.pi, math.pi)
        direction = gpu([math.cos(angle), math.sin(angle)])
        length = rng.choice([0.0, rng.uniform(0.5, 4), rng.uniform(3, 16)], p=[0.24, 0.28, 0.48])
        if self.longest and rng.random() < 0.45:
            length = rng.uniform(10, self.longest)
        taps = (torch.arange(16, device="cuda")[:, None] + 0.5) / 16 - 0.5
        motion = warp(raw[None].expand(16, -1, -1, -1), taps * direction * length, pad="border").mean(0)
        still, pans = base, np.zeros(9)
        if self.longest and rng.random() < 0.5:
            # The camera follows the subject. Every frame has its own shutter path over the scenery.
            turn, reach = rng.uniform(-math.pi, math.pi), rng.uniform(2, 0.6 * self.longest)
            pans = np.r_[reach, np.repeat(reach * rng.uniform(0.2, 1.6, 4), 2)]
            path = gpu([math.cos(turn), math.sin(turn)])
            base = warp(still[None].expand(16, -1, -1, -1), taps * path * pans[0], pad="border").mean(0)
        self.canvas = motion, base  # both exposed layers beyond the crop, for further frames of the same scene
        pm = motion[:3]
        a = motion[3:]
        image = pm + base * (1 - a)
        foreground = motion[crop]
        rear = base[crop]
        rgb = byte(display(image[crop]))
        # A point tracker sees an approximate silhouette and no true opacity.
        smooth = int(rng.choice([1, 3, 7, 11]))
        mask = F.avg_pool2d(a, smooth, 1, smooth // 2) > rng.uniform(0.25, 0.72)
        shift = gpu(rng.normal(size=(1, 2)) * rng.choice([0.2, 0.8, 1.8]))
        m = warp(mask.float()[None], shift, pad="border")[0, 0] > 0.5
        signed = distance(m.cpu().numpy())
        z = gpu(signed[off : off + size, off : off + size]).clamp(-24, 24)
        span = float(rng.uniform(0.28, 0.94))
        low = float(rng.uniform(0, 1 - span))
        r = float(rng.uniform(4, 12))
        sz = int(rng.choice([3, 5, 9, 13, 17]))
        jitter = gpu(rng.normal(0, 0.065, (1, 1, 7, 7)))
        residual = F.interpolate(jitter, size=(size, size), mode="bilinear", align_corners=False)[0]
        depth = F.avg_pool2d(a, sz, 1, sz // 2)[crop] + residual
        q = byte(low + span * depth)
        sensor = torch.cat([rgb, q, (128 + z * 5).round().byte()[None]], 0)[None]
        opacity, backing, front = plate(rgb[None].float() / 255, z[None, None])
        # Simulate the original tracked emitter with visible background depth
        # and a noisy continuation under it. Its absolute gauge is immaterial.
        base_d = depth.clamp(-0.7, 1.6)
        gap = background_radius((base_d[None] - 1) * r, z[None, None]) / r
        complete = ((z.abs() + z) * 0.5 / 10).clamp(0, 1)[None, None]
        gap = gap * (1.0 - complete) + complete
        inv = torch.cat([torch.ones_like(gap), 1.0 - gap], 1)
        axes = inv.new_zeros(1, 12, size, size)
        axes[:, 5::6] = -1
        layers = Layers(front, backing, opacity, inv, axes, inv * 0.0)
        # Four times, two independently perturbed versions of a displacement.
        delta = gpu(rng.uniform(-30.0, 30.0, (4, 1))) * direction + gpu(rng.normal(0, 4, (4, 2)))
        n = 8
        err_scale = rng.choice([0.03, 0.3, 1.0, 3.0, 9.0], size=(n, 1), p=[0.42, 0.18, 0.17, 0.13, 0.10])
        drift = gpu(rng.normal(size=(n, 2)) * err_scale)
        pos = delta.repeat_interleave(2, 0) + drift

        def take(img, p):
            return warp(
                img[None].expand(n, -1, -1, -1), p, shape=(size, size), origin=(off, off), pad="border"
            )

        shifted = take(motion, pos)
        clear = take(still, drift)
        if pans.any():
            clear = torch.stack([warp(clear[i : i + 1].expand(16, -1, -1, -1), taps * path * pans[i + 1], pad="border").mean(0) for i in range(n)])
        observed = display(shifted[:, :3] + (1.0 - shifted[:, 3:]) * clear)
        observed = (observed + gpu(rng.normal(0, 0.008, (n, 3, 1, 1)))).clamp(0, 1)
        src_alpha = shifted[:, 3:4]
        good = src_alpha < gpu(rng.uniform(0.24, 0.68, (n, 1, 1, 1)))
        good &= gpu(rng.random((n, 1, 1, 1))) > 0.1
        rel = 1.0 / (1.0 + torch.linalg.vector_norm(pos, dim=1)[:, None, None, None] * a[crop])
        conf = rel * good
        source_q = (low + span * (F.avg_pool2d(src_alpha, sz, 1, sz // 2) + residual)).clamp(0, 1)
        prior = low + span * residual
        gap_conf = 1.0 / (1.0 + 12 * (source_q - prior).abs())
        coherent = 1.0 / (1.0 + drift.norm(dim=1)[:, None, None, None])
        confidence = coherent.expand_as(source_q)
        descriptors = torch.cat(
            [
                observed,
                source_q,
                prior.expand_as(source_q),
                conf,
                confidence,
                gap_conf,
                1.0 - rel,
                confidence,
            ],
            1,
        )
        bank = byte(descriptors)[None]
        targets = gpu([[1.0, r], [0.0, r]])
        view = disk(64, rng) * r
        focus = torch.zeros(len(view), device="cuda")
        y = pull_views(foreground, torch.ones_like(z), view, focus)
        far = (y[:, :3] + (1 - y[:, 3:]) * rear).mean(0)
        b = pull_views(rear, torch.zeros_like(z), view, 1.0 - focus)
        near = foreground[:3] + (1 - foreground[3:]) * b.mean(0)
        return sensor, layers, bank, targets, display(torch.stack([near, far])), foreground, rear


def reference_rays(pm, back, nodes, radius):
    """Analytic shutter-integrated two-plane references at each lens position.

    Only the front plane moves within this training generator. Its premultiplied
    colour and alpha already contain the shutter integral. At near focus the
    rear plane shifts by -u*r. At far focus the front shifts by +u*r.
    """
    z = pm[3]
    f = z.new_zeros(len(nodes))
    rear = pull_views(back, torch.zeros_like(z), nodes * radius, f + 1)
    near = pm[None, :3] + (1 - pm[None, 3:]) * rear
    front = pull_views(pm, torch.ones_like(z), nodes * radius, f)
    far = front[:, :3] + (1 - front[:, 3:]) * back[None]
    return torch.stack([near, far])


def half_difference(rays, nodes):
    """Signed right-minus-left and bottom-minus-top means for antipodal samples."""
    if rays.ndim != 5 or nodes.shape != (rays.shape[1], 2) or len(nodes) % 2:
        raise ValueError("Expected paired lens samples and [focus, ray, RGB, H, W]")
    count = len(nodes) // 2
    # A sample on the dividing line contributes equally to both halves.
    signs = nodes[:count].sign().to(rays)
    delta = rays[:, :count] - rays[:, count:]
    return torch.einsum("ka,nkchw->nachw", signs, delta) / count


def objective(candidate, batch, operator, nodes, *, directional=0.0):
    _x, base, _bank, controls, truth, pm, back = batch
    pred, _logits = candidate
    rays = render(pred, controls, nodes, base_mode=operator, chunk=32, per_ray=True)
    image = rays.mean(1)
    err = display(image) - truth
    a = pm[3:]
    edge = F.max_pool2d(a, 15, 1, 7) + F.max_pool2d(-a, 15, 1, 7)
    area = 1 + 4 * edge

    def cost(value, wt):
        return average(value[..., 16:-16, 16:-16], wt[..., 16:-16, 16:-16])

    terms = {}
    terms["optics"] = cost((err.abs() + 2 * err.square()).mean((0, 1)), area)
    terms["grad"] = sum(cost((err - err.roll(1, i)).abs().mean((0, 1)), area) for i in (-2, -1))
    terms["coverage"] = cost((pred.alpha - a).abs(), area)
    terms["radiance"] = cost((display(pred.bg) - display(back)).abs().mean(1), a * area)
    w = pred.use[:, 0:1]
    terms["geometry"] = cost((pred.d - base.d).abs().mean(1), area)
    terms["shape"] = (pred.gs - base.gs).square().mean()
    terms["use"] = w.mean()
    loss = (
        terms["optics"]
        + 0.15 * terms["grad"]
        + 0.006 * terms["coverage"]
        + 0.009 * terms["radiance"]
        + 0.001 * terms["geometry"]
        + 0.0001 * terms["shape"]
    )
    if directional:
        with torch.no_grad():
            paired = reference_rays(pm, back, nodes, controls[0, 1])
            target = half_difference(paired, nodes)
        residual = half_difference(rays, nodes) - target
        terms["direction"] = cost(residual.abs().mean((0, 1, 2)), area)
        loss = loss + directional * terms["direction"]
    return loss, terms


def fit(args):
    t0 = time.monotonic()
    rng = np.random.default_rng(args.seed + 71)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    folder = args.output / args.name
    folder.mkdir(parents=True)
    dataset = Samples(args.seed, 128, training_dir=args.training_dir)
    # The historical loader also seeds the next module's initialization.
    plate = init_model("none", args.init_seed, checkpoint=args.plate).eval().shutter.requires_grad_(False)
    model = ExposureQuery().to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1.0e-4, fused=True)
    ema = {k: v.detach().clone() for k, v in model.named_parameters()}
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    dump(folder / "config.json", dict(**settings, params=sum(v.numel() for v in model.parameters())))
    with (folder / "loss.jsonl").open("x") as file:
        for i in range(1, args.steps + 1):
            with torch.no_grad():
                batch = dataset.exposure(plate)
            x, base, source = batch[:3]
            if args.reader == "local":
                source = local(x)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = (
                0.0005 * min(i / 70, 1) * (0.15 + 0.85 * 0.5 * (1 + math.cos(i / args.steps * math.pi)))
            )
            candidate = model(base, x, source, mode=args.mode)
            loss, terms = objective(candidate, batch, args.project, disk(16, rng), directional=args.directional)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.values()), list(model.parameters()), max(0.025, 1 / i))
            if i % 200 == 0 or i in (1, 12, 40, args.steps):
                row = {k: round(float(v.detach()), 7) for k, v in dict(terms, norm=norm, loss=loss).items()}
                row.update(step=i, seconds=round(time.monotonic() - t0, 2))
                print(json.dumps(row), file=file, flush=True)
                print(i, row["seconds"], row["optics"], row["coverage"], row["use"], flush=True)
    torch.save({k: v.cpu() for k, v in ema.items()}, folder / "ema.pt")
    dump(
        folder / "time.json",
        {"seconds": time.monotonic() - t0, "peak_gib": torch.cuda.max_memory_reserved() / 2**30},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--project", choices=["adaptive", "push", "tangent", "isotropic"], default="adaptive")
    p.add_argument("--steps", type=int, default=3800)
    p.add_argument("--mode", default="full", choices=["full", "uniform", "fixed_coverage"])
    p.add_argument("--seed", type=int, default=120209)
    p.add_argument("--init-seed", type=int, default=1217, help="Torch initialization independent of sample order")
    p.add_argument("--output", type=Path, default=DEST / "moving")
    p.add_argument("--training-dir", type=Path, help="Directory of actors.npy and backgrounds.npy")
    p.add_argument("--plate", type=Path, help="Frozen shutter-plate state dictionary")
    p.add_argument("--reader", choices=["temporal", "local"], default="temporal")
    p.add_argument("--directional", type=float, default=0.0, help="Signed half-aperture loss weight")
    fit(p.parse_args())
