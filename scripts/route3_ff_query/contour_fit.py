"""Train the joint two-surface network on the 263 cached training scenes."""

import argparse
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from torch.nn import functional as F

from src.ff_backing_range import bounded_backing
from src.ff_contour import PARTS, ContourNet, window
from src.ff_depth_edges import settle_backing
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import Layers, display
from src.ff_query_inference import RADIUS, restore
from src.ff_relief import scale_cues
from src.ff_relief_shape import render
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump

from .angular_video_fit import haloed, misplaced
from .assets import PORTABLE
from .contour_data import FIELDS
from .exposure import Samples
from .exposure import disk as random_disk
from .relief_data import crop


def smooth(v):
    return torch.sqrt(v * v + 1e-4) - 0.01


def flip(points, aug):
    """Follow the spatial augmentation of crop with the aperture points."""
    p = points.clone()
    if aug & 1:
        p[:, 1] *= -1
    if aug & 2:
        p[:, 0] *= -1
    return p.flip(1) if aug & 4 else p


def sample(r, box):
    get = lambda v: crop(v, *box).contiguous().cuda(non_blocking=True)
    out = {k: get(r[k]) for k in ("rgb", "signed", "dist", "bank", "alpha", "front", "front_ok", "back", "back_rgb", "back_ok", "target", "rays", "rays_ok", "recover")}
    out["scene"] = Layers(*[get(r["now"][k]).float() for k in FIELDS])
    return out


def broken(bank, chance, noise):
    """A failed flow returns unrelated pieces, often in one region only. Pairs share a source frame."""
    draw = lambda *s: torch.rand(s, device=bank.device, generator=noise)
    b, k, _, h, w = bank.shape
    if float(draw(1)) >= chance:
        return bank
    hit = (draw(b, k // 2, 1, 1, 1) < 0.2 + 0.6 * float(draw(1))).repeat_interleave(2, 1)
    move = [int(v) for v in (20 + 60 * draw(2)) * (2 * (draw(2) < 0.5) - 1)]
    field = F.interpolate(draw(b, 1, 4, 4), (h, w), mode="bicubic", align_corners=True)
    where = hit & (field > 0.75 * float(draw(1)))[:, None]
    return torch.where(where, torch.roll(bank, move, (-2, -1)), bank)


def slope(v, w, inner):
    """Error of the opacity steps, so that a soft rim stays soft and no ripple appears."""
    total = 0.0
    for axis in (-1, -2):
        total = total + ((v - v.roll(1, axis)).abs() * w)[inner].sum() / w[inner].sum().clamp_min(100)
    return total


def opacity_loss(net, scene, truth, w, inner, steps, balanced):
    """Few pixels are half covered. Averaged with the rest they hardly count, and rims
    come out hard. balanced gives soft and solid pixels the same say, and also judges
    the opacity before the free correction, so that the switch learns to trust the measure.
    """
    def part(alpha):
        miss, soft = smooth(alpha - truth), ((truth > 0.02) & (truth < 0.98)).float()
        mean = lambda v: (miss * v)[inner].sum() / v[inner].sum().clamp_min(100)
        plain = 0.5 * (mean(w * soft) + mean(w * (1 - soft))) if balanced else mean(w)
        return plain + steps * slope(alpha - truth, w, inner)

    return part(scene.alpha) + (0.5 * part(net.measured) if balanced else 0.0)


class Matte:
    """Composites of real mattes with hair and motion blur, seen through the deployed networks.

    The 3D scenes have hard edges, no motion and exact flow. A network trained on them
    alone cuts hair and jags blurred outlines on real clips. Masks, depth and the
    backgrounds from other frames are imperfect here, as they are in a video.
    """

    def __init__(self, args):
        self.samples = Samples(args.seed, 160, training_dir=args.proxy)
        self.plate = restore(ShutterPlate(), args.portable / "plate.pt")
        self.query = restore(ExposureQuery(), args.query)
        self.query.match_exposure = True
        self.noise = torch.Generator("cuda").manual_seed(args.seed + 403)
        self.halo, self.misalign, self.regauge = args.halo, args.misalign, args.regauge
        self.samples.longest, self.samples.thin = args.blur, args.thin
        self.broken, self.slope, self.balanced = args.broken, args.slope, args.balanced

    @torch.no_grad()
    def draw(self):
        x, base, bank, controls, truth, front, back = self.samples.exposure(self.plate)
        bank = misplaced(bank, self.misalign, self.noise) if self.misalign else bank.float()
        bank = broken(bank, self.broken, self.noise) if self.broken else bank
        scene = self.query(haloed(base, x, self.halo, self.noise) if self.halo else base, x, bank)[0]
        distance = (x[:, 4:5].float() - 128) / 5
        scene = settle_backing(bounded_backing(scene, distance, bank, size=41, reach=8.0), RADIUS, window=3, rounds=1)
        # The gauge of the video path: subject mean 0, visible scenery about -RADIUS.
        q = x[:, 3:4].float()
        inside, outside = (distance > 2).float(), (distance < -4).float()
        mean = lambda w: (q * w).sum() / w.sum().clamp_min(1)
        top, floor = mean(inside), mean(outside)
        signed = RADIUS * (q - top) / (top - floor).clamp_min(20)
        # Every composite has its scenery at depth 0. Left like that, the network learns
        # the number instead of reading the visible scenery, and pushes near bystanders
        # away on real clips. Move the plane, with the lens adjusted to the same picture.
        level = float(torch.rand((), generator=self.noise, device="cuda")) * 1.1 - 0.5 if self.regauge else 0.0
        scene = replace(scene, d=1 - (1 - scene.d) * (1 - level))
        signed = signed * (1 - level)
        controls = torch.stack([1 - (1 - controls[:, 0]) * (1 - level), controls[:, 1] / (1 - level)], 1)
        return dict(level=level, scene=scene, rgb=x[:, :3].float() / 255, signed=signed, dist=distance, scale=scale_cues(signed, distance, RADIUS), bank=bank,
                    controls=controls, truth=truth, front=front, back=back)

    def loss(self, net, weights, pad=16):
        s = self.draw()
        near = window(s["dist"])
        inner = (..., slice(pad, -pad), slice(pad, -pad))
        mean = lambda v, w: (v * w)[inner].sum() / w[inner].sum().clamp_min(100)
        scene = net.revise(s["scene"], s["rgb"], s["signed"], s["dist"], s["scale"], s["bank"], RADIUS)
        cover = s["front"][None, 3:]
        back = s["back"] if s["back"].ndim == 4 else s["back"][None]
        parts = dict(
            front=mean(smooth((scene.d[:, :1] - 1) * RADIUS), near * (cover > 0.05)),
            back=mean(smooth((scene.d[:, 1:] - s["level"]) * RADIUS), near),
            colour=mean(smooth(display(scene.bg) - display(back)).mean(1, keepdim=True), near * observed_in(s["bank"], display(back))),
            cover=opacity_loss(net, scene, cover, near, inner, self.slope, self.balanced),
        )
        edge = F.max_pool2d(cover, 15, 1, 7) + F.max_pool2d(-cover, 15, 1, 7)
        image = display(render(scene, s["controls"], random_disk(16, np.random.default_rng(int(torch.randint(1 << 30, (1,))))), fill=True))
        e, w = image - s["truth"], (1 + 4 * edge).expand(len(image), -1, -1, -1)
        optics = mean(smooth(e).mean(1, keepdim=True), w) + 0.25 * sum(mean(smooth(e - e.roll(1, a)).mean(1, keepdim=True), w) for a in (-1, -2))
        parts["optics"] = optics
        return sum(weights[k] * v for k, v in parts.items()), {"matte_" + k: float(v.detach()) for k, v in parts.items()}


def observed_in(bank, truth, sharpness=0.04):
    """Hidden colours that some other frame shows. Nobody can know the rest."""
    colour, seen = bank[0, :, :3].float() / 255, bank[0, :, 5:6] > 0
    miss = (colour - truth).abs().mean(1, keepdim=True)
    best = torch.where(seen, miss, torch.full_like(miss, 1.0)).amin(0, keepdim=True)
    return torch.exp(-((best / sharpness) ** 2))


def spoil(s, start, halo, misalign, noise, failed=0.0):
    """Give an exact 3D scene the errors of a video: displaced backgrounds and false halos."""
    bank = misplaced(s["bank"], misalign, noise) if misalign else s["bank"].float()
    bank = broken(bank, failed, noise) if failed else bank
    if halo:
        x = torch.cat([s["rgb"].float(), s["rgb"][:, :1].float(), 128 + 5 * s["dist"].float().clamp(-25, 25)], 1)
        start = haloed(start, x, halo, noise)
    return bank, start


def loss_of(net, r, s, rng, lens, weights, pad, *, only_observed=False, recover=6.0, flat=0.0, halo=0.0, misalign=0.0, noise=None, failed=0.0, steps=0.0, balanced=False):
    inner = (..., slice(pad, -pad), slice(pad, -pad))
    near = window(s["dist"].float())
    command = r["command"].cuda()
    start = s["scene"]
    if rng.random() < flat:
        # The video path keeps the subject on one plane.
        start = replace(start, d=torch.cat((torch.maximum(torch.ones_like(start.alpha), start.d[:, 1:] + 0.02), start.d[:, 1:]), 1))
    with torch.no_grad():
        bank, start = spoil(s, start, halo, misalign, noise, failed)
    scene = net.revise(start, s["rgb"].float() / 255, s["signed"].float(), s["dist"].float(), r["scale"].cuda(), bank, RADIUS)
    unit = min(r["span"], 12.0)
    mean = lambda v, w: (v * w)[inner].sum() / w[inner].sum().clamp_min(100)
    known, behind = s["front_ok"].float() * near, s["back_ok"].float() * near
    shown = behind * observed_in(s["bank"], s["back_rgb"].float() / 255) if only_observed else behind
    cover_ok = (s["alpha"] >= 0).float() * near
    truth = s["alpha"].float().clamp(0, 1)
    parts = dict(
        front=mean(smooth((scene.d[:, :1] - s["front"].float()) * unit), known),
        back=mean(smooth((scene.d[:, 1:] - s["back"].float()).clamp(-1, 1) * unit), behind),
        colour=mean(smooth(display(scene.bg) - s["back_rgb"].float() / 255).mean(1, keepdim=True), shown),
        cover=opacity_loss(net, scene, truth, cover_ok, inner, steps, balanced),
    )
    # One labelled focus with the sixteen known rays, and one random lens.
    i = rng.randrange(2)
    points = flip(r["disk"], r["aug"]).cuda()
    f, b = render(scene, command[2 * i][None], points, fill=True, parts=True)
    ok = s["rays_ok"][i].float()[:, None]
    parts["rays"] = mean(smooth(f[0][:, 3:] - s["rays"][i].float()[:, None]), ok * near)
    picture = display((f[0][:, :3] + (1 - f[0][:, 3:]) * b[0]).mean(0))[None]
    j = rng.randrange(4)
    other = display(render(scene, command[j][None], random_disk(16, lens), fill=True))
    optics = 0.0
    for image, k in ((picture, 2 * i), (other, j)):
        e = image - s["target"][k : k + 1].float() / 255
        w = 1 + 3 * near + recover * s["recover"][k // 2][None, None].float()
        optics = optics + mean(smooth(e).mean(1, keepdim=True), w)
        optics = optics + 0.25 * sum(mean(smooth(e - e.roll(1, a)).mean(1, keepdim=True), w) for a in (-1, -2))
    parts["optics"] = optics / 2
    return sum(weights[k] * v for k, v in parts.items()), {k: float(v.detach()) for k, v in parts.items()}


def main(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    held = {p.stem for p in args.held_out.glob("*.json")}
    paths = [p for p in sorted(args.cache.glob("*.pt")) if p.stem not in held][: args.limit]
    if len(held) != 30 or any(p.stem in held for p in paths):
        raise ValueError("Held-out scenes must stay out")
    start = time.monotonic()
    data = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in paths]
    net = ContourNet(parts=args.parts, evidence=args.evidence, bound=args.bound).cuda().to(memory_format=torch.channels_last).train()
    params = list(net.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, fused=True)
    matte = Matte(args) if args.matte else None
    noise = torch.Generator("cuda").manual_seed(args.seed + 71)
    rng, lens = random.Random(args.seed), np.random.default_rng(args.seed)
    root = args.out / args.name
    root.mkdir(parents=True)
    weights = dict(zip(("front", "back", "colour", "cover", "rays", "optics"), args.weights))
    for part in PARTS:
        if part not in args.parts:
            weights[part] = 0.0
    dump(root / "config.json", dict(name=args.name, parts=list(args.parts), weights=weights, observed=args.observed, recover=args.recover, flat=args.flat, matte=args.matte, regauge=args.regauge, halo=args.halo, misalign=args.misalign, evidence=args.evidence, blur=args.blur, thin=args.thin, broken=args.broken, slope=args.slope, bound=args.bound, balanced=args.balanced, steps=args.steps, seed=args.seed, lr=args.lr, size=args.size, batch=args.batch, scenes=len(data), params=sum(p.numel() for p in params)))
    print("scenes", len(data), "params", sum(p.numel() for p in params), flush=True)
    n, pad, log, recent = args.size, 24, (root / "loss.jsonl").open("x"), []
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        opt.zero_grad(set_to_none=True)
        for b in range(args.batch):
            if matte is not None and b < round(args.batch * args.matte):
                total, info = matte.loss(net, weights)
                (total / args.batch).backward()
                recent.append(info)
                continue
            r = rng.choice(data)
            if rng.random() < 0.85 and len(r["edge"]):
                yy, xx = divmod(int(r["edge"][rng.randrange(len(r["edge"]))]), 512)
            else:
                yy, xx = rng.randrange(512), rng.randrange(512)
            box = (*[max(0, min(512 - n, c + rng.randrange(-n // 3, n // 3) - n // 2)) for c in (yy, xx)], n, rng.randrange(8))
            total, info = loss_of(net, dict(r, aug=box[3]), sample(r, box), rng, lens, weights, pad, only_observed=args.observed, recover=args.recover, flat=args.flat, halo=args.halo, misalign=args.misalign, noise=noise, failed=args.broken, steps=args.slope, balanced=args.balanced)
            (total / args.batch).backward()
            recent.append(info)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(0.005, 1.0 / step))
        if step in (1, 20) or step % 250 == 0:
            keys = sorted({k for v in recent for k in v})
            row = {k: round(float(np.mean([v[k] for v in recent if k in v])), 5) for k in keys} | dict(step=step, seconds=round(time.monotonic() - start, 1))
            recent = []
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
    state = {k: v.cpu() for k, v in zip([k for k, _ in net.named_parameters()], ema, strict=True)}
    torch.save(state | dict(parts=torch.tensor([p in args.parts for p in PARTS]), evidence=torch.tensor(args.evidence), bound=torch.tensor(args.bound)), root / "ema.pt")
    dump(root / "complete.json", dict(seconds=time.monotonic() - start, peak_gib=torch.cuda.max_memory_allocated() / 2**30))


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "held-out", "out"):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    c.add_argument("--weights", nargs=6, type=float, default=[0.3, 0.1, 0.5, 0.3, 0.3, 4.0], help="front back colour cover rays optics")
    c.add_argument("--observed", action="store_true", help="Supervise hidden colours only where another frame shows them")
    c.add_argument("--recover", type=float, default=6.0, help="Extra image weight where rays recover hidden scenery")
    c.add_argument("--flat", type=float, default=0.0, help="Share of samples that start from a flat subject, as in the video path")
    c.add_argument("--matte", type=float, default=0.0, help="Share of each batch from composites of real mattes with hair and motion blur")
    c.add_argument("--regauge", action="store_true", help="Vary the depth of the flat scenery in the composites")
    c.add_argument("--halo", type=float, default=0.0)
    c.add_argument("--misalign", type=float, default=0.0)
    c.add_argument("--evidence", action="store_true", help="Reject backgrounds that disagree with the visible scenery, measure opacity, and never invent colour")
    c.add_argument("--blur", type=float, help="Longest motion blur of the composites, with a panning camera in half of them")
    c.add_argument("--thin", type=float, default=0.0, help="Share of the composites with a small subject")
    c.add_argument("--broken", type=float, default=0.0, help="Share of samples where the flow of some source frames failed")
    c.add_argument("--slope", type=float, default=0.0, help="Weight of the opacity steps within the coverage loss")
    c.add_argument("--bound", type=float, default=0.0, help="Limit the free opacity correction to this many standard errors of the measured opacity")
    c.add_argument("--balanced", action="store_true", help="Judge half-covered and solid pixels separately, and the measured opacity on its own")
    c.add_argument("--proxy", type=Path, help="Training mattes, needed with --matte")
    c.add_argument("--query", type=Path, help="Query weights of the candidate, needed with --matte")
    c.add_argument("--portable", type=Path, default=PORTABLE)
    c.add_argument("--steps", type=int, default=3000)
    c.add_argument("--seed", type=int, default=1224)
    c.add_argument("--lr", type=float, default=6e-4)
    c.add_argument("--size", type=int, default=192)
    c.add_argument("--batch", type=int, default=4)
    c.add_argument("--limit", type=int)
    main(c.parse_args())
