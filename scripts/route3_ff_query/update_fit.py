"""Train the update network on static 3D scenes, with or without the neighbouring frames.

Reads the caches of contour_data (layers and truth) and update_data (neighbours).
Scenes of the --held-out caches never enter. Half of the samples use the motion
solved from flow and colours, the others the true one with errors of the same kind.
"""

import argparse
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.ff_optical_gs import display
from src.ff_query_inference import RADIUS
from src.ff_relief_shape import render
from src.ff_update import PARTS, UpdateNet, Views
from src.ff_video_io import dump

from .assets import PORTABLE
from .contour_fit import flip, observed_in, sample, slope, smooth
from .exposure import disk as random_disk
from .relief_data import crop
from .update_motion import Moving
from .update_views import MARGIN, close, rolling, warped


def draw_views(r, v, box, rng, noise, relief=None):
    """Some neighbours within the lens and their motion, as wrong as an estimate. relief is added to every depth."""
    radius = float(r["command"][0, 1])
    solved = v["doubt"] < 0.2 and len(close(v["solved"], radius, 0.1, 1.4)) >= 3 and rng.random() < 0.5
    motion = v["solved"] if solved else v["true"]
    names = close(motion, radius, 0.1, 1.4)
    names = rng.sample(names, min(len(names), rng.randint(3, 10)))
    planes, places = [np.array(motion[j][0]) for j in names], np.stack([motion[j][1] for j in names])
    bend = None if relief is None else torch.as_tensor(places, dtype=torch.float32, device="cuda")[:, :, None, None] * relief
    if not solved:
        places = places * (1 + noise.normal(0, 0.05)) + noise.normal(0, 0.02 * radius, places.shape)
    for h in planes:
        h[:2, 2] += noise.normal(0, 0.1, 2)
    pictures, seen = warped(v["pictures"][[v["frames"].index(j) for j in names]], planes, box, bend=bend)
    place = flip(torch.as_tensor(places, dtype=torch.float32), box[3]).cuda()
    return Views(pictures, seen, place[:, :, None, None], MARGIN)


def losses(net, r, v, s, views, rng, lens, weights, pad, *, flat=0.5, recover=10.0, decay=0.8, relief=0.0, wrong=0.0):
    """relief was added to every depth of the scene, 1 x 1 x h x w. wrong is the error of both depths the network starts with, 1 x 2 x h x w."""
    inner = (..., slice(pad, -pad), slice(pad, -pad))
    mean = lambda e, w: (e * w)[inner].sum() / w[inner].sum().clamp_min(100)
    start, command, unit = s["scene"], r["command"].cuda(), min(r["span"], 12.0)
    if rng.random() < flat:
        start = replace(start, d=torch.cat((torch.maximum(torch.ones_like(start.alpha), start.d[:, 1:] + 0.02), start.d[:, 1:]), 1))
    prior = s["signed"].float() + RADIUS * (relief + (torch.lerp(wrong[:, 1:], wrong[:, :1], start.alpha) if torch.is_tensor(wrong) else 0.0))
    start = replace(start, d=start.d + relief + wrong)
    rounds = net(start, s["rgb"].float() / 255, prior, s["dist"].float(), r["scale"].cuda(), views, RADIUS)
    rounds = [replace(q, d=q.d - relief) for q in rounds]  # truth and lens know nothing of the relief
    truth, known = s["alpha"].float().clamp(0, 1), (s["alpha"] >= 0).float()
    visible = s["surface_ok"].float() * known * (truth < 0.02)
    # What no frame shows can only be guessed. It counts less, but the subject's own colour there is wrong for certain.
    shown = s["back_ok"].float() * (0.3 + 0.7 * observed_in(s["bank"], s["back_rgb"].float() / 255))
    parts = dict.fromkeys(("front", "back", "scenery", "colour", "cover"), 0.0)
    for t, scene in enumerate(rounds):
        share = decay ** (len(rounds) - 1 - t)
        miss = lambda have, want, limit: smooth((have - want.float().clamp(-1.8, 4)).clamp(-limit, limit) * unit)
        parts["front"] = parts["front"] + share * mean(miss(scene.d[:, :1], s["front"], 2.0), s["front_ok"].float())
        parts["back"] = parts["back"] + share * mean(miss(scene.d[:, 1:], s["back"], 1.0), s["back_ok"].float())
        parts["scenery"] = parts["scenery"] + share * mean(miss(scene.d[:, 1:], s["surface"], 2.0), visible)
        if "colour" in net.parts:
            parts["colour"] = parts["colour"] + share * mean(smooth(display(scene.bg) - s["back_rgb"].float() / 255).mean(1, keepdim=True), shown)
        if "cover" in net.parts:
            rim = known * (s["dist"].float().abs() < 22)
            parts["cover"] = parts["cover"] + share * (mean(smooth(scene.alpha - truth), rim) + slope(scene.alpha - truth, rim, inner))
    scene, i, j = rounds[-1], rng.randrange(2), rng.randrange(4)
    f, b = render(scene, command[2 * i][None], flip(r["disk"], r["aug"]).cuda(), fill=True, parts=True)
    parts["rays"] = mean(smooth(f[0][:, 3:] - s["rays"][i].float()[:, None]), s["rays_ok"][i].float()[:, None])
    picture = display((f[0][:, :3] + (1 - f[0][:, 3:]) * b[0]).mean(0))[None]
    other = display(render(scene, command[j][None], random_disk(16, lens), fill=True))
    rim, optics = (s["dist"].float().abs() < 16).float(), 0.0
    for image, k in ((picture, 2 * i), (other, j)):
        e, w = image - s["target"][k : k + 1].float() / 255, 1 + 2 * rim + recover * s["recover"][k // 2][None, None].float()
        optics = optics + mean(smooth(e).mean(1, keepdim=True), w) + 0.25 * sum(mean(smooth(e - e.roll(1, a)).mean(1, keepdim=True), w) for a in (-1, -2))
    parts["optics"] = optics / 2
    return sum(weights[k] * v for k, v in parts.items()), {k: float(v) for k, v in parts.items()}


def take(r, v, box):
    s = sample(r, box)
    s["surface"], s["surface_ok"] = (crop(v[k], *box).contiguous().cuda() for k in ("surface", "surface_ok"))
    return s


def load_all(args):
    held = {p.stem for root in args.held_out for p in root.glob("*.pt")}
    out = []
    for p in sorted(args.cache.glob("*.pt")):
        if p.stem in held or not (args.views / p.name).exists():
            continue
        r, v = (torch.load(root / p.name, map_location="cpu", weights_only=False, mmap=True) for root in (args.cache, args.views))
        if len(close(v["true"], float(r["command"][0, 1]), 0.1, 1.4)) >= 3:
            out.append((r, v))
    return out, held


def main(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    data, held = load_all(args)
    start = time.monotonic()
    net = UpdateNet(parts=args.parts, rounds=args.rounds, neighbours=args.neighbours).cuda().to(memory_format=torch.channels_last).train()
    params = list(net.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, fused=True)
    rng, noise, lens = random.Random(args.seed), np.random.default_rng(args.seed + 1), np.random.default_rng(args.seed)
    moving = Moving(args) if args.moving else None
    root = args.out / args.name
    root.mkdir(parents=True)
    weights = dict(zip(("front", "back", "scenery", "colour", "cover", "rays", "optics"), args.weights))
    dump(root / "config.json", dict(name=args.name, parts=list(args.parts), rounds=args.rounds, neighbours=args.neighbours, weights=weights, steps=args.steps, seed=args.seed, lr=args.lr, size=args.size, batch=args.batch, flat=args.flat, moving=args.moving, rolling=args.rolling, scenes=len(data), held_out=len(held), params=sum(p.numel() for p in params)))
    print("scenes", len(data), "held out", len(held), flush=True)
    n, pad, log, recent = args.size, 20, (root / "loss.jsonl").open("x"), []
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 100) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        opt.zero_grad(set_to_none=True)
        for _ in range(args.batch):
            r, v = rng.choice(data)
            if rng.random() < 0.6 and len(r["edge"]):
                yy, xx = divmod(int(r["edge"][rng.randrange(len(r["edge"]))]), 512)
            else:
                yy, xx = rng.randrange(512), rng.randrange(512)
            box = (*[max(0, min(512 - n, c + rng.randrange(-n // 3, n // 3) - n // 2)) for c in (yy, xx)], n, rng.randrange(8))
            relief = rolling(n + 2 * MARGIN, noise, 0.6) if rng.random() < args.rolling else None
            views = draw_views(r, v, box, rng, noise, relief)
            shown = 0.0 if relief is None else crop(relief, MARGIN, MARGIN, n, 0)
            shown = shown if relief is None else crop(shown, 0, 0, 10**6, box[3])
            wrong = torch.cat([rolling(n, noise, 0.15), rolling(n, noise, 0.25)], 1) if rng.random() < args.rolling else 0.0
            total, info = losses(net, dict(r, aug=box[3]), v, take(r, v, box), views, rng, lens, weights, pad, flat=args.flat, relief=shown, wrong=wrong)
            (total / (args.batch + args.moving)).backward()
            recent.append(info)
        for _ in range(args.moving):
            total, info = moving.loss(net, weights)
            (total / (args.batch + args.moving)).backward()
            recent.append(info)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(0.005, 1.0 / step))
        if step in (1, 20) or step % 250 == 0:
            row = {k: round(float(np.mean([q[k] for q in recent if k in q])), 5) for k in sorted({k for q in recent for k in q})} | dict(step=step, seconds=round(time.monotonic() - start, 1))
            recent = []
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
        if step % 1000 == 0 or step == args.steps:
            state = {k: q.cpu() for k, q in zip([k for k, _ in net.named_parameters()], ema, strict=True)}
            torch.save(state | dict(parts=torch.tensor([p in args.parts for p in PARTS]), rounds=torch.tensor(args.rounds), neighbours=torch.tensor(args.neighbours), contradiction=torch.tensor(True), support=torch.tensor(args.support)), root / "ema.pt")
    dump(root / "complete.json", dict(seconds=time.monotonic() - start, peak_gib=torch.cuda.max_memory_allocated() / 2**30))


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "views", "out"):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--held-out", type=Path, nargs="+", required=True, help="Caches whose scenes stay out")
    c.add_argument("--name", required=True)
    c.add_argument("--parts", nargs="+", default=["front", "back"], choices=PARTS)
    c.add_argument("--neighbours", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--rounds", type=int, default=1, help="Two are a little better at rest and worse on moving subjects")
    c.add_argument("--weights", nargs=7, type=float, default=[0.3, 0.2, 0.2, 0.5, 1.0, 0.2, 100.0], help="front back scenery colour cover rays optics")
    c.add_argument("--flat", type=float, default=0.5, help="Share of samples that start from a flat subject, as in the video path")
    c.add_argument("--rolling", type=float, default=0.7, help="Share of samples with a smooth relief added to all depths. The scenery of these scenes is flat, that of real ones is not")
    c.add_argument("--moving", type=int, default=0, help="Composites of a moving subject added to every batch (update_motion)")
    c.add_argument("--proxy", type=Path, help="Training mattes, needed with --moving")
    c.add_argument("--query", type=Path, help="Query weights of the current scenes, needed with --moving")
    c.add_argument("--portable", type=Path, default=PORTABLE)
    c.add_argument("--support", type=float, default=1.0, help="Clear looks at the scenery that carry half the weight, stored for real clips. Not used in training")
    c.add_argument("--steps", type=int, default=5000)
    c.add_argument("--seed", type=int, default=1226)
    c.add_argument("--lr", type=float, default=6e-4)
    c.add_argument("--size", type=int, default=192)
    c.add_argument("--batch", type=int, default=4)
    c.set_defaults(halo=0.7, misalign=4.0, regauge=True, blur=32.0, thin=0.0, broken=0.35, slope=1.0, balanced=False)  # as contour_fit was trained last
    main(c.parse_args())
