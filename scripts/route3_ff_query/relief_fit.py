"""Train the relief gate on the 265 B training scenes. The deployed scene stays frozen."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import display
from src.ff_query_inference import RADIUS, restore
from src.ff_query_surfaces import render
from src.ff_relief import ReliefNet, apply
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump

from .assets import PORTABLE
from .exposure import disk
from .relief_data import Masks, crop, crop_layers, extended, load
from .static_width import parser, setup
from . import data as queries


def smooth_l1(v):
    return torch.sqrt(v * v + 1e-4) - 0.01


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    names, _ = setup(args)
    queries.DEST = args.banks
    masks = Masks(args.masks)
    plate = restore(ShutterPlate(), args.portable / "plate.pt")
    query = restore(ExposureQuery(), args.query)
    start = time.monotonic()
    data, skipped = [], []
    with torch.inference_mode():
        for k in names[: args.limit]:
            try:
                s = load(k, masks, plate, query)
            except ValueError as err:
                skipped.append([k, str(err)])
                continue
            target, known = extended(s)
            y = torch.as_tensor(np.array(s.item.target), device="cuda").permute(2, 0, 1)
            data.append((s, target, known, y))
    # Tensors made under inference mode cannot enter autograd.
    data = [
        (type(s)(**{**s.__dict__, **{k: v.clone() for k, v in s.__dict__.items() if torch.is_tensor(v)},
                    "base": type(s.base)(*[getattr(s.base, k).clone() for k in ("fg", "bg", "alpha", "d", "gs", "use")])}),
         t.clone(), k.clone(), y.clone())
        for s, t, k, y in data
    ]
    print("scenes", len(data), "skipped", len(skipped), round(time.monotonic() - start, 1), flush=True)
    net = ReliefNet().cuda().to(memory_format=torch.channels_last).train()
    params = list(net.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, fused=True)
    rng, lens = random.Random(args.seed), np.random.default_rng(args.seed)
    root = args.out / "relief" / args.name
    root.mkdir(parents=True)
    cfg = dict(steps=args.steps, seed=args.seed, lr=args.lr, scenes=len(data), skipped=skipped, params=sum(p.numel() for p in params),
               query=str(args.query), optics=args.optics_weight, size=args.size, project=args.project)
    dump(root / "config.json", cfg)
    n, pad = args.size, 24
    log = (root / "loss.jsonl").open("x")
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        opt.zero_grad(set_to_none=True)
        total, info = 0.0, {}
        for b in range(args.batch_size):
            s, target, known, y = rng.choice(data)
            yy, xx = divmod(int(rng.choice(s.item.edge)), 512) if rng.random() < 0.6 and len(s.item.edge) else (rng.randrange(512), rng.randrange(512))
            box = (*[max(0, min(512 - n, c + rng.randrange(-n // 3, n // 3) - n // 2)) for c in (yy, xx)], n, rng.randrange(8))
            scene = crop_layers(s.base, *box)
            height, gate = net(scene, *[crop(v, *box) for v in (s.rgb, s.signed, s.dist)], RADIUS, s.scale)
            t, w = crop(target, *box), crop(known, *box).float()
            inner = (..., slice(pad, -pad), slice(pad, -pad))
            # Errors in pixels of blur radius. Bounded weight for very strong lenses.
            unit = min(s.span, 12.0)
            geometry = (smooth_l1((height - t) * unit) * w)[inner].sum() / w[inner].sum().clamp_min(200)
            loss = geometry
            if b == 0 and args.optics_weight:
                k = rng.randrange(4)
                out = display(render(apply(scene, height), s.command[k : k + 1], disk(16, lens), base_mode=args.project, chunk=16))
                ref = crop(y.reshape(4, 3, 512, 512)[k], *box).float() / 255
                focus = crop(s.dist, *box)[inner] > -12
                e = (smooth_l1(out[0] - ref).mean(0, keepdim=True)[None][inner] * focus).sum() / focus.sum().clamp_min(200)
                loss = loss + args.optics_weight * e * args.batch_size
                info["optics"] = float(e.detach())
            (loss / args.batch_size).backward()
            total += float(geometry.detach()) / args.batch_size
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(0.01, 1.0 / step))
        if step <= 2 or step % 250 == 0:
            info.update(step=step, geometry=total, gate=float(gate.detach().mean()), seconds=round(time.monotonic() - start, 1))
            log.write(json.dumps(info) + "\n")
            print(info, flush=True)
    torch.save(dict(zip([k for k, _ in net.named_parameters()], ema, strict=True)), root / "ema.pt")
    dump(root / "complete.json", dict(seconds=time.monotonic() - start, peak_gib=torch.cuda.max_memory_allocated() / 2**30))


if __name__ == "__main__":
    c = parser()
    c.add_argument("--portable", type=Path, default=PORTABLE)
    c.add_argument("--query", type=Path, required=True)
    c.add_argument("--masks", type=Path, required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--steps", type=int, default=3000)
    c.add_argument("--seed", type=int, default=1224)
    c.add_argument("--lr", type=float, default=6e-4)
    c.add_argument("--size", type=int, default=192)
    c.add_argument("--batch-size", type=int, default=4)
    c.add_argument("--limit", type=int)
    c.add_argument("--project", default="adaptive")
    c.add_argument("--optics-weight", type=float, default=4.0)
    run(c.parse_args())
