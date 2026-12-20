"""Train a frame-invariant witness decoder using two real apertures per exposure."""

import argparse
import hashlib
import json
import math
import random
import time

import cv2
import torch
from route3_ff_optics.data import dump, split
from route3_ff_optics.train import Data
from torch.nn import functional as F

from src.ff_optical_gs import display
from src.ff_quadrature import paired_seed
from src.ff_query_surfaces import Witness, render

from .data import DEST, initial, load_bank, load_base, targets


def penalty(x):
    return (x.square() + 1.0e-6).sqrt() - 0.001


def average(value, weight):
    return (value * weight).sum() / weight.sum().clamp_min(32.0)


def objective(candidate, source, base, plate, batch, ids, disk, opts):
    _x, y, t, commands, gauge = batch
    a, z, b, edge = y.unbind()
    image = render(
        candidate, commands[ids], disk, base_mode=opts["project"], obs_mode=opts["hidden"], chunk=32
    )
    diff = display(image) - t[ids]
    sl = (..., slice(20, -20), slice(20, -20))
    valid = (z > 0).float()
    area = (1 + 2 * edge) * valid

    def image_mean(value):
        return average(value.mean((0, 1))[sl], area[sl])

    terms = {}
    terms["optics"] = image_mean(penalty(diff) + diff.square() * 2)
    terms["grad"] = sum(image_mean(penalty(diff - diff.roll(1, i))) for i in (2, 3))
    need = (a > 0.98) & (b > 0) & (b < z * 0.97)
    hidden = need * (0.1 + 0.9 * edge)
    error = display(candidate.background()) - plate
    terms["hidden"] = average((error.abs() + error.square()).mean((0, 1))[sl], hidden[sl])
    choices = source[:, :, :3].float() / 255
    with torch.no_grad():
        palette = torch.cat([choices, display(base.bg)[:, None]], 1)
        # Teach reliabilities with a soft distribution over observation errors,
        # including the unguided single-frame solution.
        dist = (palette - plate[:, None]).square().mean(2).sqrt()
        p = F.softmax((-dist / 0.03).masked_fill(candidate.logits < -1000, -1e4), 1)
    ce = F.kl_div(F.log_softmax(candidate.logits, 1), p, reduction="none").sum(1)
    terms["match"] = average(ce[sl], hidden[sl])
    err = candidate.disparity[0, 0] * commands[0, 1] + gauge - b
    terms["depth"] = average(penalty(err)[sl], (hidden * candidate.opacity[0, 0].detach())[sl])
    terms["shape"] = (candidate.gs - base.gs[:, 6:]).square().mean()
    terms["opacity"] = candidate.opacity.mean()
    loss = (
        terms["optics"]
        + 0.15 * terms["grad"]
        + opts["retrieval"] * terms["hidden"]
        + opts["match"] * terms["match"]
        + opts["depth"] * terms["depth"]
        + 0.00012 * terms["shape"]
    )
    if opts["update"] and not opts.get("joint", False):
        prediction = candidate.base
        alpha = prediction.alpha[0, 0]
        d = prediction.d[0]
        err = (alpha * d[0] + (1 - alpha) * d[1]) * commands[0, 1] + gauge - z
        terms["surface"] = average(penalty(err)[sl], area[sl])
        terms["alpha"] = average(
            F.binary_cross_entropy(alpha.clamp(1e-6, 1 - 1e-6), a, reduction="none")[sl], area[sl]
        )
        loss = loss + 0.002 * terms["surface"] + 0.001 * terms["alpha"]
    return loss, terms


def train(args):
    opts = vars(args).copy()
    seed = args.seed
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)
    rng = random.Random(seed)
    start = time.monotonic()
    name = DEST / "weights" / args.name
    name.mkdir(parents=True)
    keys, hold = split()
    data = {s: Data(s) for s in keys}
    net = Witness(update=args.update, allow_far=args.allow_far, reducer=args.reducer).to(
        "cuda", memory_format=torch.channels_last
    )
    base = load_base(seed, args.base)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0001, fused=True)
    ema = {k: v.detach().clone() for k, v in net.named_parameters()}
    unit = torch.tensor(paired_seed(args.samples), dtype=torch.float, device="cuda")
    digest = hashlib.sha256()
    order = []
    opts.update(
        {
            "train": len(keys),
            "dev": len(hold),
            "params": sum(x.numel() for x in net.parameters()),
            "backbone": initial(seed, args.base),
        }
    )
    print(opts)
    dump(name / "config.json", opts)
    with (name / "steps.jsonl").open("x") as log:
        for i in range(1, args.steps + 1):
            if not order:
                order = keys.copy()
                rng.shuffle(order)
            key = order.pop()
            example = data[key]
            batch = example.get(rng, size=args.size)
            x = batch[0][:, :5]
            focus = rng.randrange(2)
            ids = [focus, 3 - focus]
            theta = rng.random() * math.pi
            digest.update((key + str(focus) + str(theta)).encode("ascii"))
            c, s = math.cos(theta), math.sin(theta)
            disk = unit @ unit.new_tensor([[c, -s], [s, c]])
            disk = torch.cat([disk, -disk])
            bank = load_bank(key, example.last_crop, x, args.input)
            gt = targets(key, example.last_crop, x)
            opt.param_groups[0]["lr"] = (
                args.lr * min(1, i / 80) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / args.steps)))
            )
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                background = base(x)
            pred = net(background, x, bank)
            loss, terms = objective(pred, bank, background, gt, batch, ids, disk, opts)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.3, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.values()), [v.detach() for v in net.parameters()], max(0.025, 1 / i)
                )
            if i in (1, 4, 25, args.steps) or i % 100 == 0:
                row = {k: round(float(v.detach()), 7) for k, v in dict(terms, loss=loss, norm=norm).items()}
                row.update({"seconds": round(time.monotonic() - start, 3), "i": i, "name": key})
                print(json.dumps(row), file=log, flush=True)
                print(i, row["seconds"], row["loss"], row["hidden"], row["opacity"], flush=True)
    torch.cuda.synchronize()
    torch.save({k: v.cpu() for k, v in ema.items()}, name / "ema.pt")
    dump(
        name / "time.json",
        {
            "seconds": time.monotonic() - start,
            "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
            "order": digest.hexdigest(),
        },
    )


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument(
        "--input",
        default="long",
        choices=["long", "short", "all", "legacy", "local", "direct", "full", "union"],
    )
    p.add_argument("--base", default="adaptive", choices=["adaptive", "push", "fixed"])
    p.add_argument("--project", default="adaptive", choices=["adaptive", "push", "fixed"])
    p.add_argument(
        "--hidden",
        default="adaptive",
        choices=["adaptive", "merged", "push", "fixed", "tied", "tangent", "push_param"],
    )
    p.add_argument("--lr", default=0.00055, type=float)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--update", action="store_true")
    p.add_argument("--reducer", choices=["uniform", "learned"], default="learned")
    p.add_argument("--allow-far", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--steps", type=int, default=2650)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--retrieval", type=float, default=0.025)
    p.add_argument("--match", type=float, default=0.0008)
    p.add_argument("--depth", type=float, default=0.0006)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
