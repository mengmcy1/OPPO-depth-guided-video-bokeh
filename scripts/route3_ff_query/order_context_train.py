"""Train order evidence by clip. Both RGB priors for an actor stay in the same split."""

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
import torch.nn.functional as F

from src.ff_order_context import HEIGHT, WIDTH, OrderContext
from src.ff_video_io import dump

from .motion_variants import PRIORS


class Clips:
    def __init__(self, root, n, device):
        self.ids = list(range(n)) + list(range(128, 144))
        m = len(self.ids)
        buffer = np.empty((m, 25, 16, HEIGHT, WIDTH), "uint8")
        anchors = np.empty((m, 2, 25), "f")

        def item(j):
            with np.load(root / f"training/path-{self.ids[j]:02}.npz") as z:
                for i, k in enumerate(("color", *PRIORS, "gt")):
                    buffer[j, :, 4 * i : 4 * (i + 1)] = z[k]
                anchors[j] = np.stack([z[k + "_focus"] for k in PRIORS])

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(item, range(m)))
        self.data = torch.as_tensor(buffer, device=device)
        self.anchors = torch.as_tensor(anchors, device=device)
        self.n = n

    def batch(self, rng, batch, t, device, *, fixed=None):
        if fixed is None:
            idx = rng.integers(0, self.n, batch)
            prior = rng.integers(2, size=batch)
            step = int(rng.integers(1, 24 // (t - 1) + 1))
            start = rng.integers(0, 25 - step * (t - 1), size=batch)
            timepoints = start[:, None] + np.arange(t) * step
        else:
            j, p = fixed
            idx = self.n + np.arange(j, j + batch)
            prior = np.full(batch, p)
            timepoints = np.arange(25)[None]
        indices, pr, ti = [torch.as_tensor(x, device=device) for x in (idx, prior, timepoints)]
        block = self.data[indices[:, None], ti]
        a = self.anchors[indices[:, None], pr[:, None], ti]
        if fixed is None:
            if rng.random() < 0.5:
                block = block.flip(-1)
            if rng.random() < 0.5:
                block = block.flip(-2)
            if rng.random() < 0.5:
                block, a = block.flip(1), a.flip(1)
        color, v, d, gt = block.split(4, 2)
        guide = torch.where(pr[:, None, None, None, None] == 0, v, d)
        x = torch.cat((color, guide), 2)
        if fixed is None:
            # Remove access to memorized paint hues and exact edge strength.
            if rng.random() < 0.5:
                x[:, :, :3] = x[:, :, rng.permutation(3).tolist()]
            if rng.random() < 0.5:
                x[:, :, :3] = (
                    (x[:, :, :3].float() * rng.uniform(0.76, 1.17) + rng.uniform(-14, 14))
                    .round()
                    .clamp(0, 255)
                    .byte()
                )
        return x, a, gt.float() / 255


def objective(y, label):
    occ, order, dn, dm = y.split(1, 2)
    n, m, d, e = label.split(1, 2)
    d, e = d * 1.6, e
    total = n + m
    visible = total.clamp(0, 1)
    correct = n / total.clamp_min(0.001)
    border = F.max_pool2d(visible.flatten(0, 1), 5, 1, 2).reshape_as(n)
    valid = total * (d + e > 0.03)
    avg = lambda val, w: (val * w).sum() / w.sum().clamp_min(1.0)
    bce = lambda logit, t: F.binary_cross_entropy_with_logits(logit, t, reduction="none")
    area = avg(bce(occ, visible), 0.22 + 0.7 * visible + 0.3 * border)
    role = avg(bce(order, correct), valid)
    distance = (
        avg((dn - d).abs() * n + (dm - e).abs() * m, torch.ones_like(n))
        * n.numel()
        / total.sum().clamp_min(1)
    )
    return 0.65 * area + role + 1.15 * distance, dict(occupancy=area, order=role, gap=distance)


@torch.inference_mode()
def evaluate(net, data, device):
    scores = {}
    for p, key in enumerate(PRIORS):
        out = []
        for j in range(0, 16, 2):
            x, anchor, label = data.batch(None, 2, 25, device, fixed=(j, p))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = net(x, anchor)
            n, m, d, e = label.split(1, 2)
            d = d * 1.6
            core = (d + e > 0.03).float()
            v, w = n * core, m * core
            occ, side, dn, dm = y.split(1, 2)
            p0 = (x[:, :, 4:5].float() / 255.0 - anchor[..., None, None, None]) > 0
            pred = side > 0
            gap = torch.where(pred, dn, -dm)
            rows = [
                v,
                w,
                pred * v,
                (~pred) * w,
                p0 * v,
                (~p0) * w,
                (gap - d).abs() * v + (gap + e).abs() * w,
                (dn - d).abs() * v + (dm - e).abs() * w,
                ((occ > 0) * (v + w)),
                (occ > 0) * (1.0 - (n + m).clamp(0, 1)),
            ]
            out.append(torch.stack([z.sum() for z in rows]))
        a, b, c, h, lo, hi, joint, exact, tp, fp = torch.stack(out).sum(0).cpu().tolist()
        scores[key] = dict(
            front=c / a,
            back=h / b,
            role=(c + h) / (a + b),
            guide=(lo + hi) / (a + b),
            gap=joint / (a + b),
            given_role=exact / (a + b),
            recall=tp / (a + b),
            precision=tp / max(tp + fp, 1),
        )
    return scores


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    if not 1 <= args.n <= 128:
        raise ValueError("Choose a disjoint training split")
    dest = args.out / "weights" / args.name
    dest.mkdir(exist_ok=False, parents=True)
    net = OrderContext(not args.single).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    dump(
        dest / "config.json",
        dict(
            **{k: v for k, v in vars(args).items() if k != "out"},
            params=sum(p.numel() for p in net.parameters()),
            grid=[WIDTH, HEIGHT],
        ),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=True)
    start = time.monotonic()
    clips = Clips(args.out, args.n, device)
    print("loaded", round(time.monotonic() - start, 2), flush=True)
    with (dest / "metrics.jsonl").open("x") as log:
        accum = {}
        seen = 0
        for i in range(1, args.steps + 1):
            x, a, l = clips.batch(rng, args.batch, args.frames, device)
            opt.param_groups[0]["lr"] = (
                args.lr
                * min(1.0, i / min(80, args.steps / 8))
                * (0.55 + 0.45 * math.cos(math.pi * i / args.steps))
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = net(x, a)
            value, terms = objective(y, l)
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), [p.detach() for p in net.parameters()], max(0.02, 2.0 / (i + 1))
                )
            seen += 1
            for k, x in dict(**terms, loss=value, norm=norm).items():
                accum[k] = accum.get(k, 0) + x.detach()
            if i in (1, 20, args.steps) or i % 100 == 0:
                rec = dict(step=i, train={k: float(v / seen) for k, v in accum.items()})
                if i == args.steps or i % args.interval == 0:
                    rec["probe"] = evaluate(ema, clips, device)
                    destfile = "ema.pt" if i == args.steps else f"ema-{i:05}.pt"
                    torch.save(ema.state_dict(), dest / destfile)
                rec.update(
                    seconds=round(time.monotonic() - start, 2),
                    mib=round(torch.cuda.max_memory_allocated() / 2**20),
                )
                print(json.dumps(rec, allow_nan=False), file=log, flush=True)
                print(
                    i,
                    rec["seconds"],
                    round(rec["train"]["order"], 4),
                    round(rec["train"]["gap"], 4),
                    rec["mib"],
                    [round(v["role"], 3) for v in rec.get("probe", {}).values()],
                    flush=True,
                )
                seen = 0
                accum = {}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--n", type=int, default=128)
    cli.add_argument("--frames", type=int, choices=[7, 9, 13, 25], default=13)
    cli.add_argument("--batch", type=int, default=3)
    cli.add_argument("--seed", type=int, default=122310)
    cli.add_argument("--lr", type=float, default=0.00065)
    cli.add_argument("--steps", type=int, default=3000)
    cli.add_argument("--interval", type=int, default=1000)
    cli.add_argument("--single", action="store_true")
    run(cli.parse_args())
