"""Train the front-membership correction on the B training scenes and refine every B mask.

Inputs are SAM's own masks, or labels damaged the way SAM fails: filled gaps,
thickened wires, lost thin parts. Labels never enter the network.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_alpha import distance
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_ownership import OwnershipNet, refine
from src.ff_query_inference import RADIUS, restore
from src.ff_video_io import dump
from src.ff_video_priors import lens_profile

from .relief_data import Masks


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def area(rng):
    """A smooth random region, so that one image holds damaged and clean parts."""
    n = cv2.resize(rng.standard_normal((9, 9)).astype("f"), (512, 512), interpolation=cv2.INTER_CUBIC)
    return n > rng.uniform(-0.8, 0.6)


def damaged(label, rng):
    m = label.astype("uint8")
    out = m.copy()
    if rng.random() < 0.6:
        a = area(rng)
        out[a] = np.maximum(out, cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc(int(rng.integers(3, 24)))))[a]
    if rng.random() < 0.5:
        a = area(rng)
        out[a] = np.minimum(out, cv2.morphologyEx(m, cv2.MORPH_OPEN, disc(int(rng.integers(1, 7)))))[a]
    if rng.random() < 0.6:
        a, r = area(rng), int(rng.integers(1, 3))
        out[a] = (cv2.dilate if rng.random() < 0.65 else cv2.erode)(out, disc(r))[a]
    if rng.random() < 0.3:
        out = cv2.warpAffine(out, np.float32([[1, 0, rng.integers(-1, 2)], [0, 1, rng.integers(-1, 2)]]), (512, 512))
    return out > 0


def load(args, k, mask):
    root = args.batch / "batch" / k
    x = np.asarray(np.load(root / "x.npy", mmap_mode="r")[:, :, :4])
    profile, near, _ = lens_profile(x[None, :, :, 3].copy(), mask[None])
    v = 0.8 * STRENGTH * (profile[0].astype("f") / 255 - float(near[0])) / RADIUS
    alpha = np.nan_to_num(np.load(root / "labels.npy", mmap_mode="r")[:, :, 0].astype("f"))
    return x[:, :, :3].copy(), v, alpha


def tensor(a):
    return torch.as_tensor(np.ascontiguousarray(a), device="cuda")


def scores(m, a):
    a = a > 0.5
    return float((m & a).sum() / max(1, (m | a).sum()))


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    sets = json.loads(args.split.read_text())
    raw = Masks(args.masks)
    start = time.monotonic()
    data, held, skipped = [], [], []
    for part, dest in (("train", data), ("validation", held)):
        for k in sets[part]:
            try:
                im, v, alpha = load(args, k, raw[k])
            except ValueError as err:
                skipped.append([k, str(err)])
                continue
            dest.append((k, tensor(im).permute(2, 0, 1), tensor(v)[None], tensor(alpha)[None], raw[k], alpha))
    print("scenes", len(data), len(held), "skipped", len(skipped), round(time.monotonic() - start, 1), flush=True)
    root = args.out / "ownership" / args.name
    root.mkdir(parents=True)
    if args.reuse:
        net = restore(OwnershipNet(), args.reuse)
    else:
        net = fit(args, data, skipped, root, start)
    export(args, net, sets, raw, data + held, root)


def export(args, net, sets, raw, scenes, root):
    names, bits, rows = raw.info["names"], [], {}
    seen = {r[0]: r for r in scenes}
    for k in names:
        m = raw[k]
        rows[k] = dict(raw.info["rows"][k])
        if k in seen:
            _, im, v, _, _, a = seen[k]
            free, new = [refine(net, im[None].float() / 255, v[None], tensor(distance(m))[None, None], guard=g, gaps=args.gaps)[0, 0].cpu().numpy() for g in (False, True)]
            rows[k].update(iou=scores(new, a), before=scores(m, a), free=scores(free, a), removed=float((m & ~new).mean()), added=float((new & ~m).mean()))
            m = new
        bits.append(np.packbits(m, axis=-1))
    np.save(root / "masks.npy", np.stack(bits))
    dump(root / "masks.json", dict(names=names, rows=rows))
    for part in ("train", "validation"):
        a = np.array([[rows[k]["before"], rows[k]["iou"]] for k in sets[part] if "before" in rows[k]])
        d = a[:, 1] - a[:, 0]
        print(part, len(a), "mean IoU %.3f -> %.3f" % tuple(a.mean(0)), "median %.3f -> %.3f" % tuple(np.median(a, 0)), "better", int((d > 0.005).sum()), "worse", int((d < -0.005).sum()), "worst change %.3f" % d.min(), "| without guard %.3f" % np.mean([rows[k]["free"] for k in sets[part] if "free" in rows[k]]), flush=True)
    for k in sets["validation"]:
        r = rows[k]
        if "before" in r and abs(r["iou"] - r["before"]) > 0.005:
            print("  ", k[9:12], "%.3f -> %.3f" % (r["before"], r["iou"]))


def fit(args, data, skipped, root, start):
    # Damage is drawn once per scene and variant. Crops and flips vary per step.
    rng = np.random.default_rng(args.seed)
    views = []
    for i, (_, _, _, alpha, mask, a) in enumerate(data):
        label = a > 0.5
        thick = cv2.morphologyEx(label.astype("uint8"), cv2.MORPH_OPEN, disc(6)) > 0
        options = [mask] + [damaged(label, rng) for _ in range(args.variants)]
        for n, m in enumerate(options):
            if not m.any() or m.all():
                continue
            d = distance(m)
            # A separate thick object that the user never selected is not an error.
            skip = thick & (d < -10)
            views.append((i, n, tensor(d).half()[None], tensor(~skip)[None], tensor(np.flatnonzero((m != label) & ~skip)), tensor(np.flatnonzero(np.abs(d) < 3))))
    print("views", len(views), round(time.monotonic() - start, 1), flush=True)
    chance = np.array([3.0 if v[1] == 0 else 1.0 for v in views])
    chance /= chance.sum()
    net = OwnershipNet().cuda().to(memory_format=torch.channels_last).train()
    params = list(net.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, fused=True)
    dump(root / "config.json", dict(steps=args.steps, seed=args.seed, lr=args.lr, scenes=len(data), views=len(views), skipped=skipped, params=sum(p.numel() for p in params)))
    n, log = args.size, (root / "loss.jsonl").open("x")
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        batch = []
        for q in rng.choice(len(views), args.batch_size, p=chance):
            i, _, d, w, wrong, edge = views[q]
            pick = wrong if len(wrong) and rng.random() < 0.5 else edge
            c = divmod(int(pick[int(rng.integers(len(pick)))]), 512) if len(pick) and rng.random() < 0.85 else rng.integers(0, 512, 2)
            y, x = [int(np.clip(int(u) - n // 2 + int(rng.integers(-n // 3, n // 3)), 0, 512 - n)) for u in c]
            t = torch.cat([data[i][1].float() / 255, data[i][2], data[i][3], d.float(), w.float()])[:, y : y + n, x : x + n]
            aug = int(rng.integers(8))
            t = t.flip(-1) if aug & 1 else t
            t = t.flip(-2) if aug & 2 else t
            batch.append(t.transpose(-1, -2) if aug & 4 else t)
        t = torch.stack(batch)
        rgb, v, alpha, d, w = t[:, :3], t[:, 3:4], t[:, 4:5], t[:, 5:6], t[:, 6:7]
        # Colour and gauge jitter. The gauge of a real clip is never exact.
        gain = torch.empty(len(t), 3, 1, 1, device="cuda").uniform_(0.8, 1.25)
        rgb = (rgb * gain).clamp(0, 1)
        v = v * torch.empty(len(t), 1, 1, 1, device="cuda").uniform_(0.7, 1.4) + torch.empty(len(t), 1, 1, 1, device="cuda").uniform_(-0.15, 0.15)
        # The prior also loses true parts of the subject, such as a tail. Let a
        # smooth region slide towards the backing while its label stays.
        lost = F.interpolate(torch.randn(len(t), 1, 5, 5, device="cuda"), (n, n), mode="bicubic", align_corners=False)
        lost = ((lost - 0.6) * 4).clamp(0, 1) * (torch.rand(len(t), 1, 1, 1, device="cuda") < args.lost) * alpha
        v = torch.lerp(v, v - 0.9, lost)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = net(rgb, v, d)
        w = w * (1 + 3 * ((d > 0).float() - alpha).abs())
        loss = (F.binary_cross_entropy_with_logits(logit.float(), alpha, reduction="none") * w).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(0.005, 1.0 / step))
        if step <= 2 or step % 500 == 0:
            row = dict(step=step, loss=float(loss.detach()), seconds=round(time.monotonic() - start, 1))
            log.write(json.dumps(row) + "\n")
            print(row, flush=True)
    state = dict(zip([k for k, _ in net.named_parameters()], ema, strict=True))
    torch.save(state, root / "ema.pt")
    net.load_state_dict(state)
    return net.eval()


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in ("batch", "split", "masks", "out"):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--gaps", action="store_true", help="Only open gaps enclosed by the subject")
    c.add_argument("--reuse", type=Path, help="Skip training and export masks with these weights")
    c.add_argument("--steps", type=int, default=3000)
    c.add_argument("--seed", type=int, default=1224)
    c.add_argument("--lr", type=float, default=1e-3)
    c.add_argument("--size", type=int, default=224)
    c.add_argument("--batch-size", type=int, default=8)
    c.add_argument("--lost", type=float, default=0.35, help="share of crops with a local depth failure")
    c.add_argument("--variants", type=int, default=4)
    run(c.parse_args())
