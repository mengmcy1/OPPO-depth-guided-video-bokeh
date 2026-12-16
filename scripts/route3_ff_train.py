"""Train a focus-independent pair of surfaces on the registered training subset."""

import argparse
import copy
import json
from time import monotonic

import cv2
import numpy as np
import torch
from route3_ff_data import FF, SEED, save_json, setup
from torch.utils.data import DataLoader, Dataset

from src.ff_bokeh import BokehLayers, supervision

CACHE = FF / "train-cache"
NAMES = ("total", "front_log", "rear_log", "membership", "gap", "relative_defocus", "back_color")


def augment(patch, rng):
    """Training-only exposure changes and a random unmodelled occluder.

    The original RGB-D is retained as the rear plane where the new wires
    cross it. Keep estimated depths unchanged, simulating missed foreground.
    No validation or development masks enter sampling.
    """
    a = patch.astype(np.float32, copy=True)
    if rng.random() < 0.30:
        size = a.shape[-1]
        y, x = np.mgrid[:size, :size].astype("f")
        angle = rng.choice([0.0, np.pi / 2, rng.uniform(0, np.pi)])
        d = x * np.cos(angle) + y * np.sin(angle)
        spacing = rng.uniform(7.0, 74.0)
        width = rng.uniform(0.6, min(5.0, spacing / 3))
        offset = rng.uniform(0.0, spacing)
        dist = np.abs((d + offset) % spacing - spacing / 2)
        alpha = np.clip(width / 2 + 0.5 - dist, 0, 1)
        if rng.random() < 0.5:
            dist = abs((x * np.sin(angle) - y * np.cos(angle)) % spacing - spacing / 2)
            alpha = np.maximum(alpha, np.clip(width / 2 + 0.5 - dist, 0, 1))
        ink = rng.uniform(0.04, 0.99, (3, 1, 1))
        mask = (alpha >= 0.5) & (a[19] > 0)
        d_front = np.exp(a[16][a[19] > 0]).min() * rng.uniform(0.43, 0.93) if mask.any() else 1.0
        a[17, mask] = a[16, mask]
        a[16, mask] = np.log(d_front)
        a[18, mask] = 1
        a[20, mask] = 1
        a[22:25, mask] = a[:3, mask]
        a[21] = np.maximum(a[21], cv2.dilate(mask.astype("uint8"), np.ones((9, 9), "uint8")))
        a[:3] = ((1 - alpha) * a[:3] ** 2 + alpha * ink**2) ** 0.5
    if rng.random() < 0.30:
        # Some depth hypotheses and compensated RGB differences are wrong
        # around fine structures. Withhold them as a group, not pixel-wise.
        a[3:5] = np.median(a[3:5], axis=(1, 2), keepdims=True)
        a[5:16] = 0
    if rng.random() < 0.5:
        gain = rng.uniform(0.75, 1.15, (3, 1, 1))
        for off in [0, 10, 13, 22]:
            a[off : off + 3] = np.clip(a[off : off + 3] * gain, -1, 1)
    return a


def palette(patch, rng):
    """Vary colour statistics, preserving structure and inter-view differences."""
    a = patch.astype(np.float32, copy=True)
    channels = rng.permutation(3)
    gain = rng.uniform(0.55, 1.25, (3, 1, 1))
    shift = rng.uniform(-0.24, 0.24, (3, 1, 1))
    for offset in (0, 22):
        a[offset : offset + 3] = np.clip(a[offset + channels] * gain + shift, 0.0, 1.0)
    for offset in (10, 13):
        a[offset : offset + 3] = a[offset + channels] * gain
    return a


class Patches(Dataset):
    def __init__(self, names, steps, side, augmented, recolor):
        self.recolor = recolor
        self.augmented = augmented
        self.count = steps
        self.files = [np.load(CACHE / (name + ".npy"), mmap_mode="r") for name in names]
        self.side = side
        self.edges = [np.flatnonzero(a[21, ::4, ::4]) for a in self.files]

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        rng = np.random.default_rng(i + SEED)
        j = int(rng.integers(len(self.files)))
        edge = self.edges[j]
        size = self.side
        if len(edge) and rng.random() < 0.65:
            center = np.array(divmod(int(rng.choice(edge)), 128)) * 4
            y, x = np.clip(center - rng.integers(size // 4, 3 * size // 4, 2), 0, 512 - size)
        else:
            y, x = rng.integers(0, 513 - size, 2)
        patch = self.files[j][:, y : y + size, x : x + size]
        if rng.random() < 0.5:
            patch = patch[:, :, ::-1]
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
        if self.recolor and rng.random() < 0.90:
            patch = palette(patch, rng)
        return torch.from_numpy(augment(patch, rng) if self.augmented else patch.copy())


@torch.no_grad()
def validation(model, names):
    rows = []
    for name in names:
        data = torch.tensor(np.load(CACHE / (name + ".npy")), device="cuda", dtype=torch.float32)[None]
        y = data[:, 16:]
        pred = model(data[:, :16].contiguous(memory_format=torch.channels_last))
        base = data[:, 3]
        z = y[:, 0]
        valid = y[:, 3] > 0
        edge = (y[:, 5] > 0) & valid
        occ = (y[:, 2] > 0) & valid
        detect = pred["prob"] > 0.5
        scores = {"intersection": (detect & occ).sum(), "union": ((detect | occ) & valid).sum()}
        for region, mask in (("full", valid), ("edge", edge), ("front", occ)):
            scores[region] = mask.sum()
            for key, lz in (("A", base), ("net", pred["front"].log())):
                scores[region + "_" + key] = (lz - z).abs()[mask].sum()
        rows.append({k: float(v) for k, v in scores.items()})
    sums = {k: sum(r[k] for r in rows) for k in rows[0]}
    return {
        **{
            r + "_" + k: sums[r + "_" + k] / max(1, sums[r])
            for r in ["full", "edge", "front"]
            for k in ["A", "net"]
        },
        "iou": sums["intersection"] / max(1, sums["union"]),
    }


def train(args):
    setup(8)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    dest = FF / args.name
    dest.mkdir(parents=True, exist_ok=False)
    split = json.loads((CACHE / "split.json").read_text())
    assert set(split["train"]).isdisjoint(split["validation"])
    assert all(s.startswith("training-") for s in split["train"] + split["validation"])
    ds = Patches(split["train"], args.steps * args.batch, args.side, args.augment, args.recolor)
    loader = DataLoader(ds, batch_size=args.batch, num_workers=4, pin_memory=True)
    net = BokehLayers().to(device="cuda", memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0015, total_steps=args.steps, pct_start=0.06)
    started = monotonic()
    history = []
    meters = torch.zeros(len(NAMES), device="cuda")
    config = dict(
        **vars(args),
        seed=SEED,
        parameters=sum(p.numel() for p in net.parameters()),
        train=len(split["train"]),
        validation=len(split["validation"]),
    )
    save_json(dest / "config.json", config)
    print(config, flush=True)
    for step, data in enumerate(loader, 1):
        data = data.cuda(non_blocking=True).float()
        x = data[:, :16].contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x)
        loss = supervision(pred, data[:, 16:])
        loss[0].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            meters += loss.detach()
            rate = max(0.015, 2 / (1 + step))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), rate)
            for b, v in zip(ema.buffers(), net.buffers(), strict=True):
                if b.is_floating_point():
                    b.lerp_(v, rate)
        if step % 100 == 0 or step == args.steps:
            row = dict(step=step, **dict(zip(NAMES, (meters / ((step - 1) % 100 + 1)).tolist(), strict=True)))
            meters.zero_()
            if step % 800 == 0 or step == args.steps:
                row["validation"] = validation(ema, split["validation"])
                torch.save({"ema": ema.state_dict(), "config": config, "step": step}, dest / f"step-{step}.pt")
            row["seconds"] = monotonic() - started
            history.append(row)
            print(json.dumps(row), flush=True)
            save_json(dest / "metrics.json", history)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recolor", action="store_true")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--side", type=int, default=160)
    p.add_argument("--name", default="layers-v1")
    train(p.parse_args())
