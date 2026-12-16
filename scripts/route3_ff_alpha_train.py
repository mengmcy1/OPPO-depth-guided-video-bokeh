"""Train on the registered A training split only. No video-specific optimization."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_alpha_data import RUN, SEED
from route3_ff_atb import put
from torch.utils.data import DataLoader, Dataset

from src.ff_alpha import CoverageNet, features

SIDE = 112
COUNT = 10


def read_patches(pair):
    i, row = pair
    a = np.load(RUN / "guides/train" / row["name"])
    rng = np.random.default_rng(SEED + i)
    # An unrelated object is not a useful guide during supervised training.
    # On bad train clicks synthesize a deliberately imprecise guide instead.
    if row["iou"] < 0.6:
        guide = cv2.GaussianBlur(a[..., 4], (0, 0), 2.0)
        a[..., 3] = (guide > rng.integers(70, 186)).astype("uint8") * 255
    g = a[..., 3]
    points = np.argwhere(cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")) > 0)
    if len(points) == 0:
        raise ValueError(row["name"])
    patches = []
    for index in rng.integers(len(points), size=COUNT):
        y, x = points[index] + rng.integers(-16, 17, size=2)
        y, x = np.clip([y - SIDE // 2, x - SIDE // 2], 0, np.array(a.shape[:2]) - SIDE)
        patches.append(a[y : y + SIDE, x : x + SIDE])
    return np.stack(patches)


def motion_blur(image, length, angle):
    radius = int(np.ceil(length / 2))
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), "f")
    t = np.linspace(-length / 2, length / 2, int(length * 6) + 1)
    x, y = t * np.cos(angle) + radius, t * np.sin(angle) + radius
    u, v = x.astype(int), y.astype(int)
    for dx in (0, 1):
        for dy in (0, 1):
            w = (1 - np.abs(x - u - dx)) * (1 - np.abs(y - v - dy))
            np.add.at(kernel, ((v + dy).clip(0, 2 * radius), (u + dx).clip(0, 2 * radius)), w)
    return cv2.filter2D(image, -1, kernel / kernel.sum())


class Crops(Dataset):
    def __init__(self, n):
        self.n = n
        rows = json.loads((RUN / "guides/train/index.json").read_text())
        self.fallback = sum(r["iou"] < 0.6 for r in rows)
        with ThreadPoolExecutor(8) as pool:
            self.items = np.concatenate(list(pool.map(read_patches, enumerate(rows))))
        print("patches", self.items.shape, "fallback", self.fallback, flush=True)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        rng = np.random.default_rng(SEED + 1000 + index)
        a = self.items[rng.integers(len(self.items))]
        a = np.rot90(a, rng.integers(4))
        if rng.integers(2):
            a = a[:, ::-1]
        img = a[:, :, :3]
        y = a[:, :, 4].astype("f") / 255
        g = a[:, :, 3]
        if rng.random() < 0.4:
            length = rng.uniform(2, 15)
            angle = rng.uniform(0, np.pi)
            # Approximate an exposure with the same motion kernel for alpha and the observation.
            blurred = motion_blur(np.dstack((img.astype("f") / 255, y)), length, angle)
            y = blurred[..., 3].clip(0, 1)
            img = (blurred[..., :3] * 255 + 0.5).clip(0, 255).astype("uint8")
        if rng.random() < 0.55:
            dx, dy = rng.uniform(-3, 3, 2)
            g = cv2.warpAffine(
                g, np.float32([[1, 0, dx], [0, 1, dy]]), (SIDE, SIDE), borderMode=cv2.BORDER_REPLICATE
            )
            g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.5, 2.5))
        if rng.random() < 0.35:
            img = (
                (img.astype("f") * rng.uniform(0.72, 1.23) + rng.uniform(-12, 12)).clip(0, 255).astype("uint8")
            )
        x, _ = features(img, g > 127)
        return np.dstack((x, y)).astype(np.float32, copy=False)


def objective(y, target, d):
    band = d.abs() <= 10
    w = band.float() * (1 + 2 * ((target > 0.02) & (target < 0.98)).float()) + 0.04
    w = w[..., 6:-6, 6:-6]
    error = (y - target)[..., 6:-6, 6:-6]
    mag = ((error.abs() + 0.4 * error.square()) * w).sum()
    grad = (error.diff(dim=3).abs() * w[:, :, :, 1:]).sum() + (error.diff(dim=2).abs() * w[:, :, 1:, :]).sum()
    return (mag + 0.35 * grad) / w.sum()


def train(steps, batch):
    dest = RUN / "fit"
    dest.mkdir()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    started = time.monotonic()
    data = Crops(steps * batch)
    loader = DataLoader(data, batch_size=batch, num_workers=6, pin_memory=True, prefetch_factor=2)
    net = CoverageNet().to("cuda", memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=0.0015, total_steps=steps, pct_start=0.08, cycle_momentum=False
    )
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    log = []
    for i, example in enumerate(loader, 1):
        a = example.to("cuda", non_blocking=True).permute(0, 3, 1, 2)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = net(a[:, :16].contiguous(memory_format=torch.channels_last))
        loss = objective(prediction, a[:, 16:17], a[:, 12:13] * 12)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        schedule.step()
        log.append(loss.detach())
        if i in (1, 50) or i % 250 == 0 or i == steps:
            print(
                i,
                round(float(torch.stack(log[-100:]).mean()), 5),
                round(time.monotonic() - started, 2),
                flush=True,
            )
    torch.save(net.state_dict(), dest / "alpha.pt")
    np.save(dest / "loss.npy", torch.stack(log).cpu().numpy())
    put(
        dest / "fit.json",
        {
            "n": len(data.items) // COUNT,
            "patches": len(data.items),
            "replaced_train_guides": data.fallback,
            "steps": steps,
            "batch": batch,
            "seed": SEED,
            "parameters": sum(p.numel() for p in net.parameters()),
            "seconds": time.monotonic() - started,
            "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train(args.steps, args.batch)
