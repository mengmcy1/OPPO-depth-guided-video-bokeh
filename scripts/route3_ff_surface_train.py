"""Paired optical supervision of a residual correction on frozen v3 surfaces."""

import argparse
import copy
import json
from time import monotonic

import numpy as np
import torch
from route3_ff_data import save_json, setup
from route3_ff_optical_cache import OUT, SPLIT
from torch.utils.data import DataLoader, Dataset

from src.ff_surface import SurfaceCorrection, pair_loss

SEED = 2026121602
LABELS = ("total", "front_log", "rear_log", "membership", "defocus", "same_surface_px", "membership_change")


class Pairs(Dataset):
    def __init__(self, partition, count):
        self.training = partition == "train"
        self.count = count
        self.dirs = [OUT / "pairs" / s for s in SPLIT[partition]]
        self.meta = [json.loads((p / "meta.json").read_text()) for p in self.dirs]

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        rng = np.random.default_rng(SEED + i)
        j = int(rng.integers(len(self.dirs))) if self.training else i // 2
        other = int(rng.integers(2)) if self.training else i % 2
        root = self.dirs[j]
        links = np.load(root / "links.npy")[other]
        info = self.meta[j]
        packed = np.stack([np.load(root / f"f{n:03d}.npy", mmap_mode="r") for n in (30, (26, 35)[other])])
        focus = np.array([info["focus"][1], info["focus"][other * 2]], "f")
        if self.training and rng.random() < 0.5:
            # Same flip for both views and for the row-major correspondence map.
            packed = packed[:, :, :, ::-1].copy()
            links = links[:, ::-1].copy()
            links = np.where(links < 0, -1, (links // 512) * 512 + 511 - links % 512)
        return torch.from_numpy(packed), torch.from_numpy(links), torch.from_numpy(focus), info["fx"]


def forward(net, batch, temporal):
    packed, links, focus, fx = batch
    packed = packed.cuda(non_blocking=True).float()
    features = packed[:, :20].contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.training):
        pred = net(features)
    return pair_loss(
        pred, packed[:, 20:], links.cuda(non_blocking=True), focus.cuda(non_blocking=True), fx, temporal
    )


@torch.no_grad()
def validation(model, temporal):
    values = []
    for batch in Pairs("validation", 2 * len(SPLIT["validation"])):
        values.append(forward(model, batch, temporal))
        if len(values) == 2 * len(SPLIT["validation"]):
            break
    return dict(zip(LABELS, torch.stack(values).mean(0).tolist(), strict=True))


def train(temporal):
    setup(8)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    name = "paired" if temporal else "focus"
    dest = OUT / name
    steps = 1500
    data = Pairs("train", steps)
    loader = DataLoader(data, batch_size=None, num_workers=3, pin_memory=True)
    dest.mkdir(exist_ok=False)
    model = SurfaceCorrection().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.0008, total_steps=steps, pct_start=0.08)
    config = {
        "temporal": temporal,
        "steps": steps,
        "seed": SEED,
        "parameters": sum(p.numel() for p in model.parameters()),
        "frames": [26, 30, 35],
        "training": len(data.dirs),
        "validation": len(SPLIT["validation"]),
    }
    save_json(dest / "config.json", config)
    started = monotonic()
    history = [{"step": 0, "holdout": validation(ema, temporal)}]
    print(history[0], flush=True)
    meters = 0.0
    for step, batch in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        values = forward(model, batch, temporal)
        values[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.02, 2 / (step + 1)))
            meters = meters + values.detach()
        if step % 100 == 0:
            row = dict(step=step, **dict(zip(LABELS, (meters / 100).tolist(), strict=True)))
            meters = 0.0
            if step == steps:
                torch.save({"ema": ema.state_dict(), "config": config}, dest / "weights.pt")
                row["holdout"] = validation(ema, temporal)
            row["elapsed"] = monotonic() - started
            history.append(row)
            save_json(dest / "history.json", history)
            print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--temporal", action="store_true")
    train(p.parse_args().temporal)
