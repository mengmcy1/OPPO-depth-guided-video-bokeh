"""Learn a shared RGB blend from registered optical targets, without scene fitting."""

import argparse
import copy
import json
from time import monotonic

import numpy as np
import torch
from route3_ff_data import setup
from route3_ff_optical_cache import OUT, SPLIT
from route3_ovg_subpixel import save_json
from torch.utils.data import DataLoader, Dataset

from src.aperture_renderer import linear_to_srgb
from src.ff_radiance import RearGate, blend, coefficient

SEED = 2026121601


def files(part):
    paths = []
    for name in SPLIT[part]:
        directory = OUT / "optical" / name
        with (directory / "meta.json").open() as f:
            settings = json.load(f)
        paths.extend(directory / (s["id"] + ".npy") for s in settings if s["focus"] is not None)
    return paths


class Crops(Dataset):
    def __init__(self, count, side=112):
        self.paths = files("train")
        self.side = side
        self.count = count
        self.indices = []
        for file in self.paths:
            a = np.load(file, mmap_mode="r")
            # Sample high-disagreement sites more often. No labels used for sampling.
            diff = np.abs(a[:3, ::4, ::4].astype("f") - a[3:6, ::4, ::4]).mean(0)
            self.indices.append(np.flatnonzero(diff > 0.01))

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        rng = np.random.default_rng(SEED + i)
        j = int(rng.integers(len(self.paths)))
        a = np.load(self.paths[j], mmap_mode="r")
        points = self.indices[j]
        r = self.side
        if len(points) and rng.random() < 0.7:
            y, x = np.clip(
                np.array(divmod(int(rng.choice(points)), 128)) * 4 - rng.integers(12, r - 12, 2), 0, 512 - r
            )
        else:
            y, x = rng.integers(0, 513 - r, 2)
        tile = a[:, y : y + r, x : x + r]
        tile = np.rot90(tile, int(rng.integers(4)), (1, 2))
        if rng.random() < 0.5:
            tile = tile[:, :, ::-1]
        return torch.from_numpy(tile.copy())


def cost(rgb, target):
    return (linear_to_srgb(rgb) - linear_to_srgb(target)).square().mean(1, keepdim=True)


def objective(inputs, output, target):
    # Normalize per patch by the change a gate can make, not by scene brightness.
    def core(v):
        return v[:, :, 10:-10, 10:-10].mean((1, 2, 3))

    baseline = core(cost(inputs[:, 3:6], target))
    norm = core(cost(inputs[:, :3], inputs[:, 3:6])) + 1.0e-5
    return ((core(cost(output, target)) - baseline) / norm).mean()


@torch.inference_mode()
def held_out(model=None):
    summary = {}
    for file in files("validation"):
        arr = torch.as_tensor(np.load(file), device="cuda", dtype=torch.float32)[None]
        x, y = arr[:, :16], arr[:, 16:]
        a, b = cost(x[:, :3], y), cost(x[:, 3:6], y)
        losses = {"plate": a, "rear": b, "oracle_rgb_choice": torch.minimum(a, b)}
        if model is not None:
            pred, _gate = model(x)
            losses["learned"] = cost(pred, y)
        key = file.stem.split("-", 1)[1]
        sums = summary.setdefault(key, {"n": 0})
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v.mean())
        sums["n"] += 1
    return {
        key: {k: float(-10 * np.log10(v / row["n"])) if k != "n" else v for k, v in row.items()}
        for key, row in summary.items()
    }


def direct_loss(x, logits, truth):
    proportion = coefficient(x[:, :3], x[:, 3:6], truth)
    # A flat pair is uninformative. Weight by its display contrast without
    # letting large holes alone dominate the optimization.
    w = cost(x[:, :3], x[:, 3:6]).sqrt()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, proportion, reduction="none")
    vals = (loss * w)[:, :, 10:-10, 10:-10].sum((1, 2, 3))
    norm = w[:, :, 10:-10, 10:-10].sum((1, 2, 3)).clamp_min(1.0)
    return (vals / norm).mean()


def train(steps, direct):
    setup(6)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    dest = OUT / ("direct" if direct else "gate")
    dest.mkdir(exist_ok=False)
    begin = monotonic()
    batch = 12
    dataset = Crops(steps * batch)
    loader = DataLoader(dataset, batch_size=batch, num_workers=4, pin_memory=True)
    model = RearGate().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.0015, total_steps=steps, pct_start=0.07)
    config = {
        "direct": direct,
        "steps": steps,
        "batch": batch,
        "seed": SEED,
        "training_cases": len(dataset.paths),
        "validation_cases": len(files("validation")),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    save_json(dest / "config.json", config)
    loss_sum = 0.0
    history = []
    for step, packed in enumerate(loader, 1):
        packed = packed.cuda(non_blocking=True).float()
        x, y = packed[:, :16], packed[:, 16:]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.logits(x)
        loss = direct_loss(x, logits, y) if direct else objective(x, blend(x, logits.sigmoid()), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.02, 2 / (step + 1)))
            loss_sum = loss_sum + loss.detach()
        if step % 100 == 0 or step == steps:
            row = {"step": step, "loss": float(loss_sum) / ((step - 1) % 100 + 1)}
            loss_sum = 0.0
            if step == steps:
                torch.save({"ema": ema.state_dict(), "config": config}, dest / "weights.pt")
                row["optics"] = held_out(ema)
            row["elapsed"] = monotonic() - begin
            history.append(row)
            save_json(dest / "history.json", history)
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    if args.audit:
        setup(3)
        print(held_out())
    else:
        train(2000, args.direct)
