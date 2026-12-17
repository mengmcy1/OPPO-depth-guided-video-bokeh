"""Train one residual or transport head on A-train crops. Fixed final EMA."""

import argparse
import math
import random
import time
from copy import deepcopy

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.data import DATA, records
from route3_ff_motion.scene import SEED
from src.ff_defocus import DefocusHead, objective, pack

STEPS = 3200
BATCH = 20


def minibatch(X, sampler):
    index = torch.randint(len(X), (BATCH,), device="cuda", generator=sampler)
    x = X[index].float()
    # Geometric and exposure augmentations shared by all radiance endpoints.
    if random.random() < 0.5:
        x = x.flip(2)
    if random.random() < 0.5:
        x = x.flip(3)
    if random.random() < 0.5:
        x = x.transpose(2, 3)
    gain = torch.rand((BATCH, 1, 1, 1), device="cuda", generator=sampler) * 0.4 + 0.8
    x[:, :15] = (x[:, :15] * gain).clamp(0, 1)
    return x[:, 3:].contiguous(memory_format=torch.channels_last), x[:, :3]


def training_tensor():
    items = []
    for data in records("train"):
        x = pack(data, "cuda")
        target = torch.as_tensor(data["ref"], device="cuda").permute(0, 3, 1, 2).float() / 255
        items.append(torch.cat((target, x), 1).half())
    values = torch.cat(items).contiguous(memory_format=torch.channels_last)
    assert len(values) == 4 * 717
    return values


def train(kind):
    folder = DATA / kind
    ema = fit(kind, folder)
    with torch.inference_mode():
        i = 0
        for data in records("dev"):
            y = ema(pack(data, "cuda"))
            assert torch.isfinite(y).all()
            for image in (y.permute(0, 2, 3, 1) * 255 + 0.5).byte().cpu().numpy():
                np.save(folder / f"{i:04d}.npy", image)
                i += 1
        assert i == 364


def fit(kind, folder, make_tensor=training_tensor):
    """Share initialization, optimization and stopping time across input ablations."""
    print("train", kind, flush=True)
    folder.mkdir()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    sampler = torch.Generator(device="cuda")
    sampler.manual_seed(SEED)
    net = DefocusHead(kind).to("cuda", memory_format=torch.channels_last)
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=7.0e-4, weight_decay=1.0e-4, fused=True)
    X = make_tensor()
    start = time.monotonic()
    history = []
    for i in range(1, STEPS + 1):
        lr = 6.0e-4 * min(1, i / 100) * (0.54 + 0.46 * math.cos(math.pi * i / STEPS))
        opt.param_groups[0]["lr"] = lr
        x, ref = minibatch(X, sampler)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(x)
        loss = objective(y, ref, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.015, 1 / i))
        if i % 200 == 0 or i == 1:
            history.append([i, float(loss)])
            print(kind, i, round(float(loss), 6), round(time.monotonic() - start, 2), flush=True)
    elapsed = time.monotonic() - start
    torch.save(ema.state_dict(), folder / "net.pt")
    put(
        folder / "fit.json",
        {
            "seconds": elapsed,
            "kind": kind,
            "seed": SEED,
            "steps": STEPS,
            "batch": BATCH,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "history": history,
            "parameters": sum(p.numel() for p in net.parameters()),
        },
    )
    del X
    torch.cuda.empty_cache()
    return ema


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["weights", "rgb"])
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    train(parser.parse_args().kind)
