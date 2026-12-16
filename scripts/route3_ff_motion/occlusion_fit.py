"""Train the background field from the fixed synthetic training split only."""

import math
import random
import time
from copy import deepcopy

import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.cache import RUN
from route3_ff_motion.occlusion import DEST, SEED
from route3_ff_motion.render import restore
from src.ff_rear import RearField, objective
from src.ff_shutter import ShutterPlate, background_radius

STEPS = 4600
BATCH = 20


@torch.no_grad()
def prepare():
    arrays = []
    frozen = restore(ShutterPlate(), RUN / "shutter/plates/fit/net.pt")
    for f in sorted((DEST / "inputs").glob("???.npy")):
        v = torch.from_numpy(np.load(f)).permute(0, 3, 1, 2).float().cuda()
        rgb = v[:, :3] / 255.0
        d = v[:, 3:4]
        q = v[:, 4:5]
        a, b, _ = frozen(rgb, d)
        pred = background_radius(q, d)
        pack = torch.cat((rgb, d, q, a, b, pred, v[:, 5:6], v[:, 6:9] / 255.0, v[:, 9:11]), 1)
        assert torch.isfinite(pack).all()
        arrays.append(pack.half())
    data = torch.cat(arrays)
    assert data.shape == (4302, 16, 144, 144)
    return data


def train():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    sampler = torch.Generator(device="cuda").manual_seed(SEED)
    start = time.monotonic()
    data = prepare()
    print("prepared", round(time.monotonic() - start, 2), flush=True)
    net = RearField().to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=1.0e-4, fused=True)
    ema = deepcopy(net).eval().requires_grad_(False)
    history = []
    ready = time.monotonic()
    for i in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = 0.0006 * min(i / 100.0, 1) * (0.54 + 0.46 * math.cos(math.pi * i / STEPS))
        idx = torch.randint(len(data), (BATCH,), device="cuda", generator=sampler)
        x = data[idx].float()
        if random.random() < 0.5:
            x = x.flip(2)
        if random.random() < 0.5:
            x = x.flip(3)
        if random.random() < 0.5:
            x = x.transpose(2, 3)
        rgb, d, q, a, b, r, target = x.split((3, 1, 1, 1, 3, 1, 6), 1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(rgb, d, q, a, b, r)
        loss = objective(pred, target, d)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.015, 1 / i))
        if i % 200 == 0 or i == 1:
            history.append([i, float(loss.detach())])
            print(i, round(history[-1][1], 5), round(time.monotonic() - ready, 2), flush=True)
    torch.save(ema.state_dict(), DEST / "rear.pt")
    put(
        DEST / "fit.json",
        {
            "fit_seconds": time.monotonic() - ready,
            "seconds": time.monotonic() - start,
            "n_parameters": sum(t.numel() for t in net.parameters()),
            "steps": STEPS,
            "batch": BATCH,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "seed": SEED,
            "history": history,
        },
    )


if __name__ == "__main__":
    if (DEST / "rear.pt").exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(2)
    train()
