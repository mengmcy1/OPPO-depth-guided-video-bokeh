"""Train the aperture-independent shutter head using the fixed input split only.

The training lens is a differentiable discrete disk on a plane, applied
with circular FFT convolution. Only central pixels at least 16 pixels
from the border enter the loss. Deployment may use a 3D Gaussian layer.
"""

import math
import random
import time
from copy import deepcopy

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.data import WIDTH
from route3_ff_motion.plate_data import PLATES
from route3_ff_motion.scene import SEED, disk_kernel
from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_defocus import smooth
from src.ff_shutter import ShutterPlate, layer_change

STEPS = 5600
BATCH = 20
RADII = (3, 5, 8, 12, 16)


def transfers(n):
    # The antialiased disk is spatially symmetric.
    bank = np.zeros((max(RADII) + 1, n, n), "f")
    for radius in RADII:
        arr = disk_kernel(radius)
        m = len(arr) // 2
        pad = np.zeros_like(bank[0])
        pad[: len(arr), : len(arr)] = arr
        bank[radius] = np.roll(pad, (-m, -m), axis=(0, 1))
    return torch.fft.rfft2(torch.from_numpy(bank)).real.unsqueeze(1)


def disk(plate, weights):
    return torch.fft.irfft2(torch.fft.rfft2(plate) * weights, s=plate.shape[-2:])


def minibatch(pixels, radii, gen):
    idx = torch.randint(len(pixels), (BATCH,), device="cuda", generator=gen)
    data = pixels[idx].permute(0, 3, 1, 2).float()
    if random.random() < 0.5:
        data = data.flip(2)
    if random.random() < 0.5:
        data = data.flip(3)
    if random.random() < 0.5:
        data = data.transpose(2, 3)
    d = data[:, 9:10] / 6 - 20
    alpha = data[:, 10:11] / 255
    valid = data[:, 11:12] / 255
    gain = 0.85 + 0.3 * torch.rand(BATCH, 1, 1, 1, device="cuda", generator=gen)
    colors = (data[:, :9] * (gain / 255)).clamp(0, 1)
    col, ref, bg = colors.chunk(3, 1)
    if random.random() < 0.5:
        sigma = 0.01 * torch.rand(BATCH, 1, 1, 1, device="cuda", generator=gen)
        noise = torch.randn(col.shape, device="cuda", generator=gen)
        col = (col + noise * sigma).clamp(0, 1)
    return col, d, alpha, valid, ref, bg, radii[idx]


def objective(raw, d, a, valid, ref, bg, pred, transfer):
    alpha, plate, _ = pred
    weight = valid * (0.12 + smooth((15 - abs(d)) / 10))
    center = weight[..., 17:-17, 17:-17]

    def error(x):
        return (x.square() + 1.0e-6).sqrt() + x.square()

    lens = layer_change(srgb_to_linear(raw), plate, alpha, disk(plate, transfer))
    residual = linear_to_srgb(lens.clamp(0, 1)) - ref
    # The foreground occupancy at a partially covered sensor and the
    # unoccluded plate each have their own supervision. The direct
    # coverage loss rules out trading the full alpha against a dark plate.
    loss = error(residual)
    prior = 0.13 * error(alpha - a)
    background = 0.23 * (0.2 + 0.8 * (1 - a)) * error(linear_to_srgb(plate) - bg)
    gradient = sum(error(residual - torch.roll(residual, 1, axis)) for axis in (2, 3))
    terms = loss + prior + background + 0.25 * gradient
    return (terms[..., 17:-17, 17:-17] * center).mean() / center.mean().clamp_min(0.01)


def train():
    path = PLATES / "fit"
    path.mkdir()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    model = ShutterPlate().to("cuda", memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=1.0e-4, fused=True)
    data = []
    ks = []
    for file in sorted((PLATES / "train").glob("????.npz")):
        with np.load(file) as x:
            data.append(torch.from_numpy(x["images"]).cuda())
            ks.append(torch.from_numpy(x["radii"]).long().cuda())
    x, k = torch.cat(data), torch.cat(ks)
    del data, ks
    assert x.shape == (5736, WIDTH, WIDTH, 12)
    assert set(k.tolist()) == set(RADII)
    kernels = transfers(WIDTH).cuda()
    start = time.monotonic()
    history = []
    for i in range(1, STEPS + 1):
        lr = 6.0e-4 * min(1, i / 100) * (0.54 + 0.46 * math.cos(math.pi * i / STEPS))
        opt.param_groups[0]["lr"] = lr
        raw, d, a, valid, ref, bg, rad = minibatch(x, k, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(raw, d)
        loss = objective(raw, d, a, valid, ref, bg, pred, kernels[rad])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.015, 1 / i))
        if i % 200 == 0 or i == 1:
            history.append([i, float(loss.detach())])
            print("shutter", i, round(float(loss.detach()), 6), round(time.monotonic() - start, 2), flush=True)
    torch.save(ema.state_dict(), path / "net.pt")
    put(
        path / "fit.json",
        {
            "seconds": time.monotonic() - start,
            "seed": SEED,
            "steps": STEPS,
            "batch": BATCH,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "history": history,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train()
