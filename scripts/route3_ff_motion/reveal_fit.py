"""Learn observed-background corrections from the original training identities.

Create displaced neighbouring exposures only from the training crops. Perturb
misalignment, mask error and brightness. The deployed head receives measured
RGB and confidence, never a clean plate or a ground-truth motion vector.
"""

import math
import random
import time
from copy import deepcopy

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from torch.nn import functional as F

from route3_ff_motion.plate_fit import BATCH, PLATES, WIDTH, disk, minibatch, transfers
from route3_ff_motion.render import restore
from route3_ff_motion.reveal import HOME
from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_defocus import smooth
from src.ff_reveal import RevealHead
from src.ff_shutter import ShutterPlate, feasible, layer_change

SEED = 171263
STEPS = 3200


def simulate(raw, d, a, b, gen):
    """A second exposure after motion compensation, with residual alignment error."""
    n, _, h, w = raw.shape

    def rand(c=1):
        return torch.rand((n, c, 1, 1), device=raw.device, generator=gen)

    yy, xx = torch.meshgrid(
        torch.arange(h, device=raw.device), torch.arange(w, device=raw.device), indexing="ij"
    )
    centers = torch.stack([xx, yy], 0).float() + 0.5
    scale = raw.new_tensor([2 / w, 2 / h])[None, :, None, None]

    def shift(x, v):
        grid = ((centers - v) * scale - 1).permute(0, 2, 3, 1)
        return F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    # Shift exposed premultiplied foreground and mask relative to the
    # background. Random direction decorrelates aperture and shutter.
    offset = (2 * rand(2) - 1) * 32.0
    plate, fg = feasible(srgb_to_linear(raw), srgb_to_linear(b), a)
    mix = shift(torch.cat([a, fg, d], 1), offset)
    shift_back = (2 * rand(2) - 1) * (0.25 + 4 * rand().pow(4))
    shift_back = torch.where(rand() < 0.32, 0.0, shift_back)
    bg = shift(plate, shift_back)
    comp = linear_to_srgb((mix[:, 1:4] + (1.0 - mix[:, :1]) * bg).clamp(0, 1))
    src_dist = mix[:, 4:5] + (rand() - 0.5) * 5
    obs = (
        comp
        + (rand(3) - 0.5) * 0.05
        + torch.randn(comp.shape, device=raw.device, generator=gen) * (0.012 * rand())
    )
    # Some donors are texture lookalikes, mask failures or poorly registered.
    obs = torch.where(rand() < 0.08, obs.roll(1, 0), obs)
    eligible = smooth((-src_dist - 4.0) / 5.0) * smooth((d - src_dist - 2.0) / 6.0)
    quality = torch.where(rand() < 0.4, 1.0, 0.25 + 0.75 * rand())
    return obs.clamp(0, 1), eligible * quality


def objective(raw, d, a, valid, ref, b, pred, k, confidence):
    alpha, bg, _ = pred
    roi = (..., slice(17, -17), slice(17, -17))
    weight = valid * (0.08 + smooth((15.0 - d.abs()) / 10)) * confidence
    linear = layer_change(srgb_to_linear(raw), bg, alpha, disk(bg, k))
    err = linear_to_srgb(linear.clamp(0, 1)) - ref

    def penalty(x):
        return (x.square() + 1e-6).sqrt() + x.square()

    color = penalty(err)
    coverage = 0.18 * penalty(alpha - a)
    layer = 0.15 * (1 - 0.65 * a) * penalty(linear_to_srgb(bg) - b)
    gradient = sum(penalty(err - err.roll(1, dim)) for dim in (2, 3))
    loss = color + coverage + layer + 0.24 * gradient
    return (loss[roi] * weight[roi]).mean() / weight[roi].mean().clamp_min(0.03)


def train():
    dest = HOME / "fit"
    dest.mkdir()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    prior = restore(ShutterPlate(), PLATES / "fit/net.pt").requires_grad_(False)
    net = RevealHead().to("cuda", memory_format=torch.channels_last)
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065, fused=True)
    examples, radii = [], []
    for file in sorted((PLATES / "train").glob("????.npz")):
        with np.load(file) as x:
            examples.append(torch.from_numpy(x["images"]).cuda())
            radii.append(torch.from_numpy(x["radii"]).long().cuda())
    crops = torch.cat(examples)
    rad = torch.cat(radii)
    del examples, radii
    assert crops.shape == (5736, WIDTH, WIDTH, 12)
    kernels = transfers(WIDTH).cuda()
    history = []
    start = time.monotonic()
    for step in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = (
            0.00065 * min(1.0, step / 100) * (0.54 + 0.46 * math.cos(math.pi * step / STEPS))
        )
        raw, d, a, valid, ref, b, k = minibatch(crops, rad, gen)
        obs, conf = simulate(raw, d, a, b, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base = prior(raw, d)
            pred = net(raw, d, base, obs, conf)
        loss = objective(raw, d, a, valid, ref, b, pred, kernels[k], conf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.015, 1 / step))
        if step == 1 or step % 200 == 0:
            history.append([step, float(loss.detach())])
            print(step, history[-1][-1], round(time.monotonic() - start, 1), flush=True)
    torch.save(ema.state_dict(), dest / "net.pt")
    put(
        dest / "fit.json",
        {
            "steps": STEPS,
            "batch": BATCH,
            "seed": SEED,
            "history": history,
            "seconds": time.monotonic() - start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "params": sum(p.numel() for p in net.parameters()),
        },
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train()
