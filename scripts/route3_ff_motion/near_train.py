"""Train only an exposed foreground layer on generated interventions.

Use the original training partition without its pole condition. Random
object order, position, width, texture, defocus and matte perturbations
are generated on device. No validation controls enter the optimizer.
"""

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
from route3_ff_atb import put
from torch.nn import functional as F

from route3_ff_motion.data import DATA
from route3_ff_motion.stability import HOME
from src.aperture_renderer import aperture_disk, linear_to_srgb, srgb_to_linear
from src.ff_near import NearLayer, integrate_local, maximum, merge

DEST = HOME / "near"
SEED = 171227
BATCH = 20
STEPS = 3200


def load(split, device):
    root = DATA / split
    manifest = json.loads((root / "index.json").read_text())
    n = 0
    blocks = []
    for item in sorted(root.glob("[0-9][0-9][0-9][0-9].npz")):
        with np.load(item) as z:
            a = z["raw"]
            keep = [i for i in range(len(a)) if manifest[n + i]["kind"] != "occluder"]
            n += len(a)
            if not keep:
                continue

            def tensor(x, keep=keep):
                return torch.as_tensor(x[keep], device=device).float()

            v = torch.cat(
                [
                    tensor(a) / 255,
                    tensor(z["ref"]) / 255,
                    (tensor(z["distance"]) > 0).float()[..., None],
                    tensor(z["free"])[..., None],
                ],
                3,
            )
            blocks.append(v.half())
    assert n == len(manifest)
    x = torch.cat(blocks).permute(0, 3, 1, 2)
    assert len(x) == (2151 if split == "train" else 273)
    return x


def synth(x, rng, stepsize=BATCH, *, weak=False, negative=None, negative_rng=None, return_region=False):
    device = x.device
    n = stepsize

    def draw(k=1):
        return torch.rand((n, k, 1, 1), device=device, generator=rng)

    def choose():
        return x[torch.randint(len(x), (n,), device=device, generator=rng)].float()

    u = choose()
    top, left = 16, 16
    crop = u[:, :, top : top + 112, left : left + 112]
    raw, ref, mask, free = crop[:, :8].split((3, 3, 1, 1), 1)
    texture = choose()[:, :3, top : top + 112, left : left + 112].flip(2)
    y, x0 = torch.meshgrid(torch.arange(112, device=device), torch.arange(112, device=device), indexing="ij")
    x0, y = x0 - 55.5, y - 55.5
    theta = math.pi * draw()
    nx, ny = theta.cos(), theta.sin()
    tangent = y * nx - x0 * ny
    offset = (draw() - 0.5) * 60
    bend = (draw() - 0.5) * 9 * (draw() > 0.5)
    curve = bend * torch.sin(tangent / (draw() * 30 + 7) + 6.28 * draw())
    axis = x0 * nx + y * ny - offset + curve
    # Straight edges, curved strips, tapered supports and finite bars.
    width = 2 + draw() * 19 + tangent * (draw() - 0.5) * 0.15
    if weak:
        # Retain broad surfaces while oversampling sub-resolution strips.
        width = torch.where(draw() < 0.5, 0.8 * torch.exp(draw() * math.log(18 / 0.8)), width)
    gap = width - abs(axis)
    gap = torch.where(draw() < 0.22, -axis, gap)
    gap = torch.where(draw() < 0.25, torch.minimum(gap, 28 + draw() * 40 - tangent.abs()), gap)
    active = (draw() > 0.18).float()
    a = (gap / (0.8 + draw() * 2.3) + 0.5).clamp(0, 1) * active
    color = torch.lerp(0.03 + 0.94 * draw(3), texture, draw() * 0.65)
    color = (color * (1.0 + (draw() - 0.5) * axis / 36)).clip(0, 1)
    pm = a * srgb_to_linear(color)
    observed = linear_to_srgb(merge(pm, a, srgb_to_linear(raw))).clamp(0, 1)
    observed = (observed * 255).round() / 255.0
    cut = (gap + draw() * 6.0 - 3 > 0) & (active > 0) & (draw() > 0.08)
    tracked = mask * (~cut)
    radius = 2.0 + draw() * 13
    guidance = torch.sigmoid((gap + (draw() - 0.5) * 6) / (0.35 + draw() * 2.75)) * active
    if weak:
        # Independently drop depth contrast in a complete example or parts of
        # a surface. Preserve the RGB exposure and all randomized targets.
        mode = draw()
        attenuate = torch.where(mode < 0.20, 0.0, torch.where(mode < 0.60, 0.05 + 0.65 * draw(), 1.0))
        local = F.interpolate(
            torch.rand((n, 1, 4, 4), device=device, generator=rng),
            gap.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        guidance *= torch.where(mode < 0.6, attenuate, torch.where(mode < 0.8, local, 1.0))
    apparent = radius * torch.exp((draw() - 0.5) * 0.84)
    signed = torch.lerp(free, apparent, guidance)
    noise = (draw() - 0.5) * 0.9
    signed = ((signed + noise) * 8).round() / 8
    group = observed, tracked, signed, a, pm, raw, ref, radius
    if negative is None:
        return group
    if negative == "empty":
        clean, field = raw, free
    elif negative == "rear" and negative_rng is not None:
        from route3_ff_motion.near_pairs import rear_example

        clean, field = rear_example(raw, crop[:, 8:], a, pm, free, guidance, negative_rng)
    else:
        raise ValueError("Unknown negative or missing random generator")
    opposite = (clean, mask, ((field + noise) * 8).round() / 8)
    if return_region:
        # For scoring only. Fully exposed portions of the rear strip,
        # excluding panning backgrounds and foreground-mixed edges.
        if negative != "rear":
            raise ValueError("An exposed strip requires swapped order")
        return group, opposite, (a > 0.75) & (crop[:, 11:12] < 0.02) & (crop[:, 12:13] > 0)
    return group, opposite


def weighted(e, w):
    return (e * w).sum() / (e.shape[1] * w.sum() + 0.005)


def loss(pred, group, points, *, base_weight=0.08):
    observed, _, _, a, pm, raw, ref, radius = group
    outer = maximum(a, 21)
    strip = (outer + maximum(-a, 21)).clamp(0, 1)
    weights = base_weight + outer + 0.9 * strip
    estimate = integrate_local(torch.cat((pred.premultiplied, pred.opacity), 1), pred.radius, points)
    truth = integrate_local(torch.cat((pm, a), 1), radius, points)
    base = merge(truth[:, :3], truth[:, 3:], srgb_to_linear(ref))
    output = merge(estimate[:, :3], estimate[:, 3:], pred.behind)
    rendered = weighted(abs(linear_to_srgb(output) - linear_to_srgb(base)), weights)
    coverage = weighted(abs(pred.opacity - a), weights)
    bce = weighted(F.binary_cross_entropy_with_logits(pred.logits, a, reduction="none"), weights)
    appearance = weighted((pred.premultiplied - pm).abs(), weights)
    exposure = weighted((linear_to_srgb(pred.sharp) - raw).abs(), weights)
    plate = weighted((linear_to_srgb(pred.behind) - ref).abs(), weights)
    blur = weighted(abs(estimate - truth), weights)
    scale = weighted(abs(pred.radius - radius) / radius, strip + 0.15 * a)
    objective = (
        0.26 * coverage
        + 0.10 * bce
        + 0.12 * appearance
        + 0.15 * exposure
        + 0.30 * plate
        + 0.75 * rendered
        + 0.32 * blur
        + 0.04 * scale
    )
    return objective, torch.stack((coverage, appearance, scale, rendered)).detach()


def train(steps, trial=False, *, variant="original"):
    start = time.monotonic()
    if variant not in ("original", "weak", "free", "balanced", "empty", "rear"):
        raise ValueError(variant)
    paired = variant in ("empty", "rear")
    weighted_bg = variant == "balanced" or paired
    if weighted_bg:
        folder = HOME.parent / "route3-ff-balance-2026-12-17" / variant
    else:
        folder = DEST if variant == "original" else HOME.parent / "route3-ff-rack-2026-12-17" / variant
    base_weight = 1.0 if weighted_bg else 0.08
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / "net.pt"
    if not trial and (target.exists() or (folder / "fit.json").exists()):
        raise FileExistsError(target)
    torch.manual_seed(SEED)
    generator = torch.Generator("cuda").manual_seed(SEED + 1)
    data = load("train", "cuda")
    if paired:
        from route3_ff_motion.near_pairs import paired_data

        data = paired_data(data, DATA, "train")
        generator_neg = torch.Generator("cuda").manual_seed(SEED + 2)
    net = NearLayer(infer_missing=variant == "free" or weighted_bg).to(
        "cuda", memory_format=torch.channels_last
    )
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=4.0e-4, weight_decay=1.0e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-5)
    points = aperture_disk(12, 1.0, device="cuda", dtype=torch.float32)
    print("Loaded", list(data.shape), "seconds", round(time.monotonic() - start, 2), flush=True)
    history = []
    for i in range(1, steps + 1):
        if paired:
            group, negative = synth(data, generator, weak=True, negative=variant, negative_rng=generator_neg)
        else:
            group = synth(data, generator, weak=variant != "original")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(*group[:3])
        if i == 1:
            identity = merge(pred.premultiplied, pred.opacity, pred.sharp)
            torch.testing.assert_close(identity, srgb_to_linear(group[0]), atol=2e-6, rtol=0)
        l, parts = loss(pred, group, points, base_weight=base_weight)
        if paired:
            # The exact same classification coefficient as on the positive
            # exposure. Classify the paired pixels as not in front of the subject.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                absent = net(*negative)
            a = group[3]
            outer = maximum(a, 21)
            strip = (outer + maximum(-a, 21)).clamp(0, 1)
            penalty = weighted(F.softplus(absent.logits), base_weight + outer + 0.9 * strip)
            l = l + 0.10 * penalty
        opt.zero_grad(set_to_none=True)
        l.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.006, 1 / (i + 1)))
        if i in (1, 10, 50, steps) or i % 200 == 0:
            row = [i, round(time.monotonic() - start, 2), float(l), float(norm), *parts.tolist()]
            history.append(row)
            print(np.round(row, 5).tolist(), flush=True)
    if not trial:
        with target.open("xb") as f:
            torch.save(ema.state_dict(), f)
        put(
            folder / "fit.json",
            dict(
                seed=SEED,
                variant=variant,
                base_weight=base_weight,
                paired_negative=variant if paired else None,
                steps=steps,
                clips=len(data),
                batch=BATCH,
                parameters=sum(p.numel() for p in net.parameters()),
                seconds=time.monotonic() - start,
                max_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                training_columns=[
                    "step",
                    "s",
                    "total",
                    "grad_norm",
                    "coverage",
                    "appearance",
                    "relative_radius",
                    "rendered",
                ],
                history=history,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial", action="store_true")
    p.add_argument(
        "--variant", choices=("original", "weak", "free", "balanced", "empty", "rear"), default="original"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    train(3 if args.trial else STEPS, trial=args.trial, variant=args.variant)
