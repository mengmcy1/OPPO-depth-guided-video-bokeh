"""Matched input-aperture estimators on independent A-train and A-dev identities."""

import math
import time
from copy import deepcopy

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put
from torch.nn import functional as F

from route3_ff_motion.camera_report import tidy
from route3_ff_motion.post_data import layers, reference, stream
from route3_ff_motion.render import restore
from src.aperture_renderer import linear_to_srgb
from src.ff_defocus import box
from src.ff_input_aperture import SIZE, InputAperture, distribution, variance

DEST = ROOT / "outputs/route3-ff-input-aperture-2026-12-17"
SEED = 171231
STEPS = 3200
BATCH = 32
ARMS = ("rgb", "guided")


@torch.no_grad()
def exposures(split):
    t0 = time.monotonic()
    sampler = np.random.default_rng(SEED)
    rgb, levels = [], []
    pending = []

    def add(rows):
        data, r = layers(rows)
        region = (data.shape[-1] - SIZE) // 2
        sl = np.s_[:, :, region:-region, region:-region]
        # Matched source photographs at different entrance pupil sizes.
        q = torch.as_tensor(np.stack([a["q"] for a in rows]), device="cuda")
        m = torch.as_tensor(np.stack([a["mask"] for a in rows]), device="cuda")
        aux = torch.stack([m, (q - 0.5) * 32], 1)
        if split == "train":
            ratios = [
                np.zeros(len(rows)),
                sampler.uniform(0.1, 1, len(rows)),
                sampler.uniform(0.1, 1, len(rows)),
            ]
        else:
            ratios = [np.asarray([a["ratio"] for a in rows])]
        for a in ratios:
            raw = reference(data, r, a, 96 if split == "train" else 192)
            x = (linear_to_srgb(raw.clamp(0, 1)) * 255).round() / 255.0
            rgb.append(torch.cat([x[sl], aux[sl]], 1).half())
            levels.extend(a.tolist())

    for row in stream(split, None):
        pending.append(row)
        if len(pending) == 16:
            add(pending)
            pending = []
            if len(levels) % 480 == 0:
                print(split, len(levels), round(time.monotonic() - t0, 2), flush=True)
    if pending:
        add(pending)
    samples = torch.cat(rgb)
    y = torch.tensor(levels, device="cuda")
    assert len(y) == len(samples) == (4302 if split == "train" else 364)
    print(split, samples.shape, round(time.monotonic() - t0, 2), flush=True)
    return samples, y


def fit(data, target, tag, *, perturbations=None):
    d = DEST / tag
    d.mkdir()
    torch.manual_seed(SEED)
    g = torch.Generator(device="cuda").manual_seed(SEED)
    aug = torch.Generator(device="cuda").manual_seed(SEED + 1)
    model = InputAperture(tag != "rgb").to("cuda", memory_format=torch.channels_last)
    trained = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.0001, fused=True)
    history = []
    t0 = time.monotonic()
    for step in range(1, STEPS + 1):
        idx = torch.randint(len(data), (BATCH,), generator=g, device="cuda")
        x = data[idx].float()
        y = target[idx]
        if perturbations is not None:
            # Same crop sequence and optimizer schedule as the clean control.
            variants = torch.randint(len(perturbations) + 2, (BATCH,), generator=aug, device="cuda")
            for choice, variant in enumerate(perturbations):
                x[:, :3] = torch.where(
                    (variants == choice)[:, None, None, None], variant[idx].float(), x[:, :3]
                )
        if step & 1:
            x = x.flip(3)
        if step & 2:
            x = x.flip(2)
        if step & 4:
            x = x.transpose(2, 3)

        def draw():
            return torch.rand((BATCH, 1, 1, 1), device="cuda", generator=g)

        rgb = x[:, :3]
        # Random camera softness, exposure and quantization independent of the target.
        softened = torch.lerp(rgb, box(rgb, 3), 0.2 * draw())
        image = (softened * (0.8 + 0.4 * draw())).clip(0, 1)
        noise = torch.randn(rgb.shape, device="cuda", generator=g) * (draw() * (1.5 / 255))
        x[:, :3] = ((image + noise).clamp(0, 1) * 255).round() / 255
        x[:, 4:] *= 0.7 + 0.6 * draw()
        opt.param_groups[0]["lr"] = 7e-4 * min(1, step / 100) * (0.54 + 0.46 * math.cos(math.pi * step / STEPS))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(x)
        loss = F.cross_entropy(prediction, distribution(y)) + 2 * F.mse_loss(variance(prediction), y.square())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(trained.parameters()), list(model.parameters()), max(0.015, 1 / step))
        if step % 400 == 0 or step == 1:
            history.append([step, float(loss)])
            print(tag, step, round(float(loss), 4), round(time.monotonic() - t0, 2), flush=True)
    seconds = time.monotonic() - t0
    torch.save(trained.state_dict(), d / "net.pt")
    put(
        d / "train.json",
        dict(
            tag=tag,
            seconds=seconds,
            parameters=sum(p.numel() for p in model.parameters()),
            seed=SEED,
            steps=STEPS,
            batch=BATCH,
            loss=history,
            augmented=perturbations is not None,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )


def models():
    return {k: restore(InputAperture(k == "guided"), DEST / k / "net.pt") for k in ARMS}


@torch.inference_mode()
def analyze(inputs, y):
    levels = y.cpu().numpy()
    output = {}
    for k, net in models().items():
        a = torch.cat([variance(net(v.float())) for v in inputs.split(48)]).cpu().numpy()
        result = {}
        for i, name in enumerate(["zero", "half", "strong", "no_bar"]):
            arr = a[i::4]
            truth = levels[i::4]
            err = np.sqrt(arr) - truth
            result[name] = dict(
                n=len(arr),
                truth=truth.mean(),
                median=np.sqrt(np.median(arr)),
                p10_p90=np.percentile(np.sqrt(arr), [10, 90]),
                mae=np.mean(abs(err)),
                variance_mae=abs(arr - truth**2).mean(),
                remaining=np.sqrt(1 - np.median(arr)),
            )
        output[k] = dict(summary=result, per_example=a)
        print(k, tidy(result), flush=True)
    put(DEST / "patches.json", tidy(output))


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    jobs = [k for k in ARMS if not (DEST / k / "train.json").exists()]
    if jobs:
        x, y = exposures("train")
        for key in jobs:
            fit(x, y, key)
        del x, y
    if not (DEST / "patches.json").exists():
        analyze(*exposures("dev"))


if __name__ == "__main__":
    main()
