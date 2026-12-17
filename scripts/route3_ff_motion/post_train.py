"""Matched near-surface response heads. Shared crop schedule, optics, loss and initialization."""

import argparse
import math
import time
from copy import deepcopy

import cv2
import torch
from route3_ff_atb import put
from torch.nn import functional as F

from route3_ff_motion.camera_report import tidy
from route3_ff_motion.post_data import SEED, analyze, prepare_data
from route3_ff_motion.post_factors import DEST
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_aperture_response import Response

CONDITIONS = {"spatial": False, "angular": True}
STEPS = 2400
BATCH = 24


def train(data, tag, angular, variant):
    folder = directory(variant) / tag
    folder.mkdir()
    torch.manual_seed(SEED)
    sampler = torch.Generator(device="cuda").manual_seed(SEED)
    net = Response(angular, normalize=variant != "original").to("cuda", memory_format=torch.channels_last)
    avg = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.0001, fused=True)
    history = []
    start = time.monotonic()
    for i in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = 6.0e-4 * min(i / 100, 1) * (0.54 + 0.46 * math.cos(math.pi * i / STEPS))
        patches = data[torch.randint(len(data), (BATCH,), device="cuda", generator=sampler)].float()
        if i & 1:
            patches = patches.flip(2)
        if i & 2:
            patches = patches.flip(3)
        if i & 4:
            patches = patches.transpose(2, 3)
        x, ref, edge = patches.split((20, 3, 1), 1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, logits, gate, candidates = net(
                x.contiguous(memory_format=torch.channels_last), training_scores=True
            )
        err = (y - ref)[:, :, 8:-8, 8:-8]
        weight = (gate * (1 + edge))[:, :, 8:-8, 8:-8]
        grad_x = err[:, :, :, 1:] - err[:, :, :, :-1]
        grad_y = err[:, :, 1:, :] - err[:, :, :-1, :]
        value = (err.square() + 1.0e-6).sqrt() + 5 * err.square()
        total = (value * weight).sum() + 0.1 * (
            (grad_x.abs() * weight[:, :, :, 1:]).sum() + (grad_y.abs() * weight[:, :, 1:, :]).sum()
        )
        loss = total / (3 * weight.sum() + 1)
        if variant == "supervised":
            # A soft distribution over reachable vertices gives a gradient
            # even when the image residual has saturated at one of them.
            with torch.no_grad():
                start_rgb = srgb_to_linear(candidates[0])
                errors = torch.cat(
                    [
                        (linear_to_srgb(torch.lerp(start_rgb, srgb_to_linear(v), gate)) - ref)
                        .abs()
                        .mean(1, keepdim=True)
                        for v in candidates
                    ],
                    1,
                )
                if not angular:
                    # Three identical base vertices get the same combined mass as one.
                    errors[:, 2:] += math.log(3.0) / 128.0
                target = (-128 * errors).softmax(1)
            costs = -(F.log_softmax(logits, dim=1) * target).sum(1, keepdim=True)
            loss = loss + 0.01 * (costs[:, :, 8:-8, 8:-8] * weight).sum() / (weight.sum() + 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), max(0.015, 1 / i))
        if i % 200 == 0 or i == 1:
            history.append([i, float(loss)])
            print(tag, i, round(float(loss), 6), round(time.monotonic() - start, 1), flush=True)
    elapsed = time.monotonic() - start
    torch.save(avg.state_dict(), folder / "net.pt")
    result = dict(
        steps=STEPS,
        batch=BATCH,
        seed=SEED,
        params=sum(w.numel() for w in avg.parameters()),
        history=history,
        seconds=elapsed,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        angular_evidence=angular,
        variant=variant,
    )
    put(folder / "fit.json", result)
    return avg


def directory(variant):
    return DEST if variant == "original" else DEST / variant


def networks(variant="original"):
    return {
        tag: restore(Response(angular, normalize=variant != "original"), directory(variant) / tag / "net.pt")
        for tag, angular in CONDITIONS.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variants", nargs="*", default=["original"])
    args = p.parse_args()
    assert all(k in ("original", "normalized", "supervised") for k in args.variants)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    t0 = time.monotonic()
    for variant in args.variants:
        directory(variant).mkdir(exist_ok=True)
    todo = [(v, k) for v in args.variants for k in CONDITIONS if not (directory(v) / k / "fit.json").exists()]
    if todo:
        data, train_rows = prepare_data("train")
        assert len(train_rows) == 1434
        if not (DEST / "train-inputs.json").exists():
            put(DEST / "train-inputs.json", tidy(train_rows))
        assert tidy(train_rows) == read(DEST / "train-inputs.json")
        for v, k in todo:
            print(v, flush=True)
            train(data, k, CONDITIONS[k], v)
        del data
        torch.cuda.empty_cache()
    dev, dev_rows = prepare_data("dev")
    train_rows = read(DEST / "train-inputs.json")
    for key in ("foreground", "background"):
        assert not {r[key] for r in dev_rows} & {r[key] for r in train_rows}
    assert len(dev_rows) == 364
    for variant in args.variants:
        if not (directory(variant) / "trained.json").exists():
            report(dev, dev_rows, variant, t0)


def report(dev, dev_rows, variant, t0):
    result, details = analyze(dev, dev_rows, networks(variant))
    prior = read(DEST / "dev-opportunity.json")
    for tag, areas in prior.items():
        for name, methods in areas.items():
            for k, value in methods.items():
                assert abs(value - result[tag][name][k]) < 1.0e-5
    put(directory(variant) / "trained-details.json", tidy(details))
    put(directory(variant) / "trained.json", tidy(dict(dev=result, seconds=time.monotonic() - t0)))


if __name__ == "__main__":
    main()
