"""Paired narrow-aperture source and larger-aperture target, without a frame cache."""

import argparse
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from torch.nn import functional as F

from route3_ff_motion.camera_report import tidy
from route3_ff_motion.data import mosaic
from route3_ff_motion.post_factors import DEST, simulator
from route3_ff_motion.scene import (
    SIDE,
    background_patch,
    blocked,
    expose,
    manifest,
    prepare,
    shift,
)
from src.aperture_renderer import aperture_disk, linear_to_srgb, srgb_to_linear
from src.ff_alpha import distance
from src.ff_aperture_response import ApertureStats, features, support, unpack
from src.ff_motion import byte, srgb

SEED = 171230
SIZE = 112
GROUP = 16


def example(i, record, groups, split):
    layer, track, _, x, y = prepare(record, split)
    rng = np.random.default_rng(SEED + i + (10000 if split == "train" else 0))
    h = SIDE // 2

    def sample(near):
        idx = int(rng.integers(len(x)))
        cx, cy = np.clip([x[idx], y[idx]], h, np.array(track.shape[::-1]) - h)
        part = np.s_[cy - h : cy + h, cx - h : cx + h]
        mask = track[part].copy()
        obj = layer[part].copy()
        bgrow = groups[int(rng.integers(len(groups)))]
        backing = background_patch(bgrow, rng)
        theta = rng.uniform(-np.pi, np.pi)
        motion = rng.uniform(0, 16) * np.array([math.cos(theta), math.sin(theta)])
        _, _, subject = expose(obj, backing, motion, (0, 0), 0.0)
        v, u = np.indices(mask.shape, dtype="f") - h + 0.5
        angle = rng.uniform(-np.pi, np.pi)
        axis = u * math.cos(angle) + v * math.sin(angle) - rng.uniform(-22, 22)
        half = rng.uniform(3, 21)
        gap = half - abs(axis)
        a = np.clip(gap + 0.5, 0, 1) if near else np.zeros_like(axis)
        # One dark and one bright end are both possible. No source/label sharing across splits.
        albedo = rng.uniform(0.005, 0.65, size=(1, 1, 3)).astype("f")
        roughness = rng.uniform(0, 0.55)
        rgb = (1 - roughness) * albedo + roughness * backing[::-1]
        color = (rgb * (1 + 0.4 * np.sin(0.14 * axis))[..., None]).clip(0, 1)
        bar = np.dstack((a[..., None] * color, a))
        front, far = float(rng.uniform(2, 13)), float(rng.uniform(3, 13))
        width = rng.uniform(0.6, 4.5)

        def distort(arr):
            return cv2.GaussianBlur(shift(arr, rng.uniform(-2.5, 2.5, 2)), (0, 0), width)

        f = distort(subject[..., 3])
        b = distort(a)
        signed = (1 - b) * (f * rng.uniform(-2.5, 2.5) - (1 - f) * far) + b * front * rng.uniform(0.65, 1.2)
        disparity = ((np.round(signed * 10) * 0.1 + 16) / 32).astype("f")
        mask &= shift(a, rng.uniform(-2.5, 2.5, 2)) < 0.5
        edge = (abs(distance(a > 0.5)) <= 8) if near else np.zeros_like(a, bool)
        return dict(
            layer=np.dstack((subject, backing, bar)),
            q=disparity,
            mask=mask,
            edge=edge,
            meta=dict(
                foreground=record["asset_id"],
                background=bgrow["asset_id"],
                near=near,
                width=2 * half,
                radii=[front, far],
                velocity=motion.tolist(),
            ),
        )

    a = sample(True)
    b = sample(False if split == "dev" else bool(rng.random() < 0.75))
    if split == "dev":
        return [dict(a, ratio=r) for r in [0.0, 0.5, 0.85]] + [dict(b, ratio=0.5)]
    # Include a sharp and a partially defocused exposure, with separate crops.
    return [
        dict(a, ratio=0.0 if i % 2 else float(rng.uniform(0.12, 0.98))),
        dict(b, ratio=float(rng.uniform(0.12, 0.98)) if i % 2 else 0.0),
    ]


def stream(split, limit):
    fg, bg = manifest()
    n = len(fg[split]) if not limit else limit
    assert 0 < n <= len(fg[split])
    with ThreadPoolExecutor(6) as workers:
        queue = deque()
        for i, record in enumerate(fg[split][:n]):
            queue.append(workers.submit(example, i, record, bg[split], split))
            if len(queue) >= 12:
                yield from queue.popleft().result()
        while queue:
            yield from queue.popleft().result()


def layers(items):
    x = torch.as_tensor(np.stack([r["layer"] for r in items]), device="cuda", dtype=torch.float32)
    radii = x.new_tensor([r["meta"]["radii"] for r in items])
    return x.permute(0, 3, 1, 2).contiguous(), radii


def reference(data, radii, ratios, samples):
    """Equal-area antithetic disk, sampling the two exterior layers at the same pupil."""
    n, _, h, w = data.shape
    fg, bg, post = data.split([4, 3, 4], 1)
    y, x = torch.meshgrid(
        torch.arange(h, device=data.device), torch.arange(w, device=data.device), indexing="ij"
    )
    grid = torch.stack([x, y], -1).float()[None, None] + 0.5
    offsets = aperture_disk(samples, 1, device=data.device, dtype=torch.float32)
    r = radii * data.new_tensor(ratios).reshape(n, 1)
    scale = data.new_tensor([2 / w, 2 / h])
    total = torch.zeros_like(bg)

    def warp(img, radius, disk):
        coords = (grid + disk[None, :, None, None, :] * radius[:, None, None, None, None]) * scale - 1
        a = F.grid_sample(img, coords.reshape(n, -1, w, 2), align_corners=False, padding_mode="border")
        return a.unflatten(2, (len(disk), h))

    for part in offsets.split(8):
        first = warp(post, r[:, 0], part)
        last = warp(bg, -r[:, 1], part)
        scene = fg[:, :3, None] + (1 - fg[:, 3:, None]) * last
        total += (first[:, :3] + (1 - first[:, 3:]) * scene).sum(2)
    result = total / samples
    pinhole = post[:, :3] + (1 - post[:, 3:]) * (fg[:, :3] + (1 - fg[:, 3:]) * bg)
    return torch.where((r[:, 0] == 0)[:, None, None, None], pinhole, result)


def tile(x):
    n, c, h, w = x.shape
    assert n == 16 and h == w == SIDE
    return x.reshape(4, 4, c, h, w).permute(0, 3, 1, 4, 2).reshape(4 * h, 4 * w, c)


def center(x):
    h = (SIDE - SIZE) // 2
    return (
        x.unflatten(2, (4, SIDE))
        .unflatten(4, (4, SIDE))
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(GROUP, -1, SIDE, SIDE)[:, :, h:-h, h:-h]
        .contiguous()
    )


def simulate(model, items, split, *, check=False):
    data, r = layers(items)
    n = 192 if split == "dev" else 64
    raw = reference(data, r, [p["ratio"] for p in items], n)
    ref = reference(data, r, [1.0] * len(items), n)
    rgb = (linear_to_srgb(raw.clamp(0, 1)) * 255 + 0.5).byte()
    target = (linear_to_srgb(ref.clamp(0, 1)) * 255 + 0.5).byte().float() / 255
    bgr = tile(rgb).cpu().numpy()[:, :, ::-1].copy()
    q = mosaic([row["q"] for row in items])
    mask = mosaic([row["mask"] for row in items])
    capture = ApertureStats()
    opts = dict(samples=32, scheme="split", strength=32.0, keep_input=True, keep_float=True)
    output, x = model(bgr, None, None, mask, q, 0.5, inspect_rays=capture, **opts)
    feats = features(output, x, capture)
    if check:
        original, _ = model(bgr, None, None, mask, q, 0.5, **opts)
        torch.testing.assert_close(output["adaptive"], original["adaptive"], rtol=0, atol=0)
        assert capture.n == 32
        assert (target[0] == target[1]).all() and (target[1] == target[2]).all()
        a = items[0]["layer"]
        fg, bg, bar = np.split(a, [4, 7], -1)
        pinhole = bar[:, :, :3] + (1 - bar[:, :, 3:]) * (fg[:, :, :3] + (1 - fg[:, :, 3:]) * bg)
        delta = abs(byte(srgb(pinhole)).astype("f") - rgb[0].permute(1, 2, 0).cpu().numpy())
        assert delta.max() <= 1
        ro, k = r[0].tolist()
        truth = blocked(fg[:, :, :3], 1 - fg[:, :, 3:], bg, k, bar, ro, 384)
        error = abs(byte(srgb(truth)).astype("f") - target[0].permute(1, 2, 0).cpu().numpy() * 255)
        # Compare a single image to the center of the same tiled calculation.
        view = items[0]
        single, _ = model(bgr[:SIDE, :SIDE], None, None, view["mask"], view["q"], 0.5, **opts)
        h = (SIDE - SIZE) // 2 + 8
        diff = (
            single["adaptive"][:, :, h:-h, h:-h] - output["adaptive"][:, :, h : SIDE - h, h : SIDE - h]
        ).abs() * 255
        audit = dict(
            pinhole_worst=delta.max(),
            ref_192_384=[error.mean(), np.percentile(error, 99.9), error.max()],
            tiled_rgb=[diff.mean().item(), diff.max().item()],
            original_bit_exact=True,
        )
        print(tidy(audit), flush=True)
        assert error.mean() < 0.5 and diff.mean() < 0.1
        put(DEST / "optical-check.json", tidy(audit))
    z = (SIDE - SIZE) // 2
    edge = torch.as_tensor(np.stack([p["edge"] for p in items]), device="cuda")[:, None]
    return torch.cat((center(feats), target[:, :, z:-z, z:-z], edge[:, :, z:-z, z:-z]), 1)


@torch.no_grad()
def prepare_data(split, *, limit=None, check=False):
    time0 = time.monotonic()
    model = simulator(("adaptive",))
    records = []
    values = []
    group = []

    def add(batch):
        padded = batch + [batch[-1]] * (GROUP - len(batch))
        y = simulate(model, padded, split, check=check and not values)
        assert torch.isfinite(y).all()
        values.append(y[: len(batch)].half())
        records.extend([dict(row["meta"], ratio=row["ratio"]) for row in batch])
        if len(values) % 8 == 0 or len(values) == 1:
            print(split, len(records), round(time.monotonic() - time0, 2), flush=True)

    for row in stream(split, limit):
        group.append(row)
        if len(group) == GROUP:
            add(group)
            group = []
    if group:
        add(group)
    data = torch.cat(values).contiguous(memory_format=torch.channels_last)
    print(split, len(records), data.shape, "time", round(time.monotonic() - time0, 2), flush=True)
    return data, records


def score(z, estimates, mask):
    sq = torch.stack(
        [
            ((v - z).square().mean(1, keepdim=True) * mask)[:, :, 8:-8, 8:-8].sum((1, 2, 3))
            for v in estimates.values()
        ],
        1,
    )
    return torch.cat((mask[:, :, 8:-8, 8:-8].sum((1, 2, 3))[:, None], sq), 1).double().cpu().numpy()


@torch.inference_mode()
def analyze(data, metadata, models=None):
    tables = {}
    for part in data.split(24):
        x, ref, edge = part.float().split([20, 3, 1], 1)
        (old, raw, base, a, b), d, r, _ = unpack(x, True)
        gate = support(d, r)
        estimates = dict(previous=old, original=raw, base=base)

        def nearest(candidates, old=old, ref=ref, gate=gate):
            # Discrete RGB oracle. Assign a single vertex per pixel, not per channel.
            z = torch.stack(
                [linear_to_srgb(torch.lerp(srgb_to_linear(old), srgb_to_linear(c), gate)) for c in candidates]
            )
            i = (z - ref).square().sum(2).argmin(0)
            return z.gather(0, i[None, :, None].expand(1, -1, 3, -1, -1)).squeeze(0)

        estimates["spatial_vertex"] = nearest((old, raw, base))
        estimates["angular_vertex"] = nearest((old, raw, base, a, b))
        if models:
            estimates.update({k: m(x) for k, m in models.items()})
        for key, w in [("all", torch.ones_like(edge)), ("bar", edge), ("active", gate)]:
            tables.setdefault(key, []).append(score(ref, estimates, w))
    matrices = {k: np.concatenate(v) for k, v in tables.items()}
    result = {}
    for ratio in [0.0, 0.5, 0.85, "absent"]:
        keep = [r["ratio"] == ratio if r["near"] else ratio == "absent" for r in metadata]
        result[str(ratio)] = {}
        for name, m in matrices.items():
            counts, *errors = m[keep].sum(0)
            if counts > 0:
                result[str(ratio)][name] = dict(
                    zip(estimates, 10 * np.log10(counts / np.maximum(errors, 1e-12)), strict=True)
                )
        print(ratio, tidy(result[str(ratio)]), flush=True)
    return result, dict(columns=list(estimates), samples=metadata, metrics=matrices)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    X, meta = prepare_data("dev", limit=args.limit, check=not (DEST / "optical-check.json").exists())
    values, info = analyze(X, meta)
    label = "probe" if args.limit else "dev"
    put(DEST / (label + "-opportunity.json"), tidy(values))
    put(DEST / (label + "-inputs.json"), tidy(info))
