"""Isolate query-dependent opacity with analytic per-ray supervision.

Fit two shared slice coefficients on synthetic edges. The sparse bank, its
colors and endpoints are fixed. Compare on different scene seeds, directions,
focus and aperture. No per-scene optimization or learned test-camera lookup.
"""

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_aperture_visibility import intersections, projection, reduce_hits
from src.ff_optical_gs import display, pull_views
from src.ff_quadrature import pupil
from src.ff_sparse_pupil import assemble, condition, directions, spatial_normal
from src.ff_video_io import dump

from .stats import db, paired
from .visibility_cards import SEEDS, H, W, geometry, tensor, texture


def scene(rng, k, unit):
    mask = geometry(rng, k)[0].astype("f")
    a = tensor(cv2.GaussianBlur(mask, (0, 0), rng.uniform(0.45, 1.2)))
    near, far = [tensor(texture(rng, k + i)).permute(2, 0, 1) for i in range(2)]
    raw = a * near + (1.0 - a) * far
    # An uncertain edge: a slightly displaced estimate at the center,
    # plus noisy plate depths, known complete hidden colors.
    dx, dy = rng.uniform(-0.6, 0.6, 2)
    pred = tensor(
        cv2.warpAffine(
            a.cpu().numpy(), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE
        )
    )
    depth = float(rng.uniform(0.45, 0.9))
    hi = a.new_ones(a.shape)
    lo = hi - depth
    z = 1 - (1 - pred) * depth
    bank = assemble(
        hi + rng.uniform(-0.04, 0.04),
        lo + rng.uniform(-0.04, 0.04),
        pred,
        raw,
        far,
        z,
        10.0,
        directions(unit),
    )
    return bank, a, near, far, hi, lo


def sample(s, pts, focus):
    bank, a, near, far, hi, lo = s
    f = pts.new_full((len(pts),), focus)
    fg = pull_views(torch.cat([a * near, a[None]]), hi, pts, f)
    bg = pull_views(far, lo, pts, f)
    target = (fg[:, :3] + (1.0 - fg[:, 3:]) * bg).permute(0, 2, 3, 1)
    valid = cv2.morphologyEx(
        (a.cpu().numpy() > 0.5).astype("uint8"), cv2.MORPH_GRADIENT, np.ones((11, 11), "uint8")
    )
    valid[:14] = valid[-14:] = 0
    valid[:, :14] = valid[:, -14:] = 0
    region = tensor(valid.astype(bool))
    cloud = bank.cloud
    _, _, meta = projection(cloud, pts, focus)
    hits = intersections(cloud, meta)
    hole = pull_views(bank.raw, bank.depth, pts, f).permute(0, 2, 3, 1)
    normal = spatial_normal(bank.alpha).reshape(-1, 2)[cloud.ids]
    return cloud, hits, hole, normal, region, pts, target


def shade(batch, theta):
    cloud, hits, hole, normal, _, pts, _ = batch
    mod = None
    if theta is not None:
        rays, ids, _ = hits
        mod = condition(cloud.rgba, ids, rays // (H * W), pts, normal, 10.0, theta)
    return reduce_hits(hits, cloud.disparity, cloud.rgba, hole, separation=0.1, modulation=mod)


def row(pred, gt, region):
    def error(a, b):
        err = (display(a) - display(b)).square().mean(-1)
        return [err.numel(), float(err.sum(dtype=torch.float64))]

    return {
        "image": error(pred.mean(0)[region], gt.mean(0)[region]),
        "ray": error(pred[:, region], gt[:, region]),
    }


def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rng = np.random.default_rng(args.seed)
    start = time.monotonic()
    # The affine term permits an asymmetric preferred angle. The square
    # is the nonnegative precision along the local normal.
    theta = torch.nn.Parameter(unit.new_tensor([0.0, 0.25]))
    opt = torch.optim.Adam([theta], lr=0.035)
    training = []
    for i in range(args.steps):
        s = scene(rng, i % 6, unit)
        ids = rng.choice(len(unit), size=6, replace=False)
        batch = sample(s, unit[ids] * rng.uniform(4.0, 9.0), float(rng.choice([1.0, 0.5, 0.2])))
        gt, region = batch[-1], batch[-3]
        frame = shade(batch, theta)
        loss = (frame[:, region] - gt[:, region]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(theta.grad).all():
            raise FloatingPointError()
        opt.step()
        if (i + 1) % 50 == 0:
            print(i + 1, theta.tolist(), flush=True)
        if i >= args.steps * 0.75:
            training.append(theta.detach().clone())
    coeff = torch.stack(training).mean(0)
    results = []
    pin = dict(views=0, channels=0, one_code=0, max_linear=0.0, max_byte=0)
    with torch.no_grad():
        angle = math.pi / 7
        rot = unit.new_tensor([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 901)
            for k in range(12):
                s = scene(rng, k, unit)
                for focus, radius in [(1.0, 0.0), (0.9, 6.5), (0.35, 10.0), (0.1, 7.0)]:
                    pts = (unit[:1] if radius == 0 else unit @ rot) * radius
                    batch = sample(s, pts, focus)
                    gt, region = batch[-1], batch[-3]
                    base, refined = shade(batch, None), shade(batch, coeff)
                    if radius == 0:
                        assert torch.allclose(base, refined, atol=1.0e-6)
                        # The pinhole target is the analytic central color, not
                        # another grid_sample. Continuous random intensities
                        # may lie exactly at a quantizer half-code.
                        raw = s[0].raw.permute(1, 2, 0)[None]
                        err = float((raw - refined).abs().max())
                        diff = ((display(raw) * 255 + 0.5).int() - (display(refined) * 255 + 0.5).int()).abs()
                        assert err < 1.0e-6 and int(diff.max()) <= 1
                        pin["views"] += 1
                        pin["channels"] += diff.numel()
                        pin["one_code"] += int(diff.count_nonzero())
                        pin["max_linear"] = max(pin["max_linear"], err)
                        pin["max_byte"] = max(pin["max_byte"], int(diff.max()))
                        continue
                    results.append(
                        {
                            "seed": seed,
                            "k": k,
                            "focus": focus,
                            "radius": radius,
                            "base": row(base, gt, region),
                            "angle": row(refined, gt, region),
                        }
                    )
    summary = dict(
        theta=coeff.tolist(),
        training_seed=args.seed,
        steps=args.steps,
        seconds=time.monotonic() - start,
        pin=pin,
    )
    for key in ("image", "ray"):

        def pooled(data, arm):
            return db(*np.sum([q[arm][key] for q in data], axis=0))

        def psnr(arm):
            return [pooled(results[i : i + 3], arm) for i in range(0, len(results), 3)]

        summary[key] = dict(
            base=pooled(results, "base"),
            angle=pooled(results, "angle"),
            paired=paired(psnr("angle"), psnr("base"), bootstrap=True),
        )
    dump(args.out / "detail.json", results)
    dump(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=50209)
    run(p.parse_args())
