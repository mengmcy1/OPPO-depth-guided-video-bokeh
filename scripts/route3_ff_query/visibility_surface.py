"""Analytic occlusion + finite lens integral independent of the tested kernels.

Two slanted planes intersected at subpixel sensor and aperture coordinates.
Evaluate transfer of a single sparse representation to multiple lenses.
Ground-truth central coverage and (in marked arms) rear RGB are supplied.
"""

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_aperture_visibility import intersections, projection, reduce_hits, tents
from src.ff_optical_gs import display, pull_views
from src.ff_quadrature import pupil
from src.ff_sparse_pupil import assemble, directions
from src.ff_video_io import dump

from .stats import paired, read
from .visibility_cards import SEEDS, H, W, aggregate, clip_error, tensor
from .visibility_video import local_plate

CASES = ((1.0, 6.0), (0.36, 10.0), (0.1, 8.0))


def sample_coords(n, seed, device):
    u = torch.quasirandom.SobolEngine(4, scramble=True, seed=seed).draw(n).to(device)
    r = u[:, 0].sqrt()
    t = u[:, 1] * (2.0 * math.pi)
    return torch.stack([r * t.cos(), r * t.sin(), u[:, 2] - 0.5, u[:, 3] - 0.5], 1)


def shape(x, y, k):
    if k == 0:
        return x > 0.0
    if k == 1:
        return x > 4.0 * torch.sin(y * 0.13)
    if k == 2:
        return (x + 30) % 19 < 3.7
    if k == 3:
        return (x * x + y * y > 18.0**2) & (x * x + y * y < 28.0**2)
    if k == 4:
        return (x.abs() < 18) & (y.abs() < 13.0)
    if k == 5:
        return (x + torch.sin(y * 0.34) * 3.0).abs() < 1.3
    raise ValueError(k)


class Scene:
    def __init__(self, seed, k, device):
        rng = np.random.default_rng(seed * 91 + 13 * k)
        v, u = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
        self.x, self.y = u.float() - W * 0.5 + 0.5, v.float() - H * 0.5 + 0.5
        self.phase = rng.uniform(-math.pi, math.pi, size=(2, 4))
        self.palette = rng.uniform(0.28, 0.72, (2, 3))
        self.theta = rng.uniform(-0.72, 0.72)
        self.shift = rng.uniform(-6.0, 6.0)
        self.z = np.array([rng.uniform(0.82, 0.95), rng.uniform(0.05, 0.22)])
        self.slopes = rng.uniform(-0.0015, 0.0015, (2, 2)) * (k >= 6)
        self.k = k
        self.residual = [
            tensor(
                (0.55 * rng.normal(size=(H, W)) + 0.85 * cv2.resize(rng.normal(size=(9, 12)), (W, H))).astype(
                    "f"
                )
            )
            for _ in range(2)
        ]
        self.p = tensor(self.palette.astype("f"))[:, None, None, None, :]

    def radiance(self, x, y, i):
        p = self.phase[i]
        wave = 0.12 * torch.sin(x * 0.33 + y * 0.08 + p[0]) + 0.08 * torch.cos(y * 0.58 - x * 0.05 + p[1])
        sharp = 0.055 * torch.sin(x * 1.10 - y * 0.43 + p[2])
        slow = 0.10 * torch.cos(x * 0.07 + y * 0.12 + p[3])
        color = torch.stack((wave + sharp, slow - sharp, slow + wave * 0.6), -1) + self.p[i]
        return color.clamp(0.006, 0.994)

    def depth(self, i):
        gx, gy = self.slopes[i]
        return self.z[i] + self.x * gx + self.y * gy

    def intersect(self, x, y, u, v, i, focus):
        # Solve x0 = x + u*(d(x0,y0)-focus) on an affine disparity plane.
        gx, gy = self.slopes[i]
        t = (self.z[i] + x * gx + y * gy - focus) / (1.0 - gx * u - gy * v)
        return x + u * t, y + v * t

    def integrate(self, samples, focus, radius, central=False):
        out = []
        for q in samples.split(64):
            u, v, du, dv = q[:, :, None, None].unbind(1)
            x, y = self.x + du, self.y + dv
            u, v = u * radius, v * radius
            a, b = self.intersect(x, y, u, v, 0, focus)
            s, c = math.sin(self.theta), math.cos(self.theta)
            alpha = shape(c * a + s * b + self.shift, c * b - s * a, self.k % 6)
            front = self.radiance(a, b, 0)
            x1, y1 = self.intersect(x, y, u, v, 1, focus)
            rear = self.radiance(x1, y1, 1)
            rgb = torch.where(alpha[..., None], front, rear)
            if central:
                rgb = torch.cat((rgb, alpha[..., None].float(), rear), -1)
            out.append(rgb.sum(0))
        return torch.stack(out).sum(0) / len(samples)


def shade(bank, plate, known, disk, focus, r, *, controls=True):
    h, w = bank.alpha.shape
    cloud = bank.cloud
    fields = (torch.stack([bank.near, bank.far]) - focus) * r
    features = bank.features(plate, fields, len(disk), filtered=True)
    labels = bank.features(known, fields, len(disk), filtered=True)
    cloud = replace(cloud, rgba=labels.contiguous())
    parts = {}

    def save(key, im):
        parts.setdefault(key, []).append(im)

    for unit in disk.split(8):
        points = unit * r
        hole = pull_views(bank.raw, bank.depth, points, points.new_full((len(points),), focus)).permute(
            0, 2, 3, 1
        )
        color, mass, meta = projection(cloud, points, focus)
        hits = intersections(cloud, meta)
        d = cloud.disparity
        save("group", reduce_hits(hits, d, labels, hole))
        if not controls:
            continue
        save("local", reduce_hits(hits, d, features, hole))
        save("low", torch.where(mass > 1.0e-6, color[..., :3] / mass.clamp_min(1.0e-6), hole))
        save(
            "single_pool",
            torch.where(color[..., 3:4] > 1.0e-6, color[..., :3] / color[..., 3:4].clamp_min(1.0e-6), hole),
        )
        # Collapse per surface ignoring its within-surface order.
        save("order_free", reduce_hits(hits, d, labels, hole, within="linear"))
        bilinear = tents(cloud, points, focus)
        for name, option in (
            ("tent", {}),
            ("cover", {"coverage": True}),
            ("z4", {"mode": "weighted", "beta": 4.0}),
        ):
            save(name, reduce_hits(bilinear, d, labels, hole, within="linear", **option))
        save("cover_local", reduce_hits(bilinear, d, features, hole, within="linear", coverage=True))
        save("tent_local", reduce_hits(bilinear, d, features, hole, within="linear"))
        gaussian = tents(cloud, points, focus, sigma=0.35)
        save("screen", reduce_hits(gaussian, d, labels, hole))
        save("screen_local", reduce_hits(gaussian, d, features, hole))
        n = points.new_full((len(points),), focus)
        # Inverse sampling of only the retained planes, with their alpha.
        stack = features.new_zeros(2, 4, h, w)
        bound = int(bank.first.sum())
        stack[0, :, bank.first] = labels[:bound].T
        stack[1, :, bank.second] = labels[bound:].T
        fg = pull_views(stack[0], bank.near, points, n)
        bg = pull_views(stack[1], bank.far, points, n)
        out = fg[:, :3] + (1.0 - fg[:, 3:]) * bg[:, :3]
        save("pull", out.permute(0, 2, 3, 1))
    return {k: torch.cat(v).mean(0) for k, v in parts.items()}


def make(scene, samples):
    center = scene.integrate(samples, 1.0, 0.0, True)
    raw = center[..., :3].permute(2, 0, 1)
    rear = center[..., 4:].permute(2, 0, 1)
    alpha = center[..., 3]
    diff = cv2.morphologyEx(
        (alpha > 0.5).cpu().numpy().astype("uint8"), cv2.MORPH_GRADIENT, np.ones((9, 9), "uint8")
    )
    return raw, rear, alpha, tensor(diff > 0)


def evaluate(scene, seed, k, unit, count, out):
    central = sample_coords(1024, seed + 700 + k, unit.device)
    raw, truth, a, area = make(scene, central)
    plate = local_plate(raw, a)
    watch = sample_coords(count, seed + 9000 + k, unit.device)
    gt = [scene.integrate(watch, f, r) for f, r in CASES]
    results = []
    for noise in (0.0, 0.035):
        near, far = [scene.depth(i) + noise * scene.residual[i] for i in (0, 1)]

        def bundle(mode):
            return assemble(
                near, far, a, raw, truth, a * near + (1.0 - a) * far, 10.0, directions(unit), mode=mode
            )

        bank = bundle("sweep")
        bare = bundle("no_hidden")
        dense = bundle("dense")
        pred = shade(bank, plate, truth, unit[:1], 1.0, 0.0)
        pin = {k: float((v - raw.permute(1, 2, 0)).abs().max()) for k, v in pred.items()}
        assert all(pin[v] < 1.0e-5 for v in ("group", "local", "cover", "tent", "order_free", "screen"))
        cases = []
        for j, (f, r) in enumerate(CASES):
            fields = shade(bank, plate, truth, unit, f, r)
            fields["bare"] = shade(bare, plate, truth, unit, f, r, controls=False)["group"]
            fields["dense"] = shade(dense, plate, truth, unit, f, r, controls=False)["group"]
            cases.append({key: clip_error(v, gt[j], area) for key, v in fields.items()})
            if seed == SEEDS[0] and j == 1 and k in (1, 9):
                panel = torch.cat(
                    [
                        gt[j],
                        *[
                            fields[t]
                            for t in ("single_pool", "z4", "group", "tent", "cover", "local", "screen")
                        ],
                    ],
                    1,
                )
                cv2.imwrite(
                    str(out / f"{k}-{noise}.png"),
                    (display(panel) * 255 + 0.5).byte().cpu().numpy()[:, :, ::-1],
                )
        results.append(dict(seed=seed, k=k, noise=noise, cases=cases, pin=pin, allocated=bank.allocated))
    return results


def score(rows):
    facts = {}
    for noise in (0.0, 0.035):
        subset = [q for q in rows if q["noise"] == noise]
        values = [r for q in subset for r in q["cases"]]
        per = [aggregate(v["cases"], "edge") for v in subset]
        stats = {name: aggregate(values, name) for name in ("edge", "interior")}
        stats["pin_max"] = {k: max(q["pin"][k] for q in subset) for k in subset[0]["pin"]}
        stats["pair_vs_group"] = {
            k: paired([r[k] for r in per], [r["group"] for r in per], bootstrap=True)
            for k in per[0]
            if k != "group"
        }
        stats["extra"] = float(np.mean([q["allocated"] / (H * W) for q in subset]))
        facts[str(noise)] = stats
    return facts


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rows = []
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for seed in SEEDS:
        for k in range(12):
            path = args.out / f"{seed}-{k}.json"
            if not path.exists():
                dump(path, evaluate(Scene(seed, k, unit.device), seed, k, unit, args.samples, args.out))
            rows.extend(read(path))
            print(seed, k, round(time.monotonic() - start, 1), flush=True)
    results = score(rows)
    for key, stats in results.items():
        print(key, stats["edge"])
    dump(
        args.out / "summary.json",
        dict(seconds=time.monotonic() - start, samples=args.samples, metrics=results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--samples", type=int, default=1024)
    run(p.parse_args())
