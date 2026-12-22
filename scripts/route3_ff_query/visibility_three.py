"""Three analytic sheets. Enforced order and genuine order swaps in separate rows.

The generating alpha fields and completed RGB layers are supplied to every
renderer. Input depth is optionally noisy. Use this to study the compositing
rule, not to claim a predicted segmentation or real-video quality gain.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_aperture_visibility import (
    envelope,
    intersections,
    pack,
    projection,
    reduce_hits,
    saturate,
    tents,
)
from src.ff_optical_gs import display, pull_views
from src.ff_quadrature import pupil
from src.ff_shutter import feasible
from src.ff_surface_slots import compose_slots
from src.ff_video_io import dump

from .stats import paired, read
from .visibility_cards import SEEDS, H, W, aggregate, clip_error, tensor
from .visibility_surface import CASES, Scene, sample_coords, shape


class Three(Scene):
    def __init__(self, seed, k, device):
        super().__init__(seed, k, device)
        gen = np.random.default_rng(seed * 137 + k)
        self.phase = np.concatenate([self.phase, gen.uniform(-np.pi, np.pi, (1, 4))])
        self.p = torch.cat([self.p, self.p.new_tensor([0.65, 0.46, 0.24])[None, None, None, None]])
        self.residual.append(
            tensor(
                (0.55 * gen.normal(size=(H, W)) + 0.85 * cv2.resize(gen.normal(size=(9, 12)), (W, H))).astype(
                    "f"
                )
            )
        )
        if k < 6:
            self.z = np.array([0.94, 0.56, 0.10])
            self.slopes = gen.uniform(-0.0014, 0.0014, (3, 2))
        else:
            # The first and second surfaces exchange order inside the crop.
            self.z = np.array([0.64, 0.637, 0.10])
            self.slopes = np.array([[0.005, 0.0009], [-0.0042, -0.0007], [0.0001, 0.0004]])
        self.theta2 = gen.uniform(0.42, 1.4)
        self.delta = gen.uniform(-6.0, 6.0)

    def integrate(self, q, focus, radius, central=False):
        parts = []
        for s in q.split(64):
            u, v, px, py = s[:, :, None, None].unbind(1)
            x, y = self.x + px, self.y + py
            u, v = u * radius, v * radius
            a, b = self.intersect(x, y, u, v, 0, focus)
            i, j = self.intersect(x, y, u, v, 1, focus)
            rear_x, rear_y = self.intersect(x, y, u, v, 2, focus)
            f, g = np.sin(self.theta), np.cos(self.theta)
            mask = shape(g * a + f * b + self.shift, g * b - f * a, self.k % 6)
            f, g = np.sin(self.theta2), np.cos(self.theta2)
            z = i * g + j * f + self.delta
            t = -i * f + j * g
            second = (z > 0.0) | (((z + 3.0 * torch.sin(0.2 * t)) % 18) < 5.0)
            s0, s1 = self.slopes[:2]
            top = (self.z[0] + a * s0[0] + b * s0[1]) >= (self.z[1] + i * s1[0] + j * s1[1])
            A, B, C = self.radiance(a, b, 0), self.radiance(i, j, 1), self.radiance(rear_x, rear_y, 2)
            front = mask & (top | ~second)
            mid = second & ~front
            rgb = torch.where(front[..., None], A, torch.where(mid[..., None], B, C))
            if central:
                rgb = torch.cat((rgb, mask[..., None].float(), second[..., None].float(), A, B, C), -1)
            parts.append(rgb.sum(0))
        return torch.stack(parts).sum(0) / len(q)


def bundle(info, ds, *, sparse=True):
    raw, a, b, A, B, C = info.permute(2, 0, 1).split([3, 1, 1, 3, 3, 3])
    da, db, dc = ds
    # Enforce center reconstruction in the predicted order, independent of
    # the target lens, including pixels with mixture in more than one sheet.
    top = da >= db
    an = torch.where(top, a, b)
    af = torch.where(top, b, a)
    far = torch.where(top, B, A)
    rem, c0 = feasible(raw, far * af + (1.0 - af) * C, an)
    c2, c1 = feasible(rem, C, af)
    rgba = [
        torch.cat([torch.where(top, c0, c1), a]),
        torch.cat([torch.where(top, c1, c0), b]),
        torch.cat([c2, torch.ones_like(a)]),
    ]
    oa, ob = a[0], b[0]
    first, behindA = envelope(oa, da, dc, 10.0)
    second, behindB = envelope(ob, db, dc, 10.0)
    _, ba = envelope(oa, da, db, 10.0)
    _, bb = envelope(ob, db, da, 10.0)
    # Include the transparent collar and use a conservative geometric
    # support union, not a mask generated from the hit labels of a test lens.
    keep = [first & (top | bb), second & (~top | ba), behindA & behindB]
    visible = [((oa > 0) & (top | (ob < 1.0))), ((ob > 0) & (~top | (oa < 1.0))), ((oa < 1.0) & (ob < 1.0))]
    mask = [(m | v) if sparse else torch.ones_like(top) for m, v in zip(keep, visible, strict=True)]
    # Central depth for the common fallback. It is never used for sorting.
    depth = torch.where((oa > 0.5) & (top | (ob <= 0.5)), da, torch.where(ob > 0.5, db, dc))
    cloud = pack([(d, f, q, ~v, None) for d, f, q, v in zip(ds, rgba, mask, visible, strict=True)])
    slot = torch.cat(
        [torch.full((int(q.sum()),), i, device=raw.device, dtype=torch.long) for i, q in enumerate(mask)]
    )
    # An alternative label uses only a per-source-pixel ranking of the
    # supplied depth hypotheses. It has no persistent surface identity.
    ranks = torch.stack(ds).argsort(dim=0, descending=True, stable=True).argsort(dim=0, stable=True)
    rank = torch.cat([d[q] for d, q in zip(ranks, mask, strict=True)])
    return cloud, slot, raw, depth, rank


def render(b, disk, f, r):
    cloud, slot, raw, depth, rank = b
    out = {}

    def append(k, v):
        out.setdefault(k, []).append(v)

    for block in disk.split(8):
        pts = block * r
        fallback = pull_views(raw, depth, pts, pts.new_full((len(pts),), f)).permute(0, 2, 3, 1)
        _, _, meta = projection(cloud, pts, f)
        g = intersections(cloud, meta)
        t = tents(cloud, pts, f)
        planar = tents(cloud, pts, f, sigma=0.35)
        append("fixed", compose_slots(g, cloud, slot, fallback, 3, fixed=True))
        append("slots", compose_slots(g, cloud, slot, fallback, 3))
        append("rank", compose_slots(g, cloud, rank, fallback, 3))
        append("screen_rank", compose_slots(planar, cloud, rank, fallback, 3))
        append("tent_rank", compose_slots(t, cloud, rank, fallback, 3, within="linear"))
        append("screen_slots", compose_slots(planar, cloud, slot, fallback, 3))
        append("tent_slots", compose_slots(t, cloud, slot, fallback, 3, within="linear"))
        append("group", reduce_hits(g, cloud.disparity, cloud.rgba, fallback))
        append("cap", saturate(t, cloud.rgba, fallback))
        append("tent", reduce_hits(t, cloud.disparity, cloud.rgba, fallback, within="linear"))
    return {k: torch.cat(rows).mean(0) for k, rows in out.items()}


def trial(seed, k, unit, count, out):
    scene = Three(seed, k, unit.device)
    center = scene.integrate(sample_coords(1024, seed + 3 + k, unit.device), 1.0, 0.0, True)
    xy = sample_coords(count, seed + 711 + k, unit.device)
    gt = [scene.integrate(xy, f, r) for f, r in CASES]
    za, zb = scene.depth(0), scene.depth(1)
    sa, sb = center[..., 3] > 0.5, center[..., 4] > 0.5
    labels = torch.where(sa & ((za >= zb) | ~sb), 0, torch.where(sb, 1, 2))
    edge = cv2.morphologyEx(labels.byte().cpu().numpy(), cv2.MORPH_GRADIENT, np.ones((9, 9), "uint8"))
    area = tensor(edge > 0)
    rows = []
    for noise in (0.0, 0.035):
        ds = [scene.depth(i) + noise * scene.residual[i] for i in range(3)]
        packed = bundle(center, ds)
        pred = render(packed, unit[:1], 1.0, 0.0)
        exact = center[..., :3]
        pin = {k: float((display(v) - display(exact)).square().mean()) for k, v in pred.items()}
        peak = {k: float(abs(v - exact).max()) for k, v in pred.items()}
        # Known-slot depth sort must match the
        # analytic center by construction. Keep failures of the other arms.
        assert (
            max(peak[a] for a in ("slots", "screen_slots", "tent_slots", "rank", "screen_rank", "tent_rank"))
            < 1.0e-5
        ), peak
        cases = []
        for j, (f, r) in enumerate(CASES):
            pics = render(packed, unit, f, r)
            cases.append({name: clip_error(v, gt[j], area) for name, v in pics.items()})
            if j == 1 and seed == SEEDS[0] and k in (1, 7, 8):
                h = torch.cat(
                    [gt[j], *[pics[a] for a in ("fixed", "group", "slots", "rank", "tent_rank", "cap")]], 1
                )
                cv2.imwrite(
                    str(out / f"{k}-{noise}.png"), (display(h) * 255 + 0.5).byte().cpu().numpy()[:, :, ::-1]
                )
        rows.append(
            dict(
                seed=seed,
                k=k,
                swap=k >= 6,
                noise=noise,
                cases=cases,
                pin=pin,
                peak=peak,
                added=len(packed[0].ids) / (H * W) - 1.0,
            )
        )
    return rows


def score(rows):
    stats = {}
    for swap in (False, True):
        for noise in (0.0, 0.035):
            group = [r for r in rows if r["swap"] == swap and r["noise"] == noise]
            cases = [s for r in group for s in r["cases"]]
            names = list(cases[0])
            pin = {k: -10 * np.log10(max(np.mean([q["pin"][k] for q in group]), 1.0e-12)) for k in names}
            worst = {k: -10 * np.log10(max(max(q["pin"][k] for q in group), 1.0e-12)) for k in names}
            peak = {k: max(q["peak"][k] for q in group) for k in names}
            per = [aggregate(q["cases"], "edge") for q in group]
            pairs = {
                a: paired([s["slots"] for s in per], [s[a] for s in per], bootstrap=True)
                for a in names
                if a != "slots"
            }
            stats[f"{int(swap)}-{noise}"] = dict(
                edge=aggregate(cases, "edge"),
                interior=aggregate(cases, "interior"),
                n=len(group),
                peak=peak,
                worst=worst,
                pin=pin,
                pairs=pairs,
                extra=np.mean([q["added"] for q in group]),
            )
    return stats


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        for k in range(12):
            path = args.out / f"{seed}-{k}.json"
            if not path.exists():
                dump(path, trial(seed, k, disk, args.samples, args.out))
            rows.extend(read(path))
            print(seed, k, round(time.monotonic() - start, 1), flush=True)
    summary = score(rows)
    dump(
        args.out / "summary.json",
        dict(metrics=summary, samples=args.samples, seconds=time.monotonic() - start),
    )
    for k, v in summary.items():
        print(k, v["edge"], v["worst"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
