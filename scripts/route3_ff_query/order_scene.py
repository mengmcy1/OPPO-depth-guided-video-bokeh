"""Layered moving-order benchmark. No estimated geometry or splats in the optical labels.

Motion is evaluated at every shutter sample. A pull alters the signed CoC of
all billboards, but cannot change their order. Finite-aperture and pinhole
coverage for the exposure diagnostic use exactly the same shutter sample.
"""

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.movies import H, W, load_assets
from route3_ff_motion.scene import manifest
from torch.nn import functional as F

from src.ff_motion import linear
from src.ff_optical_gs import display
from src.ff_video_io import dump

from .more import COUNT, RADIUS
from .motion_variants import store_arrays
from .stats import read

SEED = 20261223
KINDS = ("weave", "return", "stagger", "behind")
LENSES = ("hold", "pull")
RES = (1024, 576)


def library(assets):
    return manifest(assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")


def plan(assets):
    """Use only dev identities. Avoid moving a rectangular crop boundary across the scene."""
    fg, bg = library(assets)

    def intact(item):
        a = cv2.imread(str(assets / item["alpha_original"]), cv2.IMREAD_GRAYSCALE)
        if a is None:
            raise FileNotFoundError(item["alpha_original"])
        return max(a[0].max(), a[-1].max(), a[:, 0].max(), a[:, -1].max()) <= 5

    actors = [x for x in fg["dev"] if intact(x)]
    backdrop = list(bg["dev"])
    rng = np.random.default_rng(SEED)
    rng.shuffle(actors)
    rng.shuffle(backdrop)
    if len(actors) < 24:
        raise ValueError("Expected at least 24 uncropped foregrounds")
    rows = []
    for index, a in enumerate(actors[:24]):
        k = KINDS[index % 4]
        n = index // 4
        sign = 1 if n % 2 == 0 else -1
        forward = rng.choice([-1, 1]).item()
        # A pair of coplanar posts, one revisited post, depth-staggered
        # posts, and a negative control with both behind the subject.
        layout = dict(
            weave=[(-235, 1.0), (235, 1.0)],
            **{"return": [(0.0, 1.0)]},
            stagger=[(-52, 1.36), (52, 0.57)],
            behind=[(-65, 0.32), (65, 0.72)],
        )[k]
        poles = [
            dict(
                x=x,
                depth=d,
                width=(9, 15, 23, 32, 13, 24)[(n + 2 * i) % 6],
                slope=float(rng.uniform(-0.095, 0.095)),
                tone=rng.uniform(0.13, 0.86, 3).tolist(),
                rings=bool((i + n) % 2),
                offset=int(rng.integers(0, 60)),
            )
            for i, (x, d) in enumerate(layout)
        ]
        row = dict(
            code=f"path-{index:02}",
            kind=k,
            fg=a["asset_id"],
            bg=backdrop[index]["asset_id"],
            seed=SEED + index,
            height=int(rng.integers(310, 415)),
            ro=0.0,
            dz=(0.26, 0.26, 0.38, 0.38, 0.48, 0.48)[n] * sign if k in ("weave", "return") else 0.0,
            direction=forward,
            exposure=(0.23, 0.52, 0.35)[n % 3],
            pan=float(rng.uniform(-1.2, 1.2)),
            posts=poles,
        )
        rows.append(row)
    return rows


def pull(j):
    u = float(np.clip((j - 4) / 16, 0, 1))
    return u * u * (3 - 2 * u)


def motion(row, t):
    """t=0 at the central frame, in frame periods.  d=0 is the background.

    Apparent size comes from physical inverse depth rho = 1.2 + d, relative
    to the actor at d=1. Relative disparity units still span d=0 to d=1.
    """
    normalized = (t / 8).clamp(-1, 1)
    depth = 1 + row["dz"] * (1.5 * normalized - 0.5 * normalized**3)
    if row["kind"] == "weave":
        x = t * 27
    elif row["kind"] == "return":
        x = 241 * torch.cos(t * math.pi / 12) + 43
    else:
        x = t * 15
    scale = (1.2 + depth) / 2.2
    return row["direction"] * x, depth, scale


def post_image(item):
    # Linear edge coverage through a 1 px tent, with contrasting, shaded paint.
    y, x = np.ogrid[: H + 128, : W + 128]
    u = x - (W + 127) * 0.5 - item["x"] + item["slope"] * (y - (H + 127) * 0.5)
    r = 0.5 * item["width"]
    alpha = (r + 0.5 - np.abs(u)).clip(0, 1).astype("f")
    shade = 0.7 + 0.30 * np.cos((u / r + 0.16) * 1.5)
    ring = np.floor((y + item["offset"]) / 105) % 2
    col = np.array(item["tone"])
    color = np.where((ring == 1) & item["rings"], 0.93, col[:, None, None])
    rgb = linear(np.moveaxis(color * shade, 0, -1).astype("f"))
    return np.dstack((rgb * alpha[..., None], alpha))


def samples(n, seed=SEED):
    if n < 1:
        raise ValueError(n)
    q = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed).draw(n)
    a = q[:, 1] * 2 * math.pi
    return torch.stack((q[:, 0].sqrt() * a.cos(), q[:, 0].sqrt() * a.sin(), q[:, 2] - 0.5), 1)


def resolve(actor, posts, back, front):
    """Composite pre-multiplied RGBA. Posts are rendered in near-to-far order."""
    foreground = 1.0
    rear = 1.0
    fgcolor = 0.0
    bgcolor = 0.0
    for bar, near in zip(posts, front, strict=True):
        alpha = bar[:, 3:]
        rgb = bar[:, :3]
        fgcolor = fgcolor + foreground * rgb * near
        bgcolor = bgcolor + rear * rgb * (1 - near)
        foreground = foreground * (1 - alpha * near)
        rear = rear * (1 - alpha * (1 - near))
    trans = foreground * (1 - actor[:, 3:])
    value = fgcolor + foreground * actor[:, :3] + trans * (bgcolor + rear * back)
    weights = torch.cat([foreground * actor[:, 3:], 1 - foreground, trans * (1 - rear), trans * rear], 1)
    return value, weights


class Stage:
    def __init__(self, row, root, lib, *, device="cuda", trajectory=motion, material=post_image):
        self.row = row
        self.trajectory = trajectory
        fg, texture, _ = load_assets(row, root=root, library=lib)
        y, x = np.where(fg[..., 3] > 0.001)
        fg = fg[y.min() : y.max() + 1, x.min() : x.max() + 1]
        if fg.shape[1] > 305:
            fg = cv2.resize(fg, (305, round(305 * fg.shape[0] / fg.shape[1])), interpolation=cv2.INTER_AREA)
        self.size = fg.shape[:2]
        self.items = sorted(row["posts"], key=lambda v: -v["depth"])

        def tensor(x):
            return torch.as_tensor(np.ascontiguousarray(x), device=device).permute(2, 0, 1)[None].contiguous()

        self.actor = tensor(fg)
        self.back = tensor(texture)
        self.posts = [tensor(material(x)) for x in self.items]
        y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
        self.xy = torch.stack((x - (W - 1) / 2, y - (H - 1) / 2), -1)
        self.mid = trajectory(row, torch.arange(COUNT, device=device).float() - COUNT // 2)[1].tolist()
        if row["dz"]:
            # At the only depth crossing the swept actor and every post are
            # disjoint even at a nonzero aperture (equal depth -> equal shift).
            cx = trajectory(row, torch.tensor(float(row.get("turn", 0.0))))[0].item()
            margin = min(
                abs(cx - v["x"])
                - self.size[1] / 2
                - v["width"] / 2
                - abs(v["slope"]) * self.size[0] / 2
                - abs(v.get("bend", 0))
                for v in self.items
            )
            if margin < 3:
                raise ValueError(("3D intersection", row["code"], margin))

    def project(self, j, points, amount, radius):
        t = j - COUNT // 2 + points[:, 2] * self.row["exposure"]
        cx, depth, zoom = motion(self.row, t)
        base = points[:, :2] * (radius / self.mid[j])
        focus = self.mid[j] * (1 - amount)
        velocity = self.row["pan"] * t

        def at(tex, d, x=0.0, size=None, extend=False):
            h, w = tex.shape[-2:]
            shift = base * ((d - focus)[:, None] if torch.is_tensor(d) else d - focus)
            shift[:, 0] -= x + velocity
            grid = self.xy + shift[:, None, None]
            if size is not None:
                grid = grid / size[:, None, None, None]
            grid = grid * grid.new_tensor([2.0 / w, 2.0 / h])
            return F.grid_sample(
                tex.expand(len(t), -1, -1, -1),
                grid,
                align_corners=False,
                padding_mode="border" if extend else "zeros",
            )

        actor = at(self.actor, depth, cx, zoom)
        bars = [at(tex, q["depth"]) for tex, q in zip(self.posts, self.items, strict=True)]
        near = [(q["depth"] > depth).float()[:, None, None, None] for q in self.items]
        return actor, bars, at(self.back, 0.0, extend=True), near

    def rays(self, j, points, amount, radius):
        actor, bars, back, near = self.project(j, points, amount, radius)
        image, weights = resolve(actor, bars, back, near)
        overlap = actor[:, 3:] * torch.stack([v[:, 3:] for v in bars]).amax(0)
        return image, weights, overlap

    def render(self, j, points, *, lenses=LENSES, chunk=12, radius=RADIUS):
        if not len(points):
            raise ValueError("At least one shutter sample required")
        acc = {k: 0 for k in lenses}
        fields = {k: 0 for k in lenses}
        for rays in points.split(chunk):
            _, center, overlap = self.rays(j, rays, 0.0, 0.0)
            for key in lenses:
                amount = pull(j) if key == "pull" else 0.0
                rgb, w, _ = self.rays(j, rays, amount, radius)
                exchange = (w - center).relu().sum(1, keepdim=True)
                acc[key] = acc[key] + rgb.sum(0)
                fields[key] = fields[key] + torch.cat([w[:, 1:3], exchange], 1).sum(0)
        return ({k: v / len(points) for k, v in acc.items()}, {k: v / len(points) for k, v in fields.items()})

    def sensor(self, j, n=24):
        u = self.xy.new_zeros(n, 3)
        u[:, 2] = (torch.arange(n, device=u.device) + 0.5) / n - 0.5
        rgb, center, overlap = self.rays(j, u, 0.0, 0.0)
        return rgb.mean(0), torch.cat([center.mean(0), overlap.mean(0)], 0)


def byte(t):
    return (display(t) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def reduce(v):
    x = np.stack([cv2.resize(field, RES, interpolation=cv2.INTER_AREA) for field in v.cpu().numpy()], -1)
    if not np.isfinite(x).all() or x.min() < -0.0001 or x.max() > 1.0001:
        raise ValueError("Invalid visibility")
    return np.rint(x.clip(0, 1) * 255.0).astype("uint8")


def write(path, values):
    if path.exists():
        with np.load(path) as archive:
            for k, v in values.items():
                np.testing.assert_array_equal(archive[k], v)
    else:
        store_arrays(path, values)


def save_sensor(folder, j, inp):
    path = folder / "input" / f"{j + 1:05}.png"
    if path.exists():
        np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], inp)
    elif not cv2.imwrite(str(path), inp[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(path)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    begin = time.monotonic()
    meta = args.out / "plan.json"
    rows = read(meta) if meta.exists() else plan(args.assets)
    if not meta.exists():
        dump(meta, rows)
    lib = library(args.assets)
    points = samples(args.samples).cuda()
    with ThreadPoolExecutor(3) as pool:
        for row in rows[args.start : args.stop]:
            code = row["code"]
            root = args.out / "dev" / code
            done = root / ("sensor.json" if args.sensor else "labels.json")
            if done.exists():
                if not args.sensor:
                    assert read(done)["samples"] == len(points)
                continue
            (root / "input").mkdir(exist_ok=True, parents=True)
            scene = Stage(row, args.assets, lib)
            jobs = []
            check = {}
            for j in range(COUNT):
                dest = root / "truth" / f"{j + 1:02}.npz"
                if args.sensor:
                    inp = byte(scene.sensor(j)[0])
                    jobs.append(pool.submit(save_sensor, root, j, inp))
                else:
                    _, pin = scene.sensor(j)
                    np.testing.assert_allclose(pin[:4].sum(0).cpu().numpy(), 1.0, atol=2e-6)
                    rgb, fields = scene.render(j, points)
                    payload = {
                        "pin": reduce(pin),
                        **{k: cv2.resize(byte(v), RES, interpolation=cv2.INTER_AREA) for k, v in rgb.items()},
                        **{k + "_w": reduce(v) for k, v in fields.items()},
                    }
                    if not pull(j):
                        np.testing.assert_array_equal(payload["hold"], payload["pull"])
                    if j == COUNT // 2 and row["dz"] and pin[4].max() > 0.001:
                        raise ValueError("Crossing collision")
                    if j in (0, COUNT // 2, COUNT - 1):
                        check[str(j + 1)] = [float(x.mean()) for x in pin]
                    jobs.append(pool.submit(write, dest, payload))
                if len(jobs) > 3:
                    jobs.pop(0).result()
            for future in jobs:
                future.result()
            dump(
                done,
                dict(
                    code=code,
                    samples=24 if args.sensor else len(points),
                    frames=COUNT,
                    source_size=list(scene.size),
                    measurements=check,
                ),
            )
            print(code, round(time.monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "assets"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--sensor", action="store_true")
    cli.add_argument("--samples", type=int, default=256)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=24)
    run(cli.parse_args())
