"""Supervise four physical surface attributes and an independent aperture image.

The input frame is the shutter integration at zero radius. Each training crop
has a separate continuous-time aperture exposure. Use only train identities.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.ff_video_io import dump

from .order_scene import RES, byte, resolve, samples, write
from .signed_scene import SEED, parser, scene, source
from .stats import read

SIZE = 144
N_PATCH = 5
FRAMES = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 23)
# Focus disparity in [back, subject], blur radius in 1024x576 output pixels.
LENSES = ((1.0, 6.4), (0.0, 6.4), (0.5, 6.4), (1.0, 9.6), (0.0, 9.6), (0.25, 4.8))


def crop_locations(row, j, rng):
    # Coverage samples, contact region, near-silhouette and a uniform patch.
    from .signed_scene import trajectory

    cx = trajectory(row, torch.tensor(float(j - 12)))[0].item()
    translation = (j - 12) * row["pan"]
    starts = []

    def append(x, y):
        u = 0.8 * (x + translation) + 512
        v = 0.8 * y + 288
        starts.append((int(np.clip(u - SIZE / 2, 0, 1024 - SIZE)), int(np.clip(v - SIZE / 2, 0, 576 - SIZE))))

    p = row["posts"]
    for index in range(3):
        pole = p[index % len(p)]
        y = rng.uniform(-280, 280) if index == 0 else rng.uniform(-126, 126)
        x = pole["x"] - y * pole["slope"] + rng.uniform(-23, 23)
        append(x, y)
    append(cx + rng.uniform(-129, 129), rng.uniform(-120, 120))
    append(rng.uniform(-525, 525), rng.uniform(-257, 257))
    return starts


def integrate(sim, j, points, lens):
    t, r = LENSES[lens]
    frames = {}
    for chunk in points.split(12):
        a, b, sky, first = sim.project(j, chunk, 1 - t, r / 0.8)
        im, w = resolve(a, b, sky, first)
        for k, v in dict(rgb=im, ownership=w).items():
            frames[k] = frames.get(k, 0) + v.sum(0)
    return frames["rgb"] / len(points), frames["ownership"] / len(points)


def shutter(sim, j):
    u = sim.xy.new_zeros(16, 3)
    u[:, 2] = (torch.arange(16, device=u.device) + 0.5) / 16 - 0.5
    a, b, sky, first = sim.project(j, u, 0.0, 0.0)
    near = torch.zeros_like(a)
    mid = torch.zeros_like(a)
    for z, f in zip(b, first, strict=True):
        near = near + (1 - near[:, 3:]) * z * f
        mid = mid + (1 - mid[:, 3:]) * z * (1 - f)
    # All training layouts have at most one disparity per side.
    ratio = [v["depth"] / sim.mid[j] for v in sim.items]
    dn = max([0.0] + [x - 1.0 for x in ratio if x > 1])
    dm = max([0.0] + [1.0 - x for x in ratio if x < 1])
    return torch.cat([near, a, mid, sky], 1).mean(0), [dn, dm]


def channel_reduce(t):
    return np.stack([cv2.resize(ch, RES, interpolation=cv2.INTER_AREA) for ch in t.cpu().numpy()])


@torch.no_grad()
def target(sim, row, j, i):
    rng = np.random.default_rng(SEED + 150000 + i * 25 + j)
    positions = crop_locations(row, j, rng)
    choice = (FRAMES.index(j) + i) % len(LENSES)
    rays = samples(64, SEED + 200000 + i * 25 + j).cuda()
    image, weights = integrate(sim, j, rays, choice)
    layers, depth = shutter(sim, j)
    # Linear premultiplied colors and opacities. The final RGB reference
    # follows exactly the same display-space resizing as the dev set.
    linear = channel_reduce(torch.cat([layers, weights], 0))
    image8 = cv2.resize(byte(image), RES, interpolation=cv2.INTER_AREA)
    y = np.concatenate((np.rint(linear.clip(0, 1) * 255).astype("uint8"), image8.transpose(2, 0, 1)))
    return np.stack([y[:, v : v + SIZE, u : u + SIZE] for u, v in positions]), positions, depth, choice


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    rows = read(args.root / "plan.json")
    lib = source(args.assets)
    files = []
    with ThreadPoolExecutor(2) as pool:
        for i in range(args.start, args.stop):
            dest = args.root / "labels" / f"{i:03}.npz"
            if dest.exists():
                continue
            row = rows[i]
            sim = scene(args.assets, row, lib)
            samples_x = [target(sim, row, j, i) for j in FRAMES]
            x, xy, d, lens = zip(*samples_x, strict=True)
            arrays = dict(
                labels=np.stack(x), xy=np.array(xy), gap=np.array(d, dtype="f"), lens=np.array(lens)
            )
            if len(files) > 2:
                files.pop(0).result()
            files.append(pool.submit(write, dest, arrays))
            print(i, round(time.monotonic() - start, 1), flush=True)
        for f in files:
            f.result()
    rec = args.root / f"targets-{args.start:03}-{args.stop:03}.json"
    if not rec.exists():
        dump(
            rec,
            dict(
                start=args.start,
                stop=args.stop,
                crop=SIZE,
                frames=FRAMES,
                views=LENSES,
                subrays=64,
                shutter=16,
            ),
        )


if __name__ == "__main__":
    run(parser().parse_args())
