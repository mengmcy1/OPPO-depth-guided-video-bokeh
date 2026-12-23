"""Independent reference when two real surfaces bracket the focus plane.

Uses only the reserved texture pool of the local depth-step head. Each
texture participates once. Lens settings are paired repeats of a card, not
new observations. Integrate linear premultiplied colors at matched lens
locations, then apply the display transfer once.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import qmc

from src.ff_motion import byte, linear, srgb
from src.ff_video_io import dump

from .stats import read
from .step_cards import GROUPS, ORDER, SIDE, generate

SEED = 70462
# The same positions in the scene serve all three focus settings.
# Front shift = f * gap. Rear shift = (f-1) * gap.
FRONT = (0.32, 0.50, 0.68)
POWER = 9


def expose(front, back, gap, ratio, seed):
    """No proposed depth, mask or render is read in this calculation."""
    rays = qmc.Sobol(2, scramble=True, seed=seed).random_base2(POWER)
    r = np.sqrt(rays[:, 0])
    phi = 2 * np.pi * rays[:, 1]
    total = np.zeros_like(back, dtype="d")

    def shift(layer, v):
        transform = np.float32([[1, 0, v[0]], [0, 1, v[1]]])
        return cv2.warpAffine(
            layer,
            transform,
            (SIDE, SIDE),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    for j, v in enumerate(np.stack([r * np.cos(phi), r * np.sin(phi)], 1) * gap):
        u = shift(front, v * ratio)
        b = shift(back, v * (ratio - 1))
        total += u[:, :, :3] + (1 - u[:, :, 3:]) * b
        if j + 1 == len(rays) // 2:
            half = srgb(total / (j + 1))
    value = srgb(total / len(rays))
    return byte(value), float(np.square(value - half).mean())


def build(inputs):
    dest, row, textures, fields = inputs
    if dest.is_file():
        with np.load(dest) as z:
            return dict(row, stability=z["stability"].tolist())
    rgb, h, _, valid, edge, alpha, offset, radius = fields
    fg, bg = [linear(x[:SIDE, :SIDE].astype("f") / 255) for x in textures]
    if row["within"] % 2:
        fg, bg = 0.36 + 0.62 * fg, 0.62 * bg
    else:
        fg, bg = 0.62 * fg, 0.36 + 0.62 * bg
    if row["kind"] == "false":
        alpha = alpha * 0
    a = alpha[..., None]
    np.testing.assert_allclose(byte(srgb(fg * a + bg * (1 - a))).astype("i"), rgb, atol=1)
    sep = radius * (4 / 3)
    # Express the two depths around the first nominal focus. All camera
    # settings query this one map, with no GT-dependent rescaling per shot.
    height = h * (4 / 3) + sep * FRONT[0]
    reference = []
    check = []
    if row["kind"] not in ("ramp", "texture"):
        for k, f in enumerate(FRONT):
            y, e = expose(np.concatenate([fg * a, a], 2), bg, sep, f, 41310 + row["i"] * 3 + k)
            reference.append(y)
            check.append(e)
    with dest.open("xb") as stream:
        np.savez_compressed(
            stream,
            rgb=rgb,
            guide=height,
            edge=edge,
            valid=valid,
            sep=sep,
            alpha_gt=alpha,
            target=np.asarray(reference, dtype="uint8"),
            stability=check,
        )
    return dict(row, stability=check)


def run(args):
    cv2.setNumThreads(1)
    start = time.monotonic()
    bank = np.load(args.data / "backgrounds.npy", mmap_mode="r")
    ids = read(args.data / "assets.json")["backgrounds"]
    assert len(ids) == len(set(ids)) == len(bank) == 1600
    rng = np.random.default_rng(SEED)
    pairs = rng.permutation(np.arange(1440, 1600)).reshape(-1, 2)
    root = args.out / "cards"
    root.mkdir(exist_ok=True, parents=True)
    count = dict.fromkeys(GROUPS, 0)
    tasks = []
    for i, (kind, pair) in enumerate(zip(ORDER, pairs, strict=True)):
        n = count[kind]
        count[kind] += 1
        v = generate(kind, n, bank[pair], rng)
        row = dict(i=i, kind=kind, within=n, pair=pair.tolist(), gap=v[-1] * 4 / 3, offset=v[-2])
        tasks.append((root / f"{i:02}.npz", row, bank[pair], v))
    with ThreadPoolExecutor(args.workers) as pool:
        rows = []
        for r in pool.map(build, tasks):
            rows.append(r)
            if len(rows) % 8 == 0:
                print(len(rows), round(time.monotonic() - start, 2), flush=True)
    rec = dict(seed=SEED, rays=2**POWER, fractions=FRONT, rows=rows)
    path = root / "plan.json"
    if path.is_file():
        assert read(path) == dict(rec, fractions=list(FRONT))
    else:
        dump(path, rec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    run(cli.parse_args())
