"""Prospective local-depth study with an inclined, laterally moving foreground.

The reference integrates one shared pupil in the two layers, independent
of the network and Gaussian implementation. On the tilted plane the signed
radius c is affine in the projected source row. Solving y' = y + u_y*c(y')
gives c(y') = c(y)/(1 - u_y*slope). With a static background, averaging
premultiplied subject radiance and opacity over the shutter first is exact.
"""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_alpha_data import RUN as MASKS
from route3_ff_atb import put
from route3_ff_controlled import RADIUS

from route3_ff_motion.cache import RUN
from route3_ff_motion.movies import MOVIE, H, N, W, load_assets
from route3_ff_motion.scene import expose, manifest, shift
from src.ff_motion import byte, srgb

TILT = RUN / "tilt"
SEED = 730217
FOCUS = 0.56
KEYS = [f"tilt-{j:02}" for j in range(11)]


def plan():
    fg, bg = manifest()
    old = json.loads((MOVIE / "plan.json").read_text())
    old_b = {x["bg"] for x in old}
    old_b.update(x["bg"] for x in json.loads((RUN / "shutter/dev/index.json").read_text()))
    old_a = {x["fg"] for x in old}
    available = []
    for row in fg["dev"]:
        if row["asset_id"] in old_a:
            continue
        a = np.load(MASKS / "guides/dev" / (row["asset_id"] + ".npy"))[..., 4]
        y, x = np.nonzero(a >= 128)
        if min(x.min(), y.min(), a.shape[0] - 1 - y.max(), a.shape[1] - 1 - x.max()) > 8:
            available.append(row)
    assert len(available) == len(KEYS)
    backgrounds = [x for x in bg["dev"] if x["asset_id"] not in old_b]
    rng = np.random.default_rng(SEED)
    rng.shuffle(backgrounds)
    records = []
    for i, (code, row) in enumerate(zip(KEYS, available, strict=True)):
        records.append(
            {
                "code": code,
                "fg": row["asset_id"],
                "bg": backgrounds[i]["asset_id"],
                "kind": "tilt",
                "velocity": [((-1) ** i) * (8.0, 16.0, 24.0)[i % 3], 0.0],
                "fraction": 0.55,
                "k": (7.0, 10.0, 13.0)[(2 * i + i // 3) % 3],
                "ro": 0.0,
                "height": 520,
                "seed": SEED + i,
                "edge_radius": (-1) ** (i // 2) * 3.0,
                "samples": 256,
            }
        )
    return records


def integrate(subject, bg, k, coef, center, samples):
    if samples <= 0 or samples % 2 or abs(coef) >= 1:
        raise ValueError("Invalid camera")
    y, x = np.indices((H, W), dtype="f")
    radius = (y - center) * coef
    result = np.zeros_like(bg)
    for i in range(samples // 2):
        r = math.sqrt((i + 0.5) / (samples // 2))
        phi = i * math.pi * (3 - math.sqrt(5))
        for s in [1, -1]:
            u, v = s * r * math.cos(phi), s * r * math.sin(phi)
            c = radius / (1.0 - v * coef)
            a = cv2.remap(subject, x + u * c, y + v * c, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            b = shift(bg, (u * k, v * k))
            result += a[:, :, :3] + (1 - a[:, :, 3:]) * b
    return result / samples


def produce(item):
    row, folder, j, assets, center, slope = item
    path = folder / "frames" / f"{j:03d}.npz"
    if path.exists():
        return
    fg, bg = assets
    v = np.asarray(row["velocity"])
    active = shift(fg, v, j - (N - 1) / 2)
    sharp, _, subject = expose(active, bg, v * row["fraction"], (0, 0), 0.0)
    target = integrate(subject, bg, row["k"], slope, center, row["samples"])
    ids = (active[..., 3] >= 0.5).astype("uint8")
    delta = np.where(ids > 0, (np.arange(H)[:, None] - center) * slope, -row["k"])
    assert delta.min() == -row["k"] and np.max(abs(delta[ids > 0])) < row["k"]
    q = FOCUS + delta / RADIUS
    assert np.isfinite(target).all() and q.min() >= 0 and q.max() <= 1
    temp = path.with_suffix(".part.npz")
    np.savez(
        temp,
        raw=byte(srgb(sharp)),
        ref=byte(srgb(target)),
        subject=subject[..., 3].astype("float16"),
        ids=ids,
        control=np.rint(q * 255).astype("uint8"),
    )
    temp.replace(path)


def generate():
    cv2.setNumThreads(1)
    TILT.mkdir(exist_ok=True)
    index = TILT / "plan.json"
    if not index.exists():
        put(index, plan())
    start = time.monotonic()
    with ThreadPoolExecutor(10) as pool:
        for row in json.loads(index.read_text()):
            folder = TILT / row["code"]
            if (folder / "scene.json").exists():
                continue
            (folder / "frames").mkdir(parents=True, exist_ok=True)
            fg, canvas, _ = load_assets(row)
            bg = canvas[80 : 80 + H, 192 : 192 + W].copy()
            y = np.nonzero(fg[..., 3] > 0.5)[0]
            center = float(y.min() + y.max()) * 0.5
            slope = 2 * row["edge_radius"] / float(y.max() - y.min())
            data = [(row, folder, i, (fg, bg), center, slope) for i in range(N)]
            list(pool.map(produce, data))
            with np.load(folder / "frames/000.npz") as z:
                d = cv2.distanceTransform((z["subject"] > 0.8).astype("uint8"), cv2.DIST_L2, 5)
            assert d.max() > 0
            click = list(map(int, np.unravel_index(d.argmax(), d.shape)[::-1]))
            put(folder / "scene.json", dict(row, click=click, center=center, slope=slope))
            print(row["code"], row["k"], round(slope, 5), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    generate()
