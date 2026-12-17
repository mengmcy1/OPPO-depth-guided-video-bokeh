"""Prepare split-by-source synthetic observations using the frozen K96 optics.

The plate prior and controlled disparity are explicit substitutes for the
real v3 and VDA outputs. The foreground colour, alpha and optical reference
are for rendering the input or scoring only. There is no external matte
supervision. All tiling pads are removed before training or scoring.
"""

import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_alpha_score import model
from route3_ff_atb import put
from route3_ff_pupil import render_frame
from route3_ff_track import extend_background

from route3_ff_motion.cache import RUN
from route3_ff_motion.scene import BORDER, SEED, SIDE, create, manifest
from src.ff_alpha import distance, predict
from src.ff_disparity import disparity_surfaces
from src.ff_matte import estimate_silhouette
from src.ff_motion import byte, linear, srgb
from src.ff_small_splat import SmallSplat

DATA = RUN / "shutter"
TILES = 4
WIDTH = SIDE - 2 * BORDER


def mosaic(items):
    array = np.stack(items)
    tiles = int(len(items) ** 0.5)
    assert tiles**2 == len(items)
    shape = array.shape[3:]
    return (
        array.reshape(tiles, tiles, SIDE, SIDE, *shape)
        .swapaxes(1, 2)
        .reshape(tiles * SIDE, tiles * SIDE, *shape)
    )


def core(a, count):
    shape = a.shape[2:]
    n = int(count**0.5)
    tiles = a.reshape(n, SIDE, n, SIDE, *shape).swapaxes(1, 2).reshape(count, SIDE, SIDE, *shape)
    return tiles[:, BORDER:-BORDER, BORDER:-BORDER].copy()


def construct(example, *, depth_ratio=1.25):
    raw, _, _, track, free, _, _ = example
    rgb = linear(raw.astype("f") / 255)
    K = np.array([[800, 0, SIDE / 2], [0, 800, SIDE / 2], [0, 0, 1]], "f")
    lens = float(K[0, 0]) * 0.025 / 1.4
    z = np.ones_like(free)
    initial = {"z": z, "z2": z * depth_ratio, "K": K, "rear": rgb, "tears": np.zeros((4, SIDE, SIDE), bool)}
    f, focus = disparity_surfaces(initial, 0.5 + free / 32, 0.5, 32.0, lens, track)
    extra, _ = extend_background(f, track, rgb, focus, radius_px=12)
    f["z2"] = np.where(track, extra["z2"], f["z2"])
    f["rear"] = np.where(track[..., None], extra["rear"], f["rear"])
    return f, focus, np.clip(distance(track), -120, 120)


def source(row, split, i, bg, depth_ratio=1.25):
    samples = create(row, split, SEED + (0 if split == "dev" else 10000) + i, bg, patches=4)
    return [(example, construct(example, depth_ratio=depth_ratio)) for example in samples]


@torch.inference_mode()
def render(batch, net, fast):
    samples, geo = zip(*batch, strict=True)
    raw, ref, alpha, mask, radius, occ, _ = [
        mosaic(x) if j < 6 else x for j, x in enumerate(zip(*samples, strict=True))
    ]
    fs, focuses, dists = zip(*geo, strict=True)
    k = fs[0]["K"].copy()
    k[:2, 2] = raw.shape[0] / 2.0
    fields = {key: mosaic([x[key] for x in fs]) for key in ("z", "z2", "rear")}
    fields["K"] = k
    fields["tears"] = mosaic([x["tears"].transpose(1, 2, 0) for x in fs]).transpose(2, 0, 1)
    focus = focuses[0]
    assert all(y == focus for y in focuses)
    lens = float(k[0, 0]) * 0.025 / 1.4
    rgb = linear(raw.astype("f") / 255)
    matte = estimate_silhouette(rgb, mask, fields["z"], focus, focus, lens, 0.5)
    exported = {}
    out, _ = render_frame(
        rgb, fields, focus, mask, matte, front_raster=fast, refine_depth=fast.subdivide, exported=exported
    )
    prior = predict(net, raw, mask)
    d = mosaic(dists)
    x = {
        "raw": raw,
        "ref": ref,
        "alpha": alpha,
        "distance": d,
        "model": prior,
        "free": radius,
        "pole": occ,
        "radius": lens * (1 / fields["z"] - 1 / focus),
        "rear_radius": lens * (1 / fields["z2"] - 1 / focus),
        "base": out.cpu().numpy(),
        "rear": exported["rear_image"].cpu().numpy(),
        "plain": exported["before_silhouette"].cpu().numpy(),
    }
    return {key: core(a, len(batch)) for key, a in x.items()}


def streams(fg, bg, split, *, depth_ratio=1.25):
    with ThreadPoolExecutor(6) as pool:
        queue = deque()
        for i, row in enumerate(fg):
            queue.append(pool.submit(source, row, split, i, bg, depth_ratio))
            if len(queue) >= 12:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def check_tiles(batch, net, fast, pack):
    results = []
    for i in range(4):
        single = render([batch[i]], net, fast)
        out = {}
        for key in ("base", "model", "raw", "ref", "distance"):
            a = pack[key][i, 16:-16, 16:-16]
            b = single[key][0, 16:-16, 16:-16]
            if key == "base":
                a, b = byte(srgb(a)), byte(srgb(b))
            err = abs(a.astype("f") - b)
            out[key] = [float(err.mean()), float(err.max())]
        assert out["raw"][1] == out["ref"][1] == 0
        results.append(out)
    return results


def streams_to_data(split):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    fg, bg = manifest()
    dest = DATA / split
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "index.json").exists():
        raise FileExistsError(dest)
    net = model()
    fast = SmallSplat(RUN / "kernel")
    t = time.monotonic()
    pending = []
    index = []

    def output(batch):
        batch_id = len(index) // (TILES * TILES)
        path = dest / f"{batch_id:04}.npz"
        for i, (example, _) in enumerate(batch):
            index.append(dict(example[-1], batch=batch_id, offset_in_file=i))
        if path.exists():
            return
        n = len(batch)
        while len(batch) < TILES * TILES:
            batch.append(batch[-1])
        pack = render(batch, net, fast)
        if split == "dev" and batch_id == 0:
            checks = check_tiles(batch, net, fast, pack)
            print("single vs tiled", checks, flush=True)
            if not (dest / "single.json").exists():
                put(dest / "single.json", checks)
        for key, a in list(pack.items()):
            if not np.isfinite(a).all():
                raise ValueError(key)
            pack[key] = a[:n].astype("float16") if a.dtype != np.uint8 else a[:n]
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, **pack)
        tmp.replace(path)
        if batch_id % 10 == 0:
            print(split, len(index), round(time.monotonic() - t, 2), flush=True)

    for samples in streams(fg[split], bg[split], split):
        pending += samples
        if len(pending) == TILES * TILES:
            output(pending)
            pending = []
    if pending:
        output(pending)
    assert len(index) == len(fg[split]) * 4
    put(dest / "index.json", index)
    stats = {
        "examples": len(index),
        "elapsed": time.monotonic() - t,
        "calls": fast.calls,
        "fallbacks": fast.fallbacks,
    }
    put(dest / "stats.json", stats)
    print(split, stats, flush=True)


def records(split):
    folder = DATA / split
    for p in sorted(folder.glob("[0-9][0-9][0-9][0-9].npz")):
        with np.load(p) as x:
            yield {k: x[k] for k in x.files}


def read(split):
    meta = json.loads((DATA / split / "index.json").read_text())
    i = 0
    for batch in records(split):
        for j in range(len(batch["raw"])):
            yield meta[i], {k: v[j].astype("f") if v.dtype == np.float16 else v[j] for k, v in batch.items()}
            i += 1
    assert i == len(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "train"])
    streams_to_data(p.parse_args().split)
