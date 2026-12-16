"""Training-only examples for a second surface *behind* a tracked subject.

Independent from the two paired background/foreground development studies.
Uses direct optical layer supervision. No photometric targets are ever
supplied as inputs to the field head.
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.cache import RUN
from route3_ff_motion.scene import (
    SIDE,
    background_patch,
    expose,
    manifest,
    prepare,
    shift,
)
from src.ff_alpha import distance
from src.ff_motion import byte, srgb

DEST = RUN / "occlusion"
SEED = 231017
CROP = 144


def assets(job):
    i, fg, bg = job
    rgba, track, iou, x, y = prepare(fg, "train")
    rng = np.random.default_rng(SEED + i)
    h = SIDE // 2
    yy, xx = np.indices((SIDE, SIDE), dtype="f") - h
    records = []
    for variant in range(6):
        item = int(rng.integers(len(x)))
        j, k = np.clip([x[item], y[item]], h, np.array(track.shape[::-1]) - h)
        sl = np.s_[k - h : k + h, j - h : j + h]
        obj = rgba[sl].copy()
        m = track[sl].copy()
        if iou < 0.6 or rng.random() < 0.3:
            m = cv2.GaussianBlur(obj[..., 3], (0, 0), rng.uniform(0.6, 4)) > rng.uniform(0.3, 0.7)
        m = distance(m) > rng.uniform(-3.0, 3.0)
        eye = distance(m).clip(-24.0, 24.0)
        near, far = [background_patch(bg[int(rng.integers(len(bg)))], rng) for _ in range(2)]
        theta = rng.uniform(-np.pi, np.pi)
        u = xx * math.cos(theta) + yy * math.sin(theta)
        v = -xx * math.sin(theta) + yy * math.cos(theta)
        where = u + rng.uniform(-22.0, 22.0)
        if variant in [1, 3, 4]:
            where = abs(where) - rng.uniform(3.0, 23.0)
        if variant in [2, 3]:
            where += rng.uniform(-0.009, 0.009) * v**2
        layer = (0.5 - where).clip(0, 1)
        radius = rng.uniform(5, 18)
        step = variant < 4
        inner = rng.uniform(0.7, radius - 2) if step else radius
        mixed = layer[..., None] * near + (1 - layer[..., None]) * far
        if variant == 5:
            mixed = far
        if not step:
            layer[:] = 0
            far = mixed
        direction = rng.uniform(0, 2 * np.pi)
        speed = rng.uniform(0.0, 18.0)
        motion = speed * np.array([math.sin(direction), math.cos(direction)])
        raw, _, shutter = expose(obj, mixed, motion, (0, 0), 0)

        def distort(x):
            off = rng.uniform(-3, 3, 2)
            sigma = rng.uniform(0.55, 4.5)
            return cv2.GaussianBlur(shift(x, off), (0, 0), sigma)

        fg_a = distort(shutter[..., 3])
        near_a = distort(layer)
        zero = fg_a * rng.uniform(-2.0, 2.0)
        q = zero - (1 - fg_a) * (near_a * inner + (1 - near_a) * radius)
        if rng.random() < 0.55:
            q += rng.uniform(-0.8, 0.8) * u / 64.0
        q = np.rint(q * 10.0) / 10.0
        data = np.dstack(
            (
                byte(srgb(raw)),
                eye,
                q,
                layer,
                byte(srgb(far)),
                np.full_like(layer, inner),
                np.full_like(layer, radius),
            )
        )
        offset = (SIDE - CROP) // 2
        records.append(data[offset:-offset, offset:-offset].astype("float16"))
    return np.stack(records)


def create():
    cv2.setNumThreads(1)
    front, back = manifest()
    jobs = [(i, row, back["train"]) for i, row in enumerate(front["train"])]
    folder = DEST / "inputs"
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    count = 0
    with ThreadPoolExecutor(8) as pool:
        for k in range(0, len(jobs), 6):
            dest = folder / f"{k // 6:03d}.npy"
            if dest.exists():
                count += len(np.load(dest, mmap_mode="r"))
                continue
            array = np.concatenate(list(pool.map(assets, jobs[k : k + 6])))
            assert np.isfinite(array).all() and array.shape[1:] == (144, 144, 11)
            temp = dest.with_suffix(".part.npy")
            np.save(temp, array)
            temp.replace(dest)
            count += len(array)
            if not k % 60:
                print(count, round(time.monotonic() - start, 2), flush=True)
    assert count == 717 * 6
    put(DEST / "data.json", {"seed": SEED, "n": count, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    create()
