"""Cache neighbour observations without GT. Only the separate audit stage reads references."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.cache import RUN
from route3_ff_motion.occlusion_clips import CODES, KEYS, POINTS, TILTED, files
from src.ff_reveal import observe
from src.ff_subject import distance_at

HOME = RUN.parent / "route3-ff-reveal-2026-12-17"
CATEGORIES = {"flat": KEYS, "tilt": TILTED, "old": CODES + ["horse"], "new": list(POINTS)}
SHAPE = (1024, 576)


def inputs(code):
    root, source, _, _ = files(code)
    real = code not in KEYS and code not in TILTED
    m = np.load(root / "track.npz")["masks"]
    if not real:
        m = np.stack(
            [cv2.resize(a.astype("uint8"), SHAPE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in m]
        )

    @lru_cache(3)
    def raw(j):
        rgb = cv2.imread(str(source / f"input/{j + 1:05d}.png"))
        if not real:
            rgb = cv2.resize(rgb, SHAPE, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    return m, distance_at(m), raw


def run(code, *, verify=False, gap=1):
    start = time.monotonic()
    folder = HOME / ("inputs" if gap == 1 else f"inputs{gap}") / code
    folder.mkdir(exist_ok=True, parents=True)
    if verify and not (folder / "meta.json").exists():
        raise FileNotFoundError(folder)
    if (folder / "meta.json").exists() and not verify:
        return
    masks, distance, raw = inputs(code)
    details = []
    for i in range(len(masks)):
        ns = [(raw(j), distance(j)) for j in (i - gap, i + gap) if 0 <= j < len(masks)]
        v, w, log = observe(raw(i), distance(i), ns)
        # Save an uncompressed observation and its confidence. No reference layers.
        target = folder / f"{i:03}.npy"
        packed = np.dstack([v, np.rint(255 * w).astype("uint8")])
        if verify and not target.exists():
            raise FileNotFoundError(target)
        if not target.exists():
            np.save(target, packed)
        else:
            np.testing.assert_array_equal(packed, np.load(target))
        strip = abs(distance(i)) <= 12
        details.append({"warps": log, "confidence": float(w[strip].mean()) if strip.any() else 0.0})
    if not verify:
        put(
            folder / "meta.json",
            {"observations": details, "n": len(masks), "elapsed": time.monotonic() - start},
        )
    print(
        code,
        len(masks),
        round(np.mean([r["confidence"] for r in details]), 3),
        round(time.monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope", nargs="+", choices=CATEGORIES)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--gaps", type=int, nargs="+", choices=[1, 2, 3], default=[1])
    a = p.parse_args()
    cv2.setNumThreads(1)
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda job: run(job[0], gap=job[1], verify=a.verify),
                [(code, gap) for name in a.scope for code in CATEGORIES[name] for gap in a.gaps],
            )
        )
    print("elapsed", time.monotonic() - start)
