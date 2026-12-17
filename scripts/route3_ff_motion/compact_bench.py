"""Measure raster scratch memory and check compact projection with the full pupil.

Run in the rendering environment, on the same GPU as the matched camera experiments.
This benchmark starts with cached controls and excludes file IO and encoding.
"""

import json
import time

import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera import NETS, Clip
from route3_ff_motion.camera_report import CODES
from route3_ff_motion.render import Render
from route3_ff_motion.stability import HOME, PREVIOUS
from src.ff_small_splat import SmallSplat

EXAMPLES = {"dog": [24, 34, 35], "swan": [16, 17, 40], "libby": [26, 27, 28], "goat": [10, 18, 19]}
EXTRA = (
    "bear",
    "bmx-trees",
    "camel",
    "dance-twirl",
    "dog-agility",
    "lady-running",
    "mallard-water",
    "scooter-black",
)
CACHE = HOME / "raster"


class Verify:
    def __init__(self, reference, test):
        self.reference = reference
        self.test = test
        self.calls = 0
        self.rays = 0

    def __call__(self, scene, k, focus, offsets, h, w, *, return_alpha):
        args = (scene, k, focus, offsets, h, w)
        expected = self.reference(*args, return_alpha=True)
        actual = self.test(*args, return_alpha=True)
        for ref, x in zip(expected, actual, strict=True):
            if not torch.equal(ref, x):
                raise AssertionError(
                    f"Mismatch {self.calls} shape {tuple(x.shape)} max {float((x - ref).abs().max())}"
                )
        self.calls += 1
        self.rays += len(offsets)
        return actual

    def subdivide(self, depth, tears):
        a = self.reference.subdivide(depth, tears)
        b = self.test.subdivide(depth, tears)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        return a


def frame(renderer, items, r):
    x, m, q, fd, adj = items
    return renderer(x, None, None, m, q, fd, adjacent=adj, strength=r, samples=32, scheme="split")["adaptive"]


def timings(renderer, raster, items):
    renderer.fast = raster
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    results = []
    for args in items:
        results.append(frame(renderer, *args))
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    measures = {
        "s": elapsed,
        "fps": len(items) / elapsed,
        "allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
    }
    print("timings", raster.compact, measures, flush=True)
    return results, measures


@torch.inference_mode()
def run(*, reference=None, output="raster.json"):
    target = HOME / output
    if target.exists():
        raise FileExistsError(target)
    net = Render(
        CACHE, {**NETS, "weights": PREVIOUS / "matched/net.pt"}, ("adaptive",), device_controls=True, prune=True
    )
    reference = SmallSplat(CACHE, compact=False) if reference is None else reference
    packed = SmallSplat(CACHE, compact=True)
    check = Verify(reference, packed)
    net.fast = check
    inputs = []
    total = 0
    for code, frames in list(EXAMPLES.items()) + [(k, [13]) for k in EXTRA] + [(k, [6]) for k in CODES]:
        clip = Clip(code)
        for j in frames:
            args = (clip.frame(j - 1), clip.strength)
            result = frame(net, *args)
            if code in EXAMPLES:
                inputs.append(args)
                path = PREVIOUS / f"show/{code}-{j:03d}.npz"
                if path.exists():
                    with np.load(path) as z:
                        a, b, h, w = z["box"]
                        np.testing.assert_array_equal(result[a : a + h, b : b + w], z["S32"])
            total += 1
        if total in (12, 20, 47):
            print("Checked", total, "frames", check.calls, "batches", check.rays, "views", flush=True)
    assert len(inputs) == 12 and total == 47
    rows = []
    first = None
    for impl in [reference, packed, packed, reference]:
        results, measurement = timings(net, impl, inputs)
        if first is None:
            first = results
        else:
            for a, b in zip(first, results, strict=True):
                np.testing.assert_array_equal(a, b)
        rows.append({"compact": impl.compact, **measurement})
    record = {
        "frames": total,
        "calls_checked": check.calls,
        "views_checked": check.rays,
        "protocol": "47 preselected frames, exact FP32 color and coverage for every projection. Timing on 12 x 720p cached frames with matched S32. CUDA warmed up, host frame decoding and output coding excluded.",
        "timed": EXAMPLES,
        "extra_middle": list(EXTRA),
        "synthetic": len(CODES),
        "measurements": rows,
        "dense_retries": packed.dense_retries,
        "fallbacks": [reference.fallbacks, packed.fallbacks],
    }
    for layout, label in [(True, "compact"), (False, "dense")]:
        data = [r for r in rows if r["compact"] == layout]
        record[label] = {
            "s": float(np.mean([r["s"] for r in data])),
            "allocated_GiB": max(r["allocated_GiB"] for r in data),
            "reserved_GiB": max(r["reserved_GiB"] for r in data),
        }
    print(json.dumps({k: record[k] for k in ("compact", "dense", "dense_retries", "fallbacks")}), flush=True)
    put(target, record)


if __name__ == "__main__":
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run()
