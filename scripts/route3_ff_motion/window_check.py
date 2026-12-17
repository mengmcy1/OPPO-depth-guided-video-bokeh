"""Elementwise checks against the project's pinned VDA on real video prefixes."""

import json
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put, quantize

from route3_ff_motion.camera_report import HOME as PREVIOUS
from src.ff_video_memory import defer_high_resolution
from src.ff_video_windows import starts, video_depth

HOME = PREVIOUS.parent / "route3-ff-stability-2026-12-17" / "windows"
PREFIXES = [22, 23, 24, 25, 26, 32, 33, 44, 45, 46, 47, 48, 50]


def data(code):
    folder = HOME.parents[1] / "route3-ff-reveal-2026-12-17/cache" / code
    with np.load(folder / "track.npz") as a:
        mask = a["masks"]
    frames = np.stack([cv2.imread(str(folder / f"input/{i + 1:05}.png"))[:, :, ::-1] for i in range(len(mask))])
    return frames, mask


@torch.inference_mode()
def compare(net, frames, masks, code):
    path = HOME / (code + ".json")
    if path.exists():
        ref = json.loads(path.read_text())
        assert ref["n"] == len(frames)
        return
    n, h, w, _ = frames.shape

    def measure(trim):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        if trim:
            result = video_depth(net, frames)
        else:
            result, _ = net.infer_video_depth(frames, 1, input_size=518, device="cuda", fp32=False)
        torch.cuda.synchronize()
        cost = time.monotonic() - start
        q = quantize(result)
        valid = masks.any(axis=(1, 2))
        means = [z[m].mean() / 255.0 for z, m in zip(q, masks, strict=True) if m.any()]
        focus = np.array(
            [round(float(t), 5) for t in np.interp(np.arange(len(q)), np.flatnonzero(valid), means)]
        )
        return (result, q, focus), {
            "time": cost,
            "reserved_GiB": float(torch.cuda.max_memory_reserved() / 2**30),
        }

    a, r = measure(False)
    b, s = measure(True)
    stats = {}
    for k, x, y in zip(("floating", "quantized", "focus"), a, b, strict=True):
        assert x.shape == y.shape and np.isfinite(y).all()
        stats[k] = [
            int(np.count_nonzero(x != y)),
            float(np.max(abs(np.subtract(x, y, dtype=np.result_type(x.dtype, y.dtype, np.float32))))),
        ]
    doc = {
        "name": code,
        "n": n,
        "shape": [w, h],
        "original_count": len(range(0, n, 22)),
        "new_count": len(starts(n)),
        "original": r,
        "new": s,
        "differences": stats,
    }
    print(code, doc, flush=True)
    assert all(row == [0, 0.0] for row in stats.values())
    put(path, doc)


if __name__ == "__main__":
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    HOME.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net, revision = load_video_depth_model()
    defer_high_resolution(net)
    rgb, mask = data("swan")
    for length in PREFIXES:
        assert len(rgb) >= length
        compare(net, rgb[:length], mask[:length], f"swan-{length:02}")
    del rgb, mask
    for code in ("dog", "goat", "libby"):
        compare(net, *data(code), code)
