"""Decoder-memory diagnostic on the common swan 25 frames.

Only microbatch the image decoder downstream of VDA's last temporal block.
No shorter temporal window. Check against the already generated 8-bit
controls and subject focus sequence, in a fresh process for each setting.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.movie_inputs import estimate_depth

HOME = ROOT / "outputs/route3-ff-camera-2026-12-17"
PRIOR = HOME.parent / "route3-ff-motion-2026-12-17/e2e/R3"


def profile(n, mode):
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out = HOME / (f"depth-{n}.json" if mode == "standard" else f"depth-{mode}-{n}.json")
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    net, revision = load_video_depth_model()
    if mode != "standard":
        from src.ff_video_memory import memory_mode

        memory_mode(
            net,
            n,
            hidden_batch=32 if mode in ("encoder", "order") else 4,
            deferred=mode in ("deferred", "order"),
        )
    elif n > 4:
        from src.ff_video_memory import split_independent

        split_independent(net, frame_batch=n)
    peaks = {}

    def tracker(name):
        def note(mod, args, value):
            state = [torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30]
            peaks[name] = [max(v, w) for v, w in zip(peaks.get(name, [0.0, 0.0]), state, strict=True)]

        return note

    for key, module in net.named_modules():
        if key.replace("head.base.", "head.") in (
            "pretrained.blocks.23",
            "pretrained.base.blocks.23",
            "head",
            "head.scratch.output_conv2",
            "head.scratch.refinenet1",
            "head.scratch.refinenet2",
            "head.motion_modules.3",
            "head.scratch.output_conv1",
        ):
            module.register_forward_hook(tracker(key))
    if n < 4 and mode == "standard":
        net.head.register_forward_pre_hook(
            lambda mod, args, kw: (args, dict(kw, micro_batch_size=n)), with_kwargs=True
        )
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        p = Path(tmp)
        (p / "input").mkdir()
        for file in (PRIOR / "input").glob("*.png"):
            (p / "input" / file.name).symlink_to(file.resolve(strict=True))
        (p / "track.npz").symlink_to((PRIOR / "track.npz").resolve(strict=True))
        with torch.inference_mode():
            estimate_depth(p, net, revision, 25)
        torch.cuda.synchronize()
        s = json.loads((p / "input/vda.json").read_text())
        s.update(
            n=n,
            mode=mode,
            total=time.monotonic() - start,
            peak=peaks,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
        )
        with np.load(PRIOR / "input/controls.npz") as x, np.load(p / "input/controls.npz") as y:
            for key in x.files:
                d = np.abs(x[key].astype("d") - y[key])
                s[key] = {"max": float(d.max()), "n": int(np.count_nonzero(d)), "mae": float(d.mean())}
        put(out, s)
        print(n, s["reserved"], s["seconds"], s["q"], s["focus"])


@torch.inference_mode()
def compare(code):
    """Paired float, quantized and focus checks on the original 720p clips."""
    from route3_ff_atb import quantize
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    from src.ff_video_memory import defer_high_resolution

    dest = HOME / ("depth-video-" + code + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    folder = HOME.parent / "route3-ff-reveal-2026-12-17/cache" / code
    mask = np.load(folder / "track.npz")["masks"]
    x = np.stack([cv2.imread(str(folder / f"input/{j + 1:05}.png"))[:, :, ::-1] for j in range(len(mask))])
    net, revision = load_video_depth_model()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = {}

    def compute(tag):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        depth, _ = net.infer_video_depth(x, 1, input_size=518, device="cuda", fp32=False)
        torch.cuda.synchronize()
        rows[tag] = {
            "seconds": time.monotonic() - start,
            "allocated": torch.cuda.max_memory_allocated() / 2**30,
            "reserved": torch.cuda.max_memory_reserved() / 2**30,
        }
        q = quantize(depth)
        f = np.array([round(float(z[m].mean() / 255), 5) for z, m in zip(q, mask, strict=True)])
        return depth, q, f

    raw = compute("old")
    defer_high_resolution(net)
    out = compute("deferred")
    with np.load(folder / "input/controls.npz") as baseline:
        for k, y in zip(("q", "focus"), raw[1:], strict=True):
            rows["archived_" + k] = int(np.count_nonzero(baseline[k] != y))
    for key, a, b in zip(("depth", "q", "focus"), raw, out, strict=True):
        v = abs(a.astype("d") - b)
        assert np.isfinite(v).all()
        rows[key] = {"max": float(v.max()), "n": int((v != 0).sum()), "mae": float(v.mean()), "size": v.size}
    rows.update(n=len(x), name=code, revision=revision)
    put(dest, rows)
    print(code, rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", choices=("swan", "goat", "dog", "libby"))
    parser.add_argument("n", type=int, nargs="?", default=4, choices=(1, 2, 4, 8, 16, 32))
    parser.add_argument("--mode", choices=("standard", "deferred", "encoder", "order"), default="standard")
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        profile(args.n, args.mode)
