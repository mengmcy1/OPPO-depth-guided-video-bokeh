"""Post-hoc 25-frame depth scale check with the same two 16-frame DP2-L windows.

Validate the official four-frame overlap blend against the already cached prior.
Only the ratio of inverse depths at identical pixels in the shared frames may
change. RGB network outputs, first-frame prompt and all camera commands stay
the same. This two-window experiment is not a drifting long-video chain.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import quantize
from route3_ff_optics.data import dump

from src.ff_video_priors import relative_scale

from .inputs import save
from .more_inputs import COUNT, MORE, codes, controls, read_rgb
from .sizes import load


@torch.inference_mode()
def two_windows(net, transform, data):
    """Keep the official emitted frame order, even for an incomplete second window."""
    from depth_pro_2.streaming import blend_ramp

    first = len(data) - 16
    if not 1 <= first <= 12:
        raise ValueError("This experiment uses exactly two 16-frame windows (17 to 28 total frames)")

    def window(frames):
        shots = net.infer_video((transform(x) for x in frames), window=16, overlap=0, mode="buffered")
        return torch.stack([v["inverse_depth"] for v in shots])

    a, b = window(data[:16]), window(data[first:])
    x, y = a[first:].float().cpu().numpy(), b[: 16 - first].float().cpu().numpy()
    scale = relative_scale(x, y)
    ramp = blend_ramp(4, a)

    def join(ratio):
        second = b * ratio
        bridge = ramp * a[-4:] + (1 - ramp) * second[12 - first : 16 - first]
        return quantize(torch.cat((a[:12], bridge, second[16 - first :])).float().cpu().numpy())

    return join(1.0), join(scale["ratio"]), scale


@torch.inference_mode()
def run(keys):
    net, transform, info = load("dpL")

    if COUNT != 25:
        raise ValueError("Expected 25 frames")
    start = time.monotonic()
    for key in keys:
        root = MORE / key
        path = root / "dpStable.json"
        if path.exists():
            continue
        data = read_rgb(root)

        native, out, scale = two_windows(net, transform, data)
        ref = np.load(root / "dpL.npy", mmap_mode="r")
        error = cv2.absdiff(native.reshape(-1, 1280), ref.reshape(-1, 1280))
        if error.max() > 1 or error.mean() > 1.0e-4:
            raise ValueError((key, int(error.max()), float(error.mean())))
        q = root / "dpStable.npy"
        if q.exists():
            np.testing.assert_array_equal(np.load(q), out)
        else:
            save(q, out)
        _, _, _, far, profile, _, target, curve, _ = controls(key, "dpStable")
        meta = {"start": 5, "end": 21, "far": far, "target": target}
        dest = root / "camera-dpStable.npz"
        if dest.exists():
            with np.load(dest) as archive:
                np.testing.assert_array_equal(archive["q"], profile)
                np.testing.assert_array_equal(archive["focus"], curve)
        else:
            with dest.open("xb") as f:
                np.savez(f, q=profile, focus=curve)
        dump(
            path,
            {
                **info,
                **scale,
                "compared_frames": [10, 11, 12, 13, 14, 15, 16],
                "blended_frames": [13, 14, 15, 16],
                "max_byte": int(error.max()),
                "mae_byte": float(error.mean()),
                "lens": meta,
                "clipped_after": float(np.mean((profile == 0) | (profile == 255))),
            },
        )
        print(
            key,
            round(scale["ratio"], 5),
            int(error.max()),
            round(time.monotonic() - start, 2),
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="+")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(parser.parse_args().clips or codes())
