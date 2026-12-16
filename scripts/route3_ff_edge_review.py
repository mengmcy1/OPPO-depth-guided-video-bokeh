"""Diagnostic for the rim of a tracked subject. Only full-resolution 720p arrays enter the renderer."""

import argparse
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT
from route3_ff_atb_review import POST_X
from route3_ff_controlled import RADIUS
from route3_ff_pupil import DEST, encode, inputs, render_frame

from src.ff_pupil import rim_protection, supported_protection

EDGE = DEST / "rim"
# 1-based. Sensor crops for the review and a margin for the aperture integral.
WINDOWS = {
    "dog": [(13, 17, (248, 313, 210, 203)), (23, 25, (190, 560, 228, 176)), (33, 35, (274, 466, 201, 192))],
    "goat": [(17, 21, (158, 741, 187, 235))],
    "swan": [(15, 17, (67, 596, 319, 288))],
    "libby": [(26, 28, (345, 0, 192, 216))],
}


def relax(fields, matte, mask, focus, unclamped, gray, mode):
    dist, detail = rim_protection(gray, mask)
    adaptive = mode in ("texture", "bounded")
    keep = detail if adaptive else np.zeros_like(dist)
    if mode == "bounded":
        keep = supported_protection(keep, unclamped)
    w = np.clip((6 - dist) / 5, 0, 1) * (1 - keep) * mask
    if mode == "nomatte":
        return fields, None
    lens = fields["K"][0, 0] * 0.025 / 1.4
    delta = (1 / fields["z"] - 1 / focus) * lens
    radius = delta + w * (unclamped - delta)
    z = np.where(w > 0, 1 / (1 / focus + radius / lens), fields["z"]).astype("f")
    f = dict(fields, z=z, z2=np.maximum(fields["z2"], z))
    if mode == "both":
        matte = None
    elif adaptive and matte is not None:
        matte = replace(matte, confidence=matte.confidence * keep)
    return f, matte


@torch.inference_mode()
def run(code, bounded=False):
    root = (EDGE / "bounded" / code) if bounded else EDGE / code
    root.mkdir(parents=True)
    boxes = {j: box for first, last, box in WINDOWS[code] for j in range(first, last + 1)}
    with np.load(OUT / code / "input/controls.npz") as c:
        q, focus_q = c["q"], c["focus"]
    for i, rgb, f, focus, mask, matte in inputs(code, boxes):
        j = i + 1
        y, x, h, w = boxes[j]
        if code == "libby":
            x = POST_X[j - 23] - w // 2
        margin = 32
        crop = (y - margin, x - margin, h + 2 * margin, w + 2 * margin)
        region = np.s_[y : y + h, x : x + w]
        interior = np.s_[margin:-margin, margin:-margin]
        raw = cv2.imread(str(OUT / code / f"input/{j:05d}.png"))[:, :, ::-1]
        gray = cv2.cvtColor(raw.astype("f"), cv2.COLOR_RGB2GRAY)
        ref = cv2.imread(str(OUT / code / f"atb/{j:05d}.png"))
        ref = cv2.resize(ref, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        original = (q[i].astype("f") / 255 - float(focus_q[i])) * RADIUS
        inp, keep = rim_protection(gray, mask)
        out = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
        data = {
            "raw": raw[region],
            "atb": ref[region],
            "distance": (inp - out)[region],
            "keep": keep[region],
            "box": [y, x, h, w],
            "unprotected": original[region],
        }
        modes = ["hq", "texture", "both"]
        if j in (14, 16, 24, 34) and code == "dog" or j == 18 and code == "goat":
            modes += ["nomatte", "rim"]
        if bounded:
            modes = ["bounded"]
            data = {}
        for mode in modes:
            fields, sil = (f, matte) if mode == "hq" else relax(f, matte, mask, focus, original, gray, mode)
            value, _ = render_frame(rgb, fields, focus, mask, sil, crop=crop)
            data[mode] = encode(value[interior])
        np.savez(root / f"{j:02d}.npz", **data)
        print(code, j, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=WINDOWS)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    parser.add_argument("--bounded", action="store_true")
    args = parser.parse_args()
    run(args.code, args.bounded)
