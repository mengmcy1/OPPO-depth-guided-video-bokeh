"""Independent red/white seam check for the slalom example.

Only measurement uses the paint colors. A line profile in the interior of
a visible post is compared with locally disk-integrated sensor RGB. Ignore
occluded, narrow and incomplete observations. This is a diagnostic of the
delivered blur, not a real optical ground truth.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from route3_ff_motion.scene import disk_kernel

from src.ff_motion import linear
from src.ff_video_io import dump

from .motion_variants import PRIORS
from .pole_review import NAME, centers, load
from .stats import read

RADII = np.arange(0.0, 10.01, 0.25)


def seam(rgb, center):
    # Search the stripe band on the 576p sensor. No output or estimated depth enters the choice.
    r, g, b = rgb.astype("f").transpose(2, 0, 1)
    red = (r > 85) & (r - g > 62) & (r - b > 50)
    white = (np.minimum(np.minimum(r, g), b) > 160) & (abs(r - g) < 55)
    stripe = cv2.blur(red.astype("f"), (5, 11)) > 0.90
    bright = cv2.blur(white.astype("f"), (5, 11)) > 0.84
    y0 = np.arange(185, 360)
    x0 = np.arange(max(16, center - 26), min(rgb.shape[1] - 16, center + 26))
    if not len(x0):
        return
    candidates = stripe[y0[:, None] + 11, x0] & bright[y0[:, None] - 11, x0]
    core = (cv2.blur(red.astype("f"), (1, 9)) > 0.81) & np.roll(
        cv2.blur(white.astype("f"), (1, 9)) > 0.81, 20, 0
    )
    widths = candidates.sum(1)
    if widths.max() < 13:
        return
    y = int(np.median(y0[widths >= 0.85 * widths.max()]))
    left, right = np.where(np.diff(np.pad(core[y + 10, x0].astype("i"), 1)) != 0)[0].reshape(-1, 2).T
    if not len(left):
        return
    i = (right - left).argmax()
    if right[i] - left[i] < 16:
        return
    x = int(round(np.mean(x0[left[i] : right[i]])))
    if abs(x - center) > 12:
        return
    # Locate the chroma transition in the reference sensor for the axial band.
    ydiff = g[y - 7 : y + 8, x - 2 : x + 3].mean(1)
    y = y - 7 + int(np.diff(ydiff).argmin()) + 1
    if ydiff.max() - ydiff.min() < 120:
        return
    return y, x


def analyze(pictures, idx, p, j, x):
    point = seam(pictures["raw"], x)
    if point is None:
        return None
    y, x0 = point
    roi = np.s_[y - 24 : y + 25, x0 - 14 : x0 + 15]
    profile = np.s_[12:37, 13:16]
    raw = linear(pictures["raw"][roi].astype("f") / 255.0)
    samples = [raw[profile]]
    for r in RADII[1:]:
        samples.append(cv2.filter2D(raw, -1, disk_kernel(r))[profile])
    bank = np.stack(samples)
    # Read depth at the undisturbed, upper section independently of the color fit.
    g = idx["guide"][100:195, x - 2 : x + 3].astype("f") / 256.0
    z = float(np.median(g))
    if np.std(g) > 2.5:
        return None
    out = dict(p=p, frame=j + 1, x=x0, y=y, upper=z)
    out["fit"] = {}
    for name, im in pictures.items():
        target = linear(im[roi].astype("f") / 255.0)[profile]
        error = np.square(bank - target).mean((1, 2, 3))
        i = int(error.argmin())
        out["fit"][name] = dict(radius=RADII[i], residual=float(error[i]))
    return out


def audit(root):
    results = {}
    for p in PRIORS:
        records = []
        axes = centers(read(root / f"series/{NAME}/{p}/summary.json"))
        for j in range(25):
            images = load(root, p, j)
            with np.load(root / f"trace/{NAME}/{p}/{j:05}.npz") as idx:
                for n, x in enumerate(axes[j][:3]):
                    m = analyze(images, idx, p, j, x)
                    if m is not None:
                        m["post"] = n + 1
                        records.append(m)
        dump(root / ("seams-" + p + ".json"), records)
        summary = {}
        for name in records[0]["fit"]:
            current = {(r["post"], r["frame"]): r["fit"][name]["radius"] for r in records}
            error = [abs(v - abs(r["upper"])) for v, r in zip(current.values(), records, strict=True)]
            delta = [abs(v - current[i, j - 1]) for (i, j), v in current.items() if (i, j - 1) in current]
            summary[name] = dict(
                n=len(records),
                pairs=len(delta),
                median=float(np.median(list(current.values()))),
                fit_residual_median=float(np.median([r["fit"][name]["residual"] for r in records])),
                median_gap=float(np.median(error)),
                p90_gap=float(np.percentile(error, 90)),
                median_step=float(np.median(delta)),
                p90_step=float(np.percentile(delta, 90)),
                jumps_above_3=int((np.asarray(delta) > 3).sum()),
            )
        results[p] = summary
    dump(root / "seams.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    cv2.setNumThreads(1)
    audit(p.parse_args().root)
