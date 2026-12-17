"""Compare bright speckle changes at matching *rock* positions.

Estimate one similarity transform per horizontal zone and pair using
only textured, near-focus stone in the input. Background motion and depth
errors are not ground truth. No motion estimate enters rendering.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.full_review import DEST, LENGTH, camera, control, views
from route3_ff_motion.input_aperture_eval import source
from route3_ff_motion.stone_review import NAME, STONES, bright, gray, outside
from src.ff_disparity import RADIUS


def align(first, second, allowed):
    initial = cv2.goodFeaturesToTrack(first, 350, 0.004, 6, mask=allowed.astype("uint8"), blockSize=5)
    if initial is None or len(initial) < 6:
        return None

    def lk(a, b, x):
        return cv2.calcOpticalFlowPyrLK(a, b, x, None, winSize=(19, 19), maxLevel=3)

    y, ok, _ = lk(first, second, initial)
    check, ok2, _ = lk(second, first, y)
    mask = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(check - initial, axis=-1)[:, 0] <= 0.75)
    p = initial[mask, 0]
    q = y[mask, 0]
    if len(p) < 6:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=1.25)
    if matrix is None or inliers.sum() < 6:
        return None
    err = np.linalg.norm(p @ matrix[:, :2].T + matrix[:, 2] - q, axis=1)
    return matrix, int(inliers.sum()), float(np.median(err[inliers[:, 0] > 0]))


def observation(base, frame, source, arms):
    q, f, m = source
    used, radius = camera(NAME)
    g, d = control(q[frame - 1].astype("f") / 255, float(f[frame - 1]), m[frame - 1], RADIUS, radius, used)
    coc = RADIUS * (d - float(f[frame - 1]))
    coc[m[frame - 1]] = coc[m[frame - 1]].clip(-0.5, 0.5)
    zone = outside(coc, m[frame - 1])
    stone = (abs(coc) <= 3) & ~m[frame - 1]
    stone = cv2.erode(stone.astype("uint8"), np.ones((13, 13), "uint8")) > 0
    images = views(NAME, frame, base)
    images.update({k: np.load(base / NAME / f"{frame:03}-{k}.npy", mmap_mode="r") for k in arms})
    result = {}
    for k, v in images.items():
        if k in ("raw", "S32"):
            continue
        b = bright(v).astype("f")
        # Nonlinear residual on the native grid before interpolating for motion.
        result[k] = np.stack((np.maximum(b - 10, 0), abs(b), gray(v)), axis=2)
    return gray(images["raw"]), stone, zone, result


def measure(prev, cur):
    a, rock, za, va = prev
    b, _, zb, vb = cur
    y, x = np.ogrid[: len(a), : a.shape[1]]
    out = {}
    for name, (lo, hi) in STONES.items():
        area = (x >= lo) & (x < hi) & (y >= 300)
        aligner = align(a, b, rock & area)
        if aligner is None:
            out[name] = None
            continue
        mat, count, med = aligner

        def warp(im, transform=mat):
            return cv2.warpAffine(im, transform, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR)

        ok = area & zb & (warp(za.astype("f")) > 0.999)
        scores = {}
        for key in va:
            e = vb[key][ok].astype("d") - warp(va[key])[ok]
            scores[key] = dict(sse=(e * e).sum(0).tolist(), distance=abs(e).sum(0).tolist())
        out[name] = dict(inliers=count, residual=med, transform=mat.tolist(), n=int(ok.sum()), scores=scores)
    return out


def summary(groups):
    elements = [v for v in groups if v is not None]
    n = sum(e["n"] for e in elements)
    if n <= 0:
        return dict(pairs=0)
    return dict(
        pairs=len(elements),
        samples=n,
        median_fit=float(np.median([v["residual"] for v in elements])),
        min_inliers=min(v["inliers"] for v in elements),
        rms={
            k: np.sqrt(np.sum([z["scores"][k]["sse"] for z in elements], 0) / n).tolist()
            for k in elements[0]["scores"]
        },
        mae={
            k: (np.sum([z["scores"][k]["distance"] for z in elements], 0) / n).tolist()
            for k in elements[0]["scores"]
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("temp", type=Path)
    p.add_argument("tag")
    p.add_argument("arms", nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    obs = source(NAME)[1:]
    rows = []
    prev = observation(args.temp, 1, obs, args.arms)
    for j in range(2, LENGTH[NAME] + 1):
        current = observation(args.temp, j, obs, args.arms)
        rows.append(measure(prev, current))
        prev = current
    result = {name: summary([r[name] for r in rows]) for name in STONES}
    result["all"] = summary([v for r in rows for v in r.values()])
    path = DEST / NAME / f"temporal-{args.tag}.json"
    if path.exists():
        raise FileExistsError(path)
    put(path, dict(summary=result, rows=rows))
    for k, v in result.items():
        print(k, v.get("pairs"), v.get("median_fit"), {t: round(s[0], 3) for t, s in v.get("rms", {}).items()})


if __name__ == "__main__":
    main()
