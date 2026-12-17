"""Compare only the pupil integration around the tracked silhouette.

Use the frozen review's *lossless* frames. The 256-point control changes
only the shutter-layer integral (including the foreground shift). It is a
numerical check on the same scene representation, not real-world truth.
"""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion import render
from route3_ff_motion.full_review import DEST, LABELS, LENGTH, camera, control
from route3_ff_motion.input_aperture_eval import read_input, source
from route3_ff_motion.post_factors import simulator
from src.ff_disparity import RADIUS
from src.ff_input_aperture import single
from src.ff_plate_optics import joint_lens
from src.ff_subject import distance_at, pair


def dense(*args, **options):
    assert options["samples"] == 32 and not options["filter_plate"]
    return joint_lens(*args, **dict(options, samples=256))


def top(mask):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("An empty subject cannot locate a crown")
    v = int(y.min())
    u = int(np.median(x[y <= v + 2]))
    return u, v


def regions(name, dist):
    outside = (dist < -3) & (dist >= -16)
    transition = abs(dist) <= 3
    result = dict(
        outside=outside, rim=transition, inside=dist >= 4, inner=dist >= 16, frame=np.ones_like(outside)
    )
    if name == "swan":
        u, v = top(dist > 0)
        y, x = np.ogrid[: dist.shape[0], : dist.shape[1]]
        zone = (abs(x - u) <= 50) & (y < v + 24)
        neck = (abs(x - u) <= 110) & (y >= v + 80) & (y < v + 175)
        result.update(
            crown=zone & outside, head=zone & transition, neck=neck & transition, neck_inside=neck & (dist >= 4)
        )
    return result


def comparison(arms, region):
    before, after, ref = [x[region].astype("i") for x in arms]
    a = abs(before - ref)
    b = abs(after - ref)
    c = abs(before - after)
    return dict(
        pixels=len(a),
        l1=[int(z.sum()) for z in (a, b, c)],
        sse=[int(np.sum(z * z, dtype=np.int64)) for z in (a, b, c)],
        max_change=int(c.max(initial=0)),
        changed_pixels=int((c > 0).any(-1).sum()),
    )


def summary(scores):
    n = sum(v["pixels"] for v in scores)
    if not n:
        return dict(pixels=0)
    l1 = np.sum([v["l1"] for v in scores], axis=0) / (3 * n)
    mse = np.sum([v["sse"] for v in scores], axis=0) / (3 * n)
    sign = np.array([np.sign(v["l1"][0] - v["l1"][1]) for v in scores if v["pixels"]])
    return dict(
        pixels=n,
        mae=l1.tolist(),
        rmse=np.sqrt(mse).tolist(),
        max_change=max(v["max_change"] for v in scores),
        changed_pixels=sum(v["changed_pixels"] for v in scores),
        wins_losses_ties=[int((sign == j).sum()) for j in (1, -1, 0)],
    )


@torch.inference_mode()
def run(net, name, temp):
    before = time.monotonic()
    folder, q, f, m = source(name)
    assert len(q) == LENGTH[name]
    distance = distance_at(m)
    used, radius = camera(name)
    reports = []
    saves = temp / name
    for j in range(1, len(m) + 1):
        i = j - 1
        raw = read_input(folder, i)
        g, d = control(q[i].astype("f") / 255.0, float(f[i]), m[i], RADIUS, radius, used)
        kw = dict(adjacent=pair(m, i, distance), strength=RADIUS, samples=32, scheme="split")

        def picture(filtered, inputs=(raw, None, None, m[i], d, float(f[i])), options=kw, gate=g):
            y = net(*inputs, filter_plate=filtered, **options)["adaptive"]
            return single(inputs[0][:, :, ::-1], y, used, gate)

        previous = np.load(saves / f"{j:03}-single.npy", mmap_mode="r")
        if j in (1, len(m)):
            np.testing.assert_array_equal(previous, picture(False))
        filtered = picture(True)
        with patch.object(render, "joint_lens", dense):
            reference = picture(False)
        with (saves / f"{j:03}-filter.npy").open("xb") as fp:
            np.save(fp, filtered)
        if name == "swan":
            u, v = top(m[i])
            with (saves / f"{j:03}-reference.npy").open("xb") as fp:
                np.save(fp, reference[v - 68 : v + 48, u - 112 : u + 112])
        masks = regions(name, distance(i))
        reports.append({zone: comparison((previous, filtered, reference), rg) for zone, rg in masks.items()})
        if j == 1 or j % 10 == 0:
            print(name, j, round(time.monotonic() - before, 2), flush=True)
    result = dict(
        seconds=time.monotonic() - before,
        frames=len(reports),
        regions={k: summary([x[k] for x in reports]) for k in reports[0]},
    )
    target = DEST / name / "plate.json"
    if target.exists():
        raise FileExistsError(target)
    put(target, dict(summary=result, frames=reports))
    print(name, result["regions"].get("crown", result["regions"]["outside"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("names", nargs="+", choices=list(LABELS))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = simulator(("adaptive",))
    for name in args.names:
        run(net, name, args.base)


if __name__ == "__main__":
    main()
