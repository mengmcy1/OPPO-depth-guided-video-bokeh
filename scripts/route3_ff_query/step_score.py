"""Independent inspection of the rock tests. No detector uses the traced contour.

Report crossing jitter together with transition width and failure rate. The
roughness of a real edge is not ground truth. No tuning to an ATB target.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .davis_score import temporal
from .halo_trace import REF_Y, luma
from .motion_variants import PRIORS, read_frames
from .stats import read


def crossing(profiles, fraction):
    """Interpolated near-to-far crossing closest to the original RGB edge."""
    left = np.median(profiles[:, :5], 1)
    right = np.median(profiles[:, -5:], 1)
    baseline = right + fraction * (left - right)
    x = profiles - baseline[:, None]
    valid = (x[:, :-1] >= 0) & (x[:, 1:] < 0)
    offset = (profiles.shape[1] - 1) // 2
    t = np.arange(-offset, offset) + x[:, :-1] / np.maximum(x[:, :-1] - x[:, 1:], 1.0e-4)
    index = np.argmin(np.where(valid, abs(t + 0.5), np.inf), axis=1)
    chosen = t[np.arange(len(t)), index]
    return chosen, valid.any(1) & (left - right > 20.0) & (abs(chosen + 0.5) < 5.0)


def roughness(image, edge, eligible):
    """For three neighboring rows, measure the change in the crossing slope."""
    ys = np.arange(434 - REF_Y, 520 - REF_Y)
    samples = image[ys[:, None], edge[:, None] + np.arange(-10, 11)]
    x, valid = crossing(samples, 0.5)
    a, ca = crossing(samples, 0.8)
    b, cb = crossing(samples, 0.2)
    ok = valid & eligible
    triples = ok[:-2] & ok[1:-1] & ok[2:]
    width = ok & ca & cb & (b > a)
    inverse = np.maximum(np.diff(samples[:, 7:14], axis=1), 0).sum(1)

    def count(z):
        return [float(z.sum()), int(z.size)]

    return (
        {
            "kink_px": count(abs(np.diff(x, n=2))[triples]),
            "width_px": count((b - a)[width]),
            "reverse": count(inverse[ok]),
            "missing": [int((eligible & ~valid).sum()), int(eligible.sum())],
        },
        x,
        ok,
    )


def summarize(values):
    sums = {}
    for d in values:
        for name, arms in d.items():
            for key, pair in arms.items():
                sums.setdefault(name, {}).setdefault(key, np.zeros(2, dtype="d"))
                sums[name][key] += pair
    return {k: {m: float(v[0] / v[1]) if v[1] > 0 else None for m, v in d.items()} for k, d in sums.items()}


def mean(a, valid):
    return [float(a[valid].sum(dtype="d")), int(valid.sum())]


def picture(root, j):
    return read_frames(root / f"{j:05}.npz")


def gather(args, p, j):
    root = args.real / p / "goat"
    frame = picture(root, j)
    pred = {"input": frame["off"], "original": frame["after"]}
    pred["atb"] = cv2.imread(str(args.real / "atb" / p / "goat" / f"{j:05}.png"))[:, :, ::-1]
    maps = {}
    for exp in args.pred:
        with np.load(exp / p / "goat" / f"{j:05}.npz") as data:
            for key in data.files:
                a = data[key]
                if a.ndim == 2:
                    maps[key] = a
                else:
                    if key in pred:
                        np.testing.assert_array_equal(pred[key], frame["after"] + a)
                    pred[key] = frame["after"] + a
    return pred, maps


def video(args, p, loader=gather):
    prior = []
    previous = None
    for j in range(25):
        preds, maps = loader(args, p, j)
        row = read(args.rays / f"{j + 1:02}/{p}.json")
        h, w = row["top"], row["left"]
        crop = np.s_[h : h + 180, w : w + 260]
        with np.load(args.rays / f"{j + 1:02}/{p}-inputs.npz") as a:
            np.testing.assert_array_equal(a["raw"], preds["input"][crop])
            offset = a["offset"]
            valid = a["row"]
        gray = {k: luma(a) for k, a in preds.items()}
        with np.load(args.rays / f"{j + 1:02}/{p}-one.npz") as a:
            np.testing.assert_array_equal(a["normal"], preds["original"][crop])
            gray["diagnostic"] = gray["original"].copy()
            gray["diagnostic"][crop] = luma(a["redirect"])
        strip = {}
        for key, left, right in (("inner", -7, -3), ("edge", -2, 2), ("outer", 3, 6), ("away", 17, 23)):
            band = np.zeros(gray["input"].shape, bool)
            band[crop] = valid & (offset >= left) & (offset <= right)
            strip[key] = band
        ys = np.arange(434 - REF_Y, 520 - REF_Y)
        edge = np.argmax(offset[ys] == 0, axis=1)
        raw_prof = gray["input"][crop][ys[:, None], edge[:, None] + np.arange(-10, 11)]
        # Independent of evaluated prediction. Exclude ambiguous low-contrast rows.
        selected = np.median(raw_prof[:, :5], 1) - np.median(raw_prof[:, -5:], 1) >= 50
        positions = {}
        result = {}
        high = {}
        for k, a in gray.items():
            desc, x, ok = roughness(a[crop], edge, selected)
            positions[k] = (x, ok)
            result[k] = {**desc, **{name: mean(a, m) for name, m in strip.items()}}
            high[k] = abs(a - cv2.GaussianBlur(a, (0, 0), 1.15))
            for zone in ("inner", "edge", "outer"):
                result[k]["detail_" + zone] = mean(high[k], strip[zone])
        # Same-row check as an alternative to comparing different valid subsets.
        joint = np.logical_and.reduce([v[1] for v in positions.values()])
        for k, (x, _) in positions.items():
            result[k]["paired_kink"] = mean(abs(np.diff(x, n=2)), joint[2:] & joint[:-2] & joint[1:-1])
            result[k]["paired_position"] = mean(abs(x - positions["input"][0]), joint)
        result["support"] = {k: mean(v.astype("f") / 255, strip["edge"]) for k, v in maps.items()}
        result["support"]["near_donor"] = mean(maps["donor"].astype("f") / 255, strip["inner"])
        if previous is not None:
            old, areas = previous
            uv, consistent = temporal(
                old["input"].round().astype("uint8"), gray["input"].round().astype("uint8")
            )

            def warp(u):
                return cv2.remap(u, uv, None, cv2.INTER_LINEAR)

            for zone in ("edge", "outer"):
                both = consistent & areas[zone] & (warp(strip[zone].astype("f")) > 0.99)
                for k in gray:
                    delta = old[k] - warp(gray[k])
                    input_change = old["input"] - warp(gray["input"])
                    result[k]["warp_" + zone] = mean(abs(delta), both)
                    result[k]["residual_" + zone] = mean(abs(delta - input_change), both)
        previous = gray, strip
        prior.append(result)
    output = summarize(prior)

    def step(arm):
        return arm["outer"] - arm["away"]

    for k in output:
        if k != "support":
            output[k]["excess_vs_atb"] = step(output[k]) - step(output["atb"])
    dump(args.out / (p + ".json"), prior)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "rays", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pred", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    summary = {}
    for p in PRIORS:
        summary[p] = video(args, p)
        print(p, flush=True)
    dump(args.out / "summary.json", summary)
