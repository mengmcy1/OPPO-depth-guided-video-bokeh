"""Matched RGB8 ablations on the given-disparity proxy. Scores never affect the network.

The 20-clip subset is exactly the 4 + 16 videos scored in full before this project.
On the other 180 we also score the 24 frames not seen in the previous single-frame audit.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_optics.data import dump

from .planes import ARCHIVE, WORK, videos

HISTORICAL = tuple(
    f"repro_{j:03}" for j in (4, 6, 3, 0, 1, 2, 5, 7, 8, 9, 11, 13, 16, 17, 19, 21, 22, 23, 24, 25)
)


def region_sums(truth, pred, flags):
    if pred.shape != truth.shape or pred.dtype != np.uint8:
        raise ValueError(pred.shape)
    n, h, w = truth.shape[:3]
    sse = np.zeros((n, len(flags) + 1), np.int64)
    mae = 0
    prev = None
    for j in range(n):
        r = np.subtract(pred[j], truth[j], dtype="i2")
        res = np.einsum("hwc,hwc->hw", r, r, dtype="i4")
        sse[j, 0] = res.sum()
        for i, a in enumerate(flags.values(), 1):
            sse[j, i] = res.sum(where=a[j])
        if prev is not None:
            mae += abs(r - prev).sum()
        prev = r
    mask = np.arange(n) != 12
    regions = {"full": [int(n * h * w), int(sse[:, 0].sum())]}
    for k, name in enumerate(flags, 1):
        regions[name] = [int(flags[name].sum()), int(sse[:, k].sum())]
    regions["noncentral"] = [int(mask.sum() * h * w), int(sse[mask, 0].sum())]

    def psnr(px, err):
        return -10.0 * np.log10(err / (3 * 255**2 * px)) if px and err else None

    return {
        "sums": regions,
        "psnr": {k: psnr(*val) for k, val in regions.items()},
        "rm": float(mae / ((n - 1) * h * w * 3 * 255)),
    }


def evaluate(name, args):
    dest = WORK / "regional" / args.group / (name + ".json")
    if dest.is_file():
        assert json.loads(dest.read_text())["spec"] == vars(args)
        return
    root = ARCHIVE / name
    cmd = json.loads((root / "pred_any2bokeh/input_check.json").read_text())
    k = cmd["K"]
    paths = sorted((root / "disparity").glob("*_zf_*.png"))
    focus = np.array([float(p.stem.split("_zf_")[-1]) for p in paths], "f")
    masks = {"boundary": [], "sharp": [], "defocused": [], "inside": []}
    for p, f in zip(paths, focus, strict=True):
        q = cv2.imread(str(p), 0)
        edge = cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((5, 5), "uint8")) > 0
        pin = abs(q.astype("f") / 255 - f) * k <= 1.0
        masks["boundary"].append(edge)
        masks["sharp"].append(pin & ~edge)
        masks["defocused"].append(~pin & ~edge)
        near = cv2.erode(q, np.ones((5, 5), "uint8")) < q
        masks["inside"].append(near & edge)
    flags = {key: np.stack(val) for key, val in masks.items()}
    assert (flags["boundary"].astype("i") + flags["sharp"] + flags["defocused"] == 1).all()

    def frames(folder):
        return np.stack([cv2.imread(str(root / folder / f"{j:05}.png"))[:, :, ::-1] for j in range(25)])

    truth = frames("gt_mpib_public_srgb")
    values = {}
    for key in args.arms:
        if key == "ATB":
            images = frames("pred_any2bokeh")
        else:
            file = key.replace(":", "-") + ".npy"
            src = WORK / "renders" / name / file
            if args.subset and not src.is_file():
                src = WORK / "pilot" / args.group / name / file
            images = np.load(src, mmap_mode="r")
        record = region_sums(truth, images, flags)
        old = WORK.parent / "metrics" / "proxy" / (name + ".json")
        if old.is_file() and key in ("ordered", "ATB"):
            ref = json.loads(old.read_text())["values"][key]
            np.testing.assert_allclose(record["psnr"]["full"], ref["mean"]["PSNR"], atol=1e-4, rtol=0)
            np.testing.assert_allclose(record["rm"], ref["mean"]["RM"], atol=1e-6, rtol=0)
        values[key] = record
    dump(
        dest,
        {"id": name, "k": k, "previous_video": name in HISTORICAL, "spec": vars(args), "scores": values},
    )


def run(args):
    cv2.setNumThreads(1)
    start = time.monotonic()
    names = HISTORICAL if args.subset else videos()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(lambda name: evaluate(name, args), names)):
            if i % 5 == 4:
                print(i + 1, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group")
    p.add_argument("arms", nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--subset", action="store_true")
    run(p.parse_args())
