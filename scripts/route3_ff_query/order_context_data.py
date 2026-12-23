"""Separate RGB cues and an amodal surface-order training signal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_order_context import HEIGHT, WIDTH, reduce_color, reduce_guide

from .more_inputs import prompt_stem
from .motion_variants import PRIORS, store_arrays
from .stats import read


def geometry(row):
    """Generate only train-side supervision. Both sides use the same post identity.

    A hidden post is still there. Its soft coverage is rasterized in the
    central view, independently of the learned body mask. The first head
    learns occupancy, the second sign, the third positive and negative gaps.
    """
    t = np.arange(25, dtype="f")[:, None, None] - 12
    q = ((t - row["turn"]) / row["fall"]).clip(-1, 1)
    subject = 1 + row["dz"] * (1.5 * q - 0.5 * q**3)
    y = (np.arange(HEIGHT, dtype="f")[None, :, None] + 0.5) * 5 - 360.0
    x = (np.arange(WIDTH, dtype="f")[None, None, :] + 0.5) * 5 - 640.0 - t * row["pan"]
    front = np.zeros((25, HEIGHT, WIDTH), "f")
    back = np.zeros_like(front)
    df = np.zeros_like(front)
    db = np.zeros_like(front)
    for a in sorted(row["posts"], key=lambda v: -v["depth"]):
        sep = a["depth"] / subject - 1.0
        line = x - a["x"] + a["slope"] * y + a["bend"] * np.sin(y / a["period"])
        # Fraction of the horizontal area of a 5 px training cell.
        half = a["width"] * 0.5
        alpha = (np.minimum(line + 2.5, half) - np.maximum(line - 2.5, -half)).clip(0, 5) / 5.0
        alpha *= np.clip(0.5 + (y - a["cut"]) / 5.0, 0, 1) * a["opacity"]
        near = alpha * (sep > 0)
        mid = alpha * (sep <= 0)
        df += near * (1 - front) * np.maximum(sep, 0)
        db += mid * (1 - back) * np.maximum(-sep, 0)
        front += near * (1 - front)
        back += mid * (1 - back)
    return np.stack([front, back, df / front.clip(1e-6) / 1.6, db / back.clip(1e-6)], 1)


def process(task):
    args, i = task
    clip = f"path-{i:02}"
    folder = (args.data / ("inputs" if args.pool == "training" else "dev")) / clip
    dest = args.out / args.pool / (clip + ".npz")
    if dest.exists():
        return
    cv2.setNumThreads(1)
    color = reduce_color(cv2.imread(str(folder / f"input/{j:05}.png"))[:, :, ::-1] for j in range(1, 26))
    data = dict(color=color)
    for p in PRIORS:
        z = np.load(folder / (p + ".npy"), mmap_mode="r")
        mask = np.load(folder / (prompt_stem(p) + ".npy"), mmap_mode="r")
        guide, focus = reduce_guide(z, mask)
        data[p] = guide
        data[p + "_focus"] = focus.astype("f")
    if args.pool == "training":
        row = read(args.data / "plan.json")[i]
        assert row["split"] == ("train" if i < 128 else "probe")
        data["gt"] = np.rint(geometry(row).clip(0, 1) * 255).astype("uint8")
    store_arrays(dest, data)
    print(clip, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pool", choices=["training", "dynamic"], default="training")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    ids = range(144 if args.pool == "training" else 24)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(process, [(args, i) for i in ids]))
