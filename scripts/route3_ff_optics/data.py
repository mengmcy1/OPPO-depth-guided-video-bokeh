"""Optical supervision on B training units only. The user-facing video paths stay untouched."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/route3-v2data-2026-11-20/B/v2"
OUT = ROOT / "outputs/route3-ff-optical-gs-2026-12-17"
SPLIT = ROOT / "outputs/route3-feedforward-2026-12-16/train-cache/split.json"
ARCHIVE = (
    ROOT.parent
    / "route3-existing-B310-20261201/outputs/route3-v2data-existing-methods-B310-2026-12-01/video/b310-eight-frames"
)
FRAMES = tuple(range(27, 35))
TARGET = 30


def split():
    sets = json.loads(SPLIT.read_text())
    train, hold = sets["train"], sets["validation"]
    if len(train) != 265 or len(hold) != 30 or len(set(train + hold)) != 295:
        raise ValueError("Expected the original B 265/30 train/internal split")
    if not all(s.startswith("training-") and Path(s).name == s for s in train + hold):
        raise ValueError("Only training units allowed")
    return train, hold


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def srgb(linear):
    a = linear.astype("f").clip(0, 1)
    return np.rint(255 * np.where(a < 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)).astype(
        np.uint8
    )


def image(unit, frame):
    with np.load(unit / "observations" / f"f{frame:03d}.npz") as z:
        return srgb(z["rgb_linear"])


def vda(name, frames=FRAMES):
    root = ARCHIVE / name if (ARCHIVE / name / "depth.npz").is_file() else OUT / "vda" / name
    meta = json.loads((root / "depth.json").read_text())
    rev = json.loads((ROOT / "configs/davis-eval-v2.json").read_text())["vda"]["commit"]
    if meta["source_frames"] != list(frames) or meta["author_commit"] != rev:
        raise ValueError("VDA frames or model changed")
    with np.load(root / "depth.npz") as z:
        values = z["disparity"]
    if values.shape != (8, 512, 512) or values.dtype != np.uint8:
        raise ValueError(name)
    return values


def windows(name):
    yield name, FRAMES, TARGET, SOURCES
    yield f"{name}_f001", tuple(range(1, 9)), 1, (3, 7)
    yield f"{name}_f060", tuple(range(53, 61)), 60, (0, 4)


SOURCES = (0, 7)


def missing(*, endpoints=False):
    import torch
    from route3_v2data_baseline_dev3_methods import unit_range
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    train, hold = split()
    if endpoints:
        todo = [(s, key, frames) for s in hold for key, frames, _, _ in list(windows(s))[1:]]
    else:
        todo = [(s, s, FRAMES) for s in train + hold if not (ARCHIVE / s / "depth.npz").exists()]
    net, rev = load_video_depth_model()
    start = time.monotonic()
    with torch.inference_mode():
        for i, (name, key, frames) in enumerate(todo):
            dest = OUT / "vda" / key
            if (dest / "depth.json").exists():
                vda(key, frames)
                continue
            unit = DATA / "units/training" / name
            batch = np.stack([image(unit, f) for f in frames])
            depth, _ = net.infer_video_depth(batch, 1, input_size=518, device="cuda", fp32=False)
            disparity = (unit_range(depth) * 255).astype(np.uint8)
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / "depth.npz").open("xb") as fp:
                np.savez_compressed(fp, disparity=disparity)
            dump(dest / "depth.json", {"author_commit": rev, "source_frames": frames})
            print(i + 1, len(todo), name, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["vda", "endpoints"])
    args = parser.parse_args()
    missing(endpoints=args.action == "endpoints")
