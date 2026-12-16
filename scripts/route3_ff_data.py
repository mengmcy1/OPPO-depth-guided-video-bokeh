"""Training-only labels and input-only video features for the feed-forward layers."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_model import encode, window
from route3_ovg_data import neighbors
from route3_ovg_subpixel import ROOT, TRAIN_FRAMES, save_json
from route3_v2data_B_inputs import observed_rgb
from route3_v2data_hidden_h1 import ABLATION, cpu, frozen, head, setup
from route3_v2data_loader import registered_b

FF = ROOT / "outputs/route3-feedforward-2026-12-16"
SEED = 20261216


def load_training(unit):
    assert unit.parent.name == "training"
    i = TRAIN_FRAMES.index(30)
    with np.load(ABLATION / "da3/B" / unit.name / "estimated.npz") as f:
        data = dict(f)
    assert np.array_equal(data["indices"], np.arange(len(TRAIN_FRAMES)))
    rgb = {j: observed_rgb(unit, TRAIN_FRAMES[j]) for j in [i, *neighbors(i, len(TRAIN_FRAMES))]}
    with (unit / "observations/cameras.json").open() as file:
        k = np.asarray(json.load(file)["K"], np.float32)
    with np.load(unit / "labels/f030-pinhole.npz") as f, np.load(unit / "labels/f030-peeled.npz") as g:
        z, b = f["depth_axial_m"].astype("f"), g["depth_axial_m"].astype("f")
        valid = f["valid"] & f["center_visible"] & np.isfinite(z) & (z > 0.05)
        bg = g["center_visible"] & np.isfinite(b) & (b > 0.05) & valid
        hidden = bg & (g["object_id"] != f["object_id"]) & (b > z * 1.03)
    with np.load(unit / "labels/f030-peeled-color.npz") as f:
        color = np.sqrt(f["rgb_linear"].astype("f").clip(0, 1))
    bg &= np.isfinite(color).all(2)
    color = np.nan_to_num(color)
    z = np.where(valid, z, 1.0)
    # Retain a single surface for unoccluded or unlabelled pixels.
    b = np.where(bg & hidden, b, z)
    edge = cv2.morphologyEx(hidden.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((9, 9), "uint8"))
    labels = np.stack([np.log(z), np.log(b), hidden, valid, bg, edge, *color.transpose(2, 0, 1)])
    return i, rgb, data, np.repeat(k[None], len(TRAIN_FRAMES), axis=0), labels


@torch.inference_mode()
def cache():
    setup(5)
    cv2.setNumThreads(1)
    t0 = time.monotonic()
    net, tear = frozen(), head().eval().requires_grad_(False)
    units, excluded = registered_b()
    names = sorted(units)
    valid = names[::10]
    train = [s for s in names if s not in valid]
    dest = FF / "train-cache"
    dest.mkdir(parents=True, exist_ok=True)
    save_json(dest / "split.json", {"train": train, "validation": valid, "excluded": excluded, "frame": 30})
    todo = [s for s in names if not (dest / (s + ".npy")).exists()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        waiting = {}
        for n in range(len(todo) + 4):
            if n < len(todo):
                waiting[n] = pool.submit(load_training, units[todo[n]])
            if n < 4:
                continue
            name = todo[n - 4]
            i, rgb, data, k, y = waiting.pop(n - 4).result()
            x = window(rgb, data, i, k)
            feat, _, _ = encode(net, tear, x)
            fields = np.concatenate([cpu(feat[0]), y], axis=0).astype(np.float16)
            assert np.isfinite(fields).all() and fields.shape == (25, 512, 512)
            partial = dest / (name + ".part.npy")
            np.save(partial, fields)
            partial.replace(dest / (name + ".npy"))
            if n % 10 == 4 or n == len(todo) + 3:
                print(n - 3, name, len(train), len(valid), round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    cache()
