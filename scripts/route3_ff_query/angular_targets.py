"""Stage sparse off-axis visibility for B training only, preserving the 30-scene split.

The visibility labels are training targets. They are never loaded by a
forward-only inference path. A separate image file holds the Cycles colors.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .stats import read


def offsets():
    ids = np.arange(8, dtype=np.float64)
    r = np.sqrt((ids + 0.5) / 8)
    t = ids * math.pi * (3.0 - math.sqrt(5.0))
    d = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    return np.concatenate([d, -d])


def build(job):
    args, k = job
    path = args.out / "visibility" / (k + ".npy")
    if path.is_file():
        assert np.load(path, mmap_mode="r").shape == (2, 16, 512, 64, 3)
        return
    src = args.data / "units/training" / k / "labels"
    with np.load(src / "scene-geometry.npz") as f:
        ids = f["foreground_object_ids"]
    with np.load(src / "f030-pinhole.npz") as f:
        body = f["foreground_alpha"]
        solid = (body < 0.01) | (body > 0.99)
        agree = (np.isin(f["object_id"][solid], ids) == (body[solid] > 0.5)).mean()
        matrix = f["K"]
        pose = f["camera_c2w"]
    if not ids.size or agree < 0.985:
        raise ValueError((k, "Identity mismatch", agree))
    target = []
    for i in (0, 1):
        with np.load(src / f"f030-focus{i}-K16.npz") as f:
            np.testing.assert_allclose(f["aperture_xy"], offsets() * (0.025 / 1.4), atol=1.0e-7)
            np.testing.assert_allclose(f["K"], matrix, atol=1.0e-5)
            np.testing.assert_allclose(f["camera_c2w"], pose, atol=1.0e-5)
            fore = np.isin(f["object_id"], ids)
            valid = f["known"] & ~f["dynamic_occlusion"]
            observed = valid & ~fore & f["hidden"] & f["recoverable"]
            target.append(np.packbits(np.stack([fore, valid, observed], -1), axis=-2))
    result = np.stack(target)
    if result.shape != (2, 16, 512, 64, 3):
        raise ValueError("Wrong packing")
    with path.open("xb") as out:
        np.save(out, result, allow_pickle=False)
    print(k, round(float(agree), 5), flush=True)


def crop_tensor(data, x0, y0, size, aug):
    """Arrays end in H,W,channels. Match Data.crop's spatial transforms."""
    v = data[..., y0 : y0 + size, x0 : x0 + size, :]
    if aug & 1:
        v = v[..., ::-1, :, :]
    if aug & 2:
        v = v[..., ::-1, :]
    if aug & 4:
        v = v.swapaxes(-3, -2)
    return np.ascontiguousarray(v)


def pupil_xy(indices, aug):
    disk = offsets()[indices]
    if aug & 1:
        disk[:, 1] *= -1
    if aug & 2:
        disk[:, 0] *= -1
    if aug & 4:
        disk = disk[:, ::-1]
    return np.ascontiguousarray(disk, dtype="f")


def validate_capture(root, k, meta):
    cfg = read(root / "captures" / k / "ready.json")
    xyz = cfg["indices"]
    if cfg["name"] != k or cfg["spp"] != 128 or cfg["frame"] != 30 or cfg["aperture"] != 1.4:
        raise ValueError("Unexpected training camera")
    np.testing.assert_allclose(cfg["focus_m"], meta["focus"], atol=1.0e-7)
    if len(set(xyz)) != 8 or xyz[4:] != [x + 8 for x in xyz[:4]]:
        raise ValueError("Not an antipodal subset")
    return xyz


def load(root, k, crop, slots, rays):
    y, x, n, aug = crop
    if len(slots) != len(rays):
        raise ValueError("Missing ray colors")
    raw = np.load(root / "captures" / k / "rgb.npy", mmap_mode="r")
    if raw.shape != (2, 8, 512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError("Bad RGB stack")
    rgb = crop_tensor(raw, x, y, n, aug)[:, slots]
    return pupil_xy(rays, aug), rgb, label_crop(root, k, crop, rays)


def label_crop(root, k, crop, rays):
    y, x, n, aug = crop
    bits = np.load(root / "visibility" / (k + ".npy"), mmap_mode="r")
    left = x // 8
    window = bits[:, :, y : y + n, left : (x + n + 7) // 8]
    labels = np.unpackbits(window[:, rays], axis=-2)
    target = crop_tensor(labels, x - left * 8, 0, n, aug)
    return target


def area_crop(root, name, crop, slots):
    """Read only training data. Channel zero is the central sensor view."""
    y, x, n, aug = crop
    v = np.load(root / "train" / name / "counts.npy", mmap_mode="r")
    if v.shape != (17, 512, 512) or v.dtype != np.uint8:
        raise ValueError("Invalid area targets")
    tile = crop_tensor(v[..., None], x, y, n, aug)[..., 0]
    if tile.max() > 64:
        raise ValueError("Unexpected supersample count")
    center = tile[0].astype("f") / 64.0
    exposures = tile[1:].reshape(2, 8, n, n)[:, slots].astype("f") / 64.0
    return center, exposures


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "split", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    split = read(args.split)
    train = split["train"]
    if len(train) != 265 or len(set(train)) != 265 or set(train) & set(split["validation"]):
        raise ValueError("Split changed")
    if any(not k.startswith("training-") or Path(k).name != k for k in train):
        raise ValueError("B training only")
    (args.out / "visibility").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(build, [(args, k) for k in train]))
