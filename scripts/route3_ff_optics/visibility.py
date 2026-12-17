"""Supervise per-lens-point foreground coverage with *native* B rays.

All labels here are for training or scoring only. No label enters an
inference feature. Continuous motion is evaluated in motion.py.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from route3_ff_optics.data import DATA, OUT, dump, split
from src.aperture_renderer import aperture_disk


def unpack_bits(x):
    return np.unpackbits(x, axis=-1)


def prepare(name):
    unit = DATA / "units/training" / name
    folder = unit / "labels"
    with np.load(folder / "scene-geometry.npz") as z:
        ids = z["foreground_object_ids"]
        if not ids.size:
            raise ValueError(name)
    with np.load(folder / "f030-pinhole.npz") as z:
        K, pose = z["K"], z["camera_c2w"]
        a = z["foreground_alpha"]
        single = np.isin(z["object_id"], ids)
        match = (a > 0.99) | (a < 0.01)
        agreement = (single[match] == (a[match] > 0.5)).mean()
        if agreement < 0.985:
            raise ValueError((name, agreement))
    spec = json.loads((OUT / "batch" / name / "settings.json").read_text())
    row = next(
        r for r in json.loads((folder / "scene-supervision.json").read_text())["rows"] if r["frame"] == 30
    )
    result = []
    expected = aperture_disk(16, 0.025 / 1.4, device="cpu", dtype=torch.float64).numpy()
    for ix, lens in enumerate(row["K16"]):
        if not (lens["fstop"] == 1.4 and abs(spec["focus"][ix] - lens["focus_m"]) < 1.0e-8):
            raise ValueError((name, ix))
        with np.load(folder / f"f030-focus{ix}-K16.npz") as z:
            np.testing.assert_allclose(z["aperture_xy"], expected, atol=1e-7)
            np.testing.assert_allclose(z["K"], K, atol=1e-5)
            np.testing.assert_allclose(z["camera_c2w"], pose, atol=1e-5)
            fg = np.isin(z["object_id"], ids)
            ok = z["known"] & ~z["dynamic_occlusion"]
            result.append(np.packbits(np.stack([fg, ok]), axis=-1))
    data = np.stack(result)
    if data.shape != (2, 2, 16, 512, 64):
        raise ValueError(name)
    path = OUT / "visibility" / (name + ".npy")
    if path.exists():
        np.testing.assert_array_equal(np.load(path), data)
    else:
        with path.open("xb") as f:
            np.save(f, data)
    return float(agreement)


def precache():
    t0 = time.monotonic()
    (OUT / "visibility").mkdir(exist_ok=True)
    names = [s for group in split() for s in group]
    values = []
    with ThreadPoolExecutor(6) as run:
        for v in run.map(prepare, names):
            values.append(v)
            if len(values) % 30 == 0:
                print(len(values), round(time.monotonic() - t0, 2), flush=True)
    meta = {"count": len(values), "min_agreement": min(values), "seconds": time.monotonic() - t0}
    dump(OUT / "visibility" / "info.json", meta)
    print(meta)


def rays(name, crop=None, *, indices=None, device="cuda"):
    bits = np.load(OUT / "visibility" / (name + ".npy"), mmap_mode="r")
    disk = aperture_disk(16, 1.0, device="cpu", dtype=torch.float32).numpy()
    if indices is not None:
        bits = bits[:, :, indices]
        disk = disk[indices]
    if crop is None:
        masks = unpack_bits(bits)
    else:
        a, b, side, aug = crop
        # Crop the vertical dimension first. Horizontal positions are bit packed.
        masks = unpack_bits(bits[:, :, :, a : a + side])[..., b : b + side]
        if aug & 1:
            masks = masks[..., ::-1, :]
            disk[:, 1] *= -1
        if aug & 2:
            masks = masks[..., ::-1]
            disk[:, 0] *= -1
        if aug & 4:
            masks = masks.swapaxes(-2, -1)
            disk = disk[:, ::-1]
    xy = torch.as_tensor(disk.copy(), device=device)
    data = torch.as_tensor(masks.copy(), device=device, dtype=torch.float32)
    return xy, data[:, 0], data[:, 1]


def supervision(name, crop, pred, batch, method, rng):
    from src.ff_optical_gs import render_one

    j = rng.sample(range(8), 2)
    points, fg, ok = rays(name, crop, indices=j + [i + 8 for i in j])
    _, front = render_one(pred, batch[3][[0, 2]], points, method=method, visibility=True)
    # Native ids are hard centre-ray hits; train probabilistic coverage
    # with the Brier loss. No false ray label assigned to an unknown hit.
    edge = batch[1][3]
    weights = ok * (1 + 4 * edge)
    sl = (..., slice(20, -20), slice(20, -20))
    return (weights * (front - fg).square())[sl].sum() / weights[sl].sum().clamp_min(1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    precache()
