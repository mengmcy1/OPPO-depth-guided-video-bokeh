"""Controlled exposure and aperture samples on the registered AM-2k / BG-20k split.

This is a rendering stress test, not an RGB-to-depth benchmark. The target
is translated in front of a second plane. Composition precedes temporal
averaging. When an aperture-dependent foreground strip is present, the
background is static over the exposure and uses the *same* lens point.
"""

import json
import math

import cv2
import numpy as np
from route3_ff_alpha_data import MANIFEST
from route3_ff_alpha_data import RUN as MASKS
from route3_ff_atb import ROOT

from src.ff_alpha import distance
from src.ff_motion import byte, linear, srgb

SEED = 171226
SIDE = 192
BORDER = 24
KINDS = ("still", "motion", "pan", "occluder")


def disk_kernel(r, factor=5):
    if r <= 0:
        return np.ones((1, 1), "f")
    h = math.ceil(r + 0.5)
    x = np.arange((2 * h + 1) * factor, dtype="f") / factor - h - (factor - 1) / factor * 0.5
    inside = (x[:, None] ** 2 + x[None, :] ** 2 <= r * r).astype("f")
    kernel = inside.reshape(2 * h + 1, factor, 2 * h + 1, factor).mean((1, 3))
    if kernel.sum() == 0:
        kernel[h, h] = 1
    return kernel / kernel.sum()


def shift(x, v, t=1.0):
    if t == 0 or abs(v[0]) + abs(v[1]) < 1.0e-6:
        return x
    transform = np.array([[1.0, 0.0, v[0] * t], [0.0, 1.0, v[1] * t]], "f")
    return cv2.warpAffine(x, transform, x.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)


def blocked(fg, trans, bg, k, occ, ro, samples=256):
    """Far and near offsets have opposite signs. Integrate by antithetic lens pairs."""
    layer = np.zeros_like(bg)
    yy, xx = np.indices(bg.shape[:2], dtype="f")
    for i in range(samples // 2):
        r = math.sqrt((i + 0.5) / (samples // 2))
        angle = i * math.pi * (3 - math.sqrt(5))
        for sign in (1, -1):
            vx, vy = sign * r * math.cos(angle), sign * r * math.sin(angle)
            near = cv2.remap(occ, xx + ro * vx, yy + ro * vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            far = cv2.remap(bg, xx - k * vx, yy - k * vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            layer += near[..., :3] + (1 - near[..., 3:]) * (fg + trans * far)
    return layer / samples


def expose(foreground, bg, fg_motion, bg_motion, k, occluder=None, ro=0, samples=256):
    """Premultiplied linear RGBA input. The subject is at the focal distance."""
    duration = max(float(np.linalg.norm(fg_motion)), float(np.linalg.norm(bg_motion)))
    count = 1 if duration == 0 else max(9, 2 * math.ceil(duration * 0.7) + 1)
    if occluder is not None and np.linalg.norm(bg_motion) > 0:
        raise ValueError("The occluder shortcut requires a stationary background")
    sharp = np.zeros_like(bg)
    target = np.zeros_like(bg)
    mean = np.zeros_like(foreground)
    blur = cv2.filter2D(bg, -1, disk_kernel(k), borderType=cv2.BORDER_REPLICATE)
    for i in range(count):
        t = (i + 0.5) / count - 0.5
        obj = shift(foreground, fg_motion, t)
        mean += obj
        sharp += obj[:, :, :3] + (1 - obj[:, :, 3:]) * shift(bg, bg_motion, t)
        if occluder is None:
            target += obj[:, :, :3] + (1 - obj[:, :, 3:]) * shift(blur, bg_motion, t)
    mean /= count
    sharp /= count
    target /= count
    if occluder is not None:
        sharp = occluder[:, :, :3] + (1 - occluder[:, :, 3:]) * sharp
        target = blocked(mean[:, :, :3], 1 - mean[:, :, 3:], bg, k, occluder, ro, samples)
    return sharp, target, mean


def manifest(path=MANIFEST):
    m = json.loads(path.read_text())
    fg, background = {}, {}
    for split in ["train", "dev"]:
        fg[split] = [t for t in m["foreground"] if t["split"] == split and t["source"] == "AM-2k"]
        background[split] = [t for t in m["background"] if t["split"] == split]
    for data, key in [(fg, "identity_group"), (background, "sha256")]:
        assert not {t[key] for t in data["train"]} & {t[key] for t in data["dev"]}
    assert len(fg["dev"]) == 91 and len(fg["train"]) == 717
    return fg, background


def prepare(row, split):
    guide = np.load(MASKS / "guides" / split / (row["asset_id"] + ".npy"))
    mask = guide[..., 3] > 0
    alpha = cv2.imread(str(ROOT / row["alpha_original"]), 0).astype("f") / 255.0
    color = cv2.imread(str(ROOT / row["foreground_original"]))[:, :, ::-1]
    assert color.shape[:2] == alpha.shape
    pm = linear(color.astype("f") / 255) * alpha[..., None]
    layer = cv2.resize(np.dstack([pm, alpha]), mask.shape[::-1], interpolation=cv2.INTER_AREA)
    assert abs(guide[..., 4].astype("f") / 255 - layer[..., 3]).max() < 0.005
    true = layer[..., 3] >= 0.5
    iou = float((true & mask).sum() / (true | mask).sum())
    rim = cv2.morphologyEx(true.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")) > 0
    y, x = np.nonzero(rim)
    margin = SIDE // 2
    ok = (x >= margin) & (y >= margin) & (x < rim.shape[1] - margin) & (y < rim.shape[0] - margin)
    if ok.any():
        x, y = x[ok], y[ok]
    return layer, mask, iou, x, y


def background_patch(record, rng):
    im = cv2.imread(str(ROOT / record["path"]))
    if im is None:
        raise OSError(record["path"])
    size = round(max(SIDE, min(*im.shape[:2], 384) * rng.uniform(0.6, 1.0)))
    if min(im.shape[:2]) < size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC)
    y, x = [int(rng.integers(v - size + 1)) for v in im.shape[:2]]
    return linear(
        cv2.resize(im[y : y + size, x : x + size], (SIDE, SIDE), interpolation=cv2.INTER_AREA)[
            :, :, ::-1
        ].astype("f")
        / 255
    )


def create(record, split, seed, bgrows, patches=4, *, return_plate=False):
    layer, mask, iou, x, y = prepare(record, split)
    rng = np.random.default_rng(seed)
    order = rng.permutation(patches) if split == "train" else np.arange(patches)
    examples = []
    for i in order:
        which = int(i) % len(KINDS)
        # All four development conditions share one asset, not an image.
        idx = int(rng.integers(len(x)))
        x0, y0 = (
            np.clip(
                [x[idx], y[idx]] + rng.integers(-24, 25, 2), SIDE // 2, np.array(mask.shape[::-1]) - SIDE // 2
            )
            - SIDE // 2
        )
        crop = np.s_[y0 : y0 + SIDE, x0 : x0 + SIDE]
        obj = layer[crop].copy()
        track = mask[crop].copy()
        if split == "train" and (iou < 0.6 or rng.random() < 0.24):
            # Controlled perturbation during training only. Dev always uses
            # the pre-existing prediction on the original AM-2k photograph.
            track = cv2.GaussianBlur(obj[:, :, 3], (0, 0), rng.uniform(0.7, 4)) > rng.uniform(0.25, 0.75)
        if split == "train":
            track = distance(track) > rng.uniform(-3.5, 3.5)
        bgr = bgrows[int(rng.integers(len(bgrows)))]
        bg = background_patch(bgr, rng)
        k = float(rng.choice([3.0, 5.0, 8.0, 12.0, 16.0]))
        theta = rng.uniform(0, 2 * math.pi)
        unit = np.array([math.cos(theta), math.sin(theta)])
        vf = unit * rng.uniform(6, 20) if which != 0 else unit * 0
        vb = -unit * rng.uniform(3, 15) if which == 2 else unit * 0
        if which == 2:
            vf = vf * 0.5
        pole = None
        ro = 0
        pol = np.zeros((SIDE, SIDE), "f")
        if which == 3:
            yy, xx = np.indices((SIDE, SIDE), dtype="f")
            axis = xx - SIDE / 2 + rng.uniform(-26, 26) + rng.uniform(-0.22, 0.22) * (yy - SIDE / 2)
            pol = np.clip(rng.uniform(3, 18) + 0.5 - abs(axis), 0, 1)
            ro = float(rng.uniform(3, 13))
            texture = bg[::-1].copy() * 0.28 + linear(rng.uniform(0.1, 0.75, (1, 1, 3)).astype("f")) * 0.72
            pole = np.dstack([pol[..., None] * texture, pol])
            track = track & (shift(pol, [rng.uniform(-2.5, 2.5), 0]) < 0.5)
        sharp, ref, mean = expose(obj, bg, vf, vb, k, pole, ro, samples=128 if split == "train" else 384)
        raw = byte(srgb(sharp))
        # Approximate a depth-prior boundary with a random offset, width and
        # foreground bias. Occlusion labels are never passed to the network.
        offset = rng.uniform(-4, 4, 2)
        bias = float(rng.uniform(-2.8, 2.8))
        width = float(rng.uniform(0.9, 7.0))
        fg = cv2.GaussianBlur(shift(mean[..., 3], offset), (0, 0), width)
        radius = fg * bias - (1 - fg) * k
        if pole is not None:
            a = cv2.GaussianBlur(pol, (0, 0), max(0.8, width / 2))
            radius = radius * (1 - a) + ro * a
        radius = np.round(radius * 10) * 0.1
        alpha = mean[..., 3] * (1 - pol)
        meta = {
            "name": record["asset_id"],
            "bg": bgr["asset_id"],
            "k": k,
            "kind": KINDS[which],
            "seed": seed,
            "iou": iou,
            "fg_speed": float(np.linalg.norm(vf)),
            "bg_speed": float(np.linalg.norm(vb)),
            "projection_width": width,
            "fg_bias": bias,
            "offset": offset.tolist(),
            "pole_radius": ro,
        }
        result = (raw, byte(srgb(ref)), alpha, track, radius.astype("f"), pol, meta)
        if return_plate:
            # Only used to supervise the background appearance. Use the same
            # temporal sample locations as for foreground-over-background.
            plate = bg
            if np.linalg.norm(vb) > 0:
                n = max(9, 2 * math.ceil(max(np.linalg.norm(vf), np.linalg.norm(vb)) * 0.7) + 1)
                plate = sum(shift(bg, vb, (u + 0.5) / n - 0.5) for u in range(n)) / n
            result = (*result, byte(srgb(plate)))
        examples.append(result)
    return examples
