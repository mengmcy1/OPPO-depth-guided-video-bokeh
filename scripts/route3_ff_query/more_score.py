"""Scoring-only ray labels. Do not import this module from inference."""

import json

import cv2
import numpy as np
from route3_ff_motion.scene import manifest
from route3_ff_optics.data import ROOT

from src.ff_alpha import distance

from .metrics import resize
from .more_inputs import MORE, read_rgb


def interior_contours(name, d, *, plan=None, library=None, assets=ROOT):
    """Diagnostic only. Discard border-clipped silhouettes and artificial poles.

    Margins on the input canvas include 4 px of scoring support, 8 px
    foreground defocus radius and the maximum half-shutter shift of 3.025 px.
    The two nearer strips can reach 14 px radius; allow 20 there.
    """
    plan = json.loads((MORE / "plan.json").read_text()) if plan is None else plan
    row = next(r for r in plan if r["code"] == name)
    actors = (manifest() if library is None else library)[0]["dev"]
    actor = next(r for r in actors if r["asset_id"] == row["fg"])
    a = cv2.imread(str(assets / actor["alpha_original"]), 0)
    y, x = np.where(a > 255 * 0.02)
    y0, y1 = max(int(y.min()) - 4, 0), min(int(y.max()) + 5, a.shape[0])
    x0, x1 = max(int(x.min()) - 4, 0), min(int(x.max()) + 5, a.shape[1])
    scale = min(row["height"] / (y1 - y0), 860 / (x1 - x0))
    h, w = round((y1 - y0) * scale), round((x1 - x0) * scale)
    n, H, W = d.shape
    yy, xx = np.ogrid[:H, :W]
    flags = abs(d) <= 4
    for j, valid in enumerate(flags):
        t = j - (n - 1) / 2
        u = (W - w) // 2 + t * row["velocity"][0]
        v = (H - h) // 2 + t * row["velocity"][1]
        if (a[:, 0] > 5).any():
            valid &= xx > u + 16
        if (a[:, -1] > 5).any():
            valid &= xx < u + w - 17
        if (a[0, :] > 5).any():
            valid &= yy > v + 16
        if (a[-1, :] > 5).any():
            valid &= yy < v + h - 17
        if row["kind"] == "front":
            line = xx - t * row["extra_velocity"][0] - row["extra_x"] + row["extra_slope"] * (yy - H / 2)
            valid &= np.minimum(abs(line), abs(line - 127)) > 0.5 * row["extra_width"] + 20
    return flags


def load_extra(name, *, more=MORE, plan=None, library=None, assets=ROOT):
    p = more / name
    gt = np.load(p / "target.npy", mmap_mode="c")
    raw = np.stack([resize(x) for x in read_rgb(p)])
    track = np.unpackbits(np.load(p / "masks.npy"), axis=2).astype(bool)
    d = np.stack([distance(v) for v in track])
    edge = np.stack([resize((abs(v) <= 4).astype("f")) for v in d])
    masks = np.stack(
        [
            np.stack(
                [
                    resize((v > 8).astype("f")),
                    resize((abs(v) <= 8).astype("f")),
                    resize((v < -8).astype("f")),
                ],
                0,
            )
            for v in d
        ],
        1,
    )
    # The requested lens moves in time. Here "static" is restricted to exact
    # sensor/reference pairs and is reported with counts, never extrapolated.
    static = (
        (raw[:-1] == raw[1:]).all(-1)
        & (gt[:-1] == gt[1:]).all(-1)
        & (masks[2, :-1] > 0.999)
        & (masks[2, 1:] > 0.999)
    )
    contour = interior_contours(name, d, plan=plan, library=library, assets=assets)
    inside = np.stack([resize(m.astype("f")) for m in contour])
    if (inside > edge + 1.0e-6).any():
        raise ValueError("Unexpected contour support")
    return gt, edge, np.concatenate([masks, inside[None]], 0), static
