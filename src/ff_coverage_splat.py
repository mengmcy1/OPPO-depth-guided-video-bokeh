"""Separate colours before moving the two surfaces through a finite pupil.

This controlled experiment takes display RGB and a signed defocus field.
Positive radii denote nearer surfaces. No layer labels enter estimation.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .ovg_connected_depth import DIRECTIONS, edge_slices


@dataclass
class Boundary:
    use: np.ndarray
    nearer: np.ndarray
    farther: np.ndarray
    coverage: np.ndarray
    foreground: np.ndarray
    background: np.ndarray


def donors(image, radius):
    """Infer local plane colours on either side of a step from unmixed supports."""
    narrow = np.ones((5, 5), "uint8")
    wide = np.ones((7, 7), "uint8")
    lo, hi = cv2.erode(radius, wide), cv2.dilate(radius, wide)
    use = (hi - lo > 1) & (np.minimum(abs(radius - hi), abs(radius - lo)) < 0.25)
    flat = (cv2.dilate(radius, narrow) - cv2.erode(radius, narrow)) < 0.25

    def side(seed):
        # Keep spread local. A weighted depth check rejects different nearby planes.
        def blur(x):
            return cv2.GaussianBlur(x, (15, 15), 2.5, borderType=cv2.BORDER_REPLICATE)

        w = seed.astype("f")
        count = blur(w)
        avg = blur(np.dstack((image, radius)) * w[..., None]) / np.maximum(count[..., None], 1.0e-6)
        return count, avg[..., :3], avg[..., 3]

    extent = np.ones((17, 17), "uint8")
    wn, front, rn = side(flat & (radius - cv2.erode(radius, extent) > 1))
    wf, back, rf = side(flat & (cv2.dilate(radius, extent) - radius > 1))
    use &= (np.minimum(wn, wf) > 0.01) & (abs(rn - hi) < 0.5) & (abs(rf - lo) < 0.5)
    return use, hi, lo, front, back


def split(image, radius):
    valid, near, far, fg, bg = donors(image, radius)
    foreground = abs(radius - near) < abs(radius - far)
    prior = foreground.astype("f")
    direction = fg - bg
    norm = (direction**2).sum(-1)
    a = (((image - bg) * direction).sum(-1) + 0.015 * prior) / (norm + 0.015)
    a = np.where(foreground, np.clip(a, 0.5, 1), np.clip(a, 0, 0.5))
    return Boundary(valid, near, far, a, fg, bg)


def unmix(image, coverage, fg, bg):
    """Least-squares colours constrained to reproduce the sensor sample."""
    a = coverage[..., None]
    t = 1 - a
    residual = image - (a * fg + t * bg)
    pm = np.clip(a * (fg + a * residual / (a * a + t * t)), np.maximum(0, image - t), np.minimum(image, a))
    foreground = np.divide(pm, a, out=fg.copy(), where=a > 0)
    background = np.divide(image - pm, t, out=bg.copy(), where=t > 0)
    return foreground.clip(0, 1), background.clip(0, 1)


def child_opacity(coverage, aspect):
    """Invert the centre-ray coverage of 25 overlapping Gaussian emitters."""
    sx = 0.7 / 5
    sy = sx * aspect
    xx, yy = sx * sx + 0.0015, sy * sy + 0.0015
    x, y = np.meshgrid(np.arange(-2, 3) / 5, np.arange(-2, 3) / 5)
    weight = (sx * sy / np.sqrt(xx * yy) * np.exp(-0.5 * (x * x / xx + y * y / yy))).reshape(1, 25)
    grid = np.linspace(0, 0.999, 1025)
    opacity = grid[:, None] * weight
    amounts = 1 - np.prod(1 - np.where(opacity >= 1 / 255, opacity, 0), axis=1)
    return np.interp(coverage, amounts, grid).astype("f")


def assign(surface, image, base, layer, focus, lens):
    """Place the partial splats on the near surface with a separate opaque backing."""
    z, z2 = layer["z"].copy(), layer["z2"].copy()
    fg, bg = unmix(image, surface.coverage, surface.foreground, surface.background)
    m = surface.use & (surface.coverage > 0.015) & (surface.coverage < 0.985)
    visible = base.copy()
    rear = layer["rear"].copy()
    visible[m] = fg[m]
    rear[m] = bg[m]
    z[m] = 1 / (1 / float(focus) + surface.nearer[m] / lens)
    z2[m] = 1 / (1 / float(focus) + surface.farther[m] / lens)
    breaks = layer["tears"].copy()
    for i, d in enumerate(DIRECTIONS):
        p, q = edge_slices(*d)
        breaks[i][p] |= (m[p] != m[q]) | (np.maximum(z[p], z[q]) > 1.03 * np.minimum(z[p], z[q]))
    alpha = np.full(z.shape, 0.999, "f")
    alpha[m] = child_opacity(surface.coverage[m], layer["K"][1, 1] / layer["K"][0, 0])
    return visible, dict(layer, z=z, z2=z2, rear=rear, tears=breaks), alpha, m
