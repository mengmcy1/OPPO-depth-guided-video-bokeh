"""Label-only evaluation of boundaries, aperture exposure and Query interventions.

Do not import in an inference path. Image-domain error is the channel mean
of squared RGB differences on the [0,1] display. In weighted scores the
sample mass is a possibly fractional number of equivalent pixels.
"""

import cv2
import numpy as np

from .inputs import DEST
from .stats import compare_sse, db

ROOT = DEST / "occlusion"
FIELDS = ("mass", "sse", "ssim_sum", "saved", "added", "mae")


def spread(boundary, radius):
    """Rasterize the union of disks centred on the supplied boundary.

    MPIB's public utility takes a precomputed initial boundary and expands
    each anchor by the largest |CoC| in its 9 x 9 neighbourhood. Row sum
    increments implement the same discrete circles without a per-pixel loop.
    """
    if boundary.shape != radius.shape or radius.ndim != 2 or not np.isfinite(radius).all():
        raise ValueError("Bad mask or radius")
    if np.any(radius < 0):
        raise ValueError("Use unsigned radii")
    h, w = boundary.shape
    y, x = np.nonzero(boundary)
    if not len(x):
        return np.zeros_like(boundary, dtype=bool)
    r = cv2.dilate(np.asarray(radius, dtype=np.float64), np.ones((9, 9), "uint8"))[y, x]
    limits = r * r
    change = np.zeros((h, w + 1), np.int32)
    for offset in range(min(h - 1, int(r.max())) + 1):
        ok = limits >= offset * offset
        if not np.any(ok):
            continue
        row, col = y[ok], x[ok]
        dx = np.sqrt(limits[ok] - offset * offset).astype(np.int64)
        beg, end = np.maximum(0, col - dx), np.minimum(w, col + dx + 1)
        for line in [row] if offset == 0 else [row + offset, row - offset]:
            inside = (line >= 0) & (line < h)
            np.add.at(change, (line[inside], beg[inside]), 1)
            np.add.at(change, (line[inside], end[inside]), -1)
    return np.cumsum(change[:, :w], axis=1) > 0


def breaks(disparity, valid, threshold=0.03):
    """Symmetric, relative four-neighbour disparity jump. Project convention."""
    hit = np.zeros_like(valid, dtype=bool)
    for axis in (0, 1):
        a, b = (slice(1, None), slice(None)), (slice(None, -1), slice(None))
        if axis:
            a, b = a[::-1], b[::-1]
        change = abs(disparity[a] - disparity[b]) > threshold * np.maximum(disparity[a], disparity[b])
        change &= valid[a] & valid[b]
        hit[a] |= change
        hit[b] |= change
    return hit


def ssim_field(a, b):
    """Spatial RGB SSIM, Gaussian 11x11, sigma 1.5, reflected sensor border.

    The mask is applied to the local score, not to the input and target.
    """
    if a.ndim != 3 or a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError("Expected HWC RGB")

    def filt(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT_101)

    a = np.asarray(a, "f")
    b = np.asarray(b, "f")
    u, v = filt(a), filt(b)
    cross = u * v
    a2, b2 = u * u, v * v
    num = (2 * cross + 0.01**2) * (2 * (filt(a * b) - cross) + 0.03**2)
    den = (a2 + b2 + 0.01**2) * (
        np.maximum(filt(a * a) - a2, 0) + np.maximum(filt(b * b) - b2, 0) + 0.03**2
    )
    return (num / den).clip(-1, 1).mean(-1)


def regions(weight, known, ob, extra=None):
    """Disjoint bins and continuous exposure. A zero weight is not a miss."""
    if np.any(weight < 0) or np.any(weight > 1.0001) or not np.isfinite(weight).all():
        raise ValueError("Invalid recoverable fraction")
    valid = np.asarray(known, bool)
    flags = {
        "full": np.ones_like(weight),
        "ob": ob,
        "any": weight > 0,
        "weighted": weight,
        "ob_disabled": ob & valid & (weight == 0),
        "at_most_quarter": (weight > 0) & (weight <= 0.25),
        "quarter_to_half": (weight > 0.25) & (weight <= 0.5),
        "above_half": weight > 0.5,
    }
    return {**flags, **(extra or {})}


def measurements(reference, pictures, masks, base="off", ssim=True):
    """Bound all masks to the reference before evaluating any alternative."""
    result = {}
    control = np.square(pictures[base] - reference).mean(-1)
    flat = {}
    for name, w in masks.items():
        if w.shape != control.shape:
            raise ValueError((name, w.shape, control.shape))
        indices = np.flatnonzero(w)
        multiplier = w.ravel()[indices].astype(np.float64)
        original = control.ravel()[indices]
        flat[name] = (indices, multiplier, original)
    for key, rgb in pictures.items():
        diff = rgb - reference
        error = (diff**2).mean(-1).ravel()
        absdiff = np.abs(diff).mean(-1).ravel()
        if not np.isfinite(error).all():
            raise ValueError(key)
        score = ssim_field(reference, rgb).ravel() if ssim else None
        table = {}
        for name, (ids, w, old) in flat.items():
            now = error[ids]
            added = np.maximum(now - old, 0)
            removed = np.maximum(old - now, 0)
            table[name] = [
                w.sum(),
                (w * now).sum(),
                (w * score[ids]).sum() if score is not None else 0.0,
                (w * removed).sum(),
                (w * added).sum(),
                (w * absdiff[ids]).sum(),
            ]
        result[key] = table
    return result


def overview(samples, base="off"):
    """Resample matched scenes/clips, never rays or individual frames."""
    out = {}
    for method in samples[0]:
        rows = {}
        for region in samples[0][method]:
            a = np.array([s[method][region] for s in samples], dtype="d")
            b = np.array([s[base][region] for s in samples], dtype="d")
            mass, sse, ssim_total, saved, added, mae = a.sum(0)
            den = b[:, 1].sum()
            np.testing.assert_allclose(a[:, 1] - b[:, 1], a[:, 4] - a[:, 3], rtol=1.0e-5, atol=3e-5)
            if mass == 0:
                rows[region] = {"mass": 0, "n": 0}
                continue
            q = compare_sse(a[:, :2], b[:, :2])
            groups = a[:, 0] > 0
            diff = (a[groups, 2] - b[groups, 2]) / a[groups, 0]
            rows[region] = {
                "mass": mass,
                "n": int(groups.sum()),
                "sse": sse,
                "psnr": db(mass, sse),
                "ssim": ssim_total / mass,
                "ssim_delta_median": float(np.median(diff)),
                "mae255": mae / mass * 255,
                "gain": q,
                "saved": saved,
                "added": added,
                "drop_percent": 100 * (den - sse) / den if den else None,
                "added_percent": 100 * added / den if den else None,
            }
        out[method] = rows
    return out
