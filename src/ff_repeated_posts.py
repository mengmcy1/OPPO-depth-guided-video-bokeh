"""Optional correction of repeated, long, near-vertical occluders.

All measurements are from current sensor RGB, a disparity guide and a foreground
track. The rules deliberately abstain from single lines, broad regions and
incoherent strips. A rigid post can pass through the focal depth as the subject
moves, so its signed defocus is independent of its membership in a line.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np
import torch

from .aperture_renderer import srgb_to_linear
from .ff_optical_gs import Layers
from .ff_shutter import feasible
from .ff_step_layers import integrate


@dataclass
class Line:
    support: int
    center: float
    slope: float
    width: float
    height: float
    top: int
    bottom: int
    mad: float


def detect(height):
    """Pair the two contours of a relative disparity ridge, in sensor units."""
    h, w = height.shape
    # Width cutoffs scale with the sensor. Calibrated for the 576p decoder.
    scale = h / 576.0
    field = cv2.blur(height, (3, 3))
    size = 2 * int(32 * scale) + 1
    opened = cv2.morphologyEx(
        field, cv2.MORPH_OPEN, np.ones((1, size), "uint8"), borderType=cv2.BORDER_REPLICATE
    )
    foreground = field - opened > 2.3 * scale
    edge = np.diff(np.pad(foreground.astype("int8"), ((0, 0), (1, 1))), axis=1)
    y, x = np.where(edge == 1)
    end = np.where(edge == -1)[1]
    width = end - x
    mid = (x + end - 1) * 0.5
    ok = (width >= 6 * scale) & (width < size) & (x > 4) & (end < w - 4)
    row, mid, width = y[ok], mid[ok], width[ok]
    centers = np.zeros_like(field, "uint8")
    centers[row, np.rint(mid).astype("i")] = 255
    proposals = cv2.HoughLinesP(
        centers, 1, np.pi / 540, max(12, round(36 * scale)), minLineLength=h * 0.11, maxLineGap=26 * scale
    )
    if proposals is None:
        return []
    candidates = []
    for x0, y0, x1, y1 in proposals.reshape(-1, 4):
        if abs(y1 - y0) < h * 0.1 or abs(x1 - x0) > abs(y1 - y0) * 0.28:
            continue
        slope = (x1 - x0) / (y1 - y0)
        b = x0 + slope * (h / 2 - y0)
        good = abs(mid - b - slope * (row - h / 2)) < 4.5 * scale
        if good.sum() < 60 * scale:
            continue
        diameter = np.median(width[good])
        for distance in (7.0, 4.0, 3.0):
            good = (abs(mid - b - slope * (row - h / 2)) < distance * scale) & (
                abs(width - diameter) < max(4 * scale, diameter * 0.24)
            )
            if good.sum() < 60 * scale:
                break
            slope, b = np.polyfit(row[good] - h / 2, mid[good], 1)
            diameter = np.median(width[good])
        if good.sum() < 80 * scale:
            continue
        z = field[row[good], mid[good].astype("i")]
        value = np.median(z)
        spread = float(np.median(abs(z - value)))
        if spread > 1.2 * scale:
            continue
        candidates.append(
            Line(
                int(good.sum()),
                float(b),
                float(slope),
                float(diameter),
                float(value),
                int(min(row[good])),
                int(max(row[good])),
                spread,
            )
        )
    result = []
    for line in sorted(candidates, key=lambda t: -t.support):
        if not any(abs(x.center - line.center) < 0.6 * (x.width + line.width) for x in result):
            result.append(line)
    return sorted(result, key=lambda r: r.center)


def ordered(lines, shape):
    """Conservative gate for rows of repeated posts with perspective evidence."""
    h, w = shape
    strong = [line for line in lines if line.support >= h * 0.25 and line.width >= 8 * h / 576]
    if len(strong) < 3:
        return False
    b = np.array([v.center for v in strong])
    thickness = np.array([v.width for v in strong])
    depth = np.array([v.height for v in strong])
    if np.ptp(b) < w * 0.25 or np.ptp(depth) < 2.5 * h / 576:
        return False
    orientation = np.sign(np.median(np.diff(depth)))
    return bool(
        orientation
        and (np.diff(depth) * orientation > 0).mean() >= 0.70
        and (np.diff(thickness) * orientation >= -1.0).mean() >= 0.65
    )


def smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def active_run(condition):
    """Require independent detections in at least three consecutive input frames."""
    padded = np.pad(np.asarray(condition, dtype="i1"), 1)
    delta = np.diff(padded)
    keep = np.zeros(len(condition), bool)
    for a, b in zip(np.flatnonzero(delta == 1), np.flatnonzero(delta == -1), strict=True):
        if b - a >= 3:
            keep[a:b] = True
    return keep


def confirmed(sequence, shape):
    """Use two neighboring frames to confirm support, not to supply colors.

    Only the endpoints can be extended. Never add a rod or smooth the camera's
    focus across frames. The RGB edge, supplied depth and visible track will
    be checked again at every current row before making a new layer.
    """
    keep = active_run([ordered(s, shape) for s in sequence])
    out = []
    for i, rows in enumerate(sequence):
        valid = []
        if keep[i]:
            for line in rows:
                adjacent = []
                for j in (i - 2, i - 1, i + 1, i + 2):
                    if j < 0 or j >= len(keep) or not keep[j]:
                        continue
                    alternatives = [
                        v
                        for v in sequence[j]
                        if abs(v.center - line.center) < max(12.0, line.width * 1.25)
                        and abs(v.slope - line.slope) < 0.15
                        and abs(v.width - line.width) < line.width * 0.35
                        and abs(v.height - line.height) < 4.0
                    ]
                    if not alternatives:
                        continue
                    adjacent.append(min(alternatives, key=lambda v: abs(v.center - line.center)))
                if len(adjacent) >= 2:
                    top = min(line.top, round(float(np.median([v.top for v in adjacent]))))
                    bottom = max(line.bottom, round(float(np.median([v.bottom for v in adjacent]))))
                    line = replace(line, top=top, bottom=bottom)
                valid.append(line)
        out.append(valid)
    return out


def blurrow(t, sigma):
    return cv2.GaussianBlur(t.astype("f")[:, None], (1, 0), sigma, borderType=cv2.BORDER_REPLICATE)[:, 0]


def edges(image, guide, mask, line):
    """Refine the row-wise subpixel contour with RGB gradients, without color keys."""
    h, w = guide.shape
    ys = np.arange(h, dtype="f")
    center = line.center + line.slope * (ys - h * 0.5)
    diameter = line.width
    offset = np.arange(-int(0.18 * diameter + 3), int(0.18 * diameter + 3) + 1)
    rows = ys.astype("i")[:, None]

    def estimate(sign):
        nominal = center + sign * diameter * 0.5
        ix = np.clip(np.floor(nominal).astype("i")[:, None] + offset, 0, w - 2)
        # Color transition halfway between neighboring pixel centers.
        grad = np.max(abs(image[rows, ix + 1] - image[rows, ix]), axis=2)
        dx = ix + 0.5 - nominal[:, None]
        strength = np.maximum(grad - 3.0, 0.0)
        weights = strength**1.7 * np.exp(-0.5 * (dx / (diameter * 0.095 + 1.25)) ** 2)
        total = weights.sum(1)
        delta = (weights * dx).sum(1) / np.maximum(total, 0.01)
        ok = total > 65.0
        default = float(np.median(delta[ok])) if ok.any() else 0.0
        prior = blurrow(delta * ok, 10.0) / np.maximum(blurrow(ok, 10.0), 0.05)
        prior = np.where(blurrow(ok, 10.0) > 0.10, prior, default)
        supported = ok & (abs(delta - prior) < 3.0)
        precise = blurrow(np.where(supported, delta, prior), 1.3)
        return nominal + precise, ok

    left, left_ok = estimate(-1)
    right, right_ok = estimate(1)
    mid = np.rint(center).astype("i")
    iy = rows[:, 0]
    good = (mid > 0) & (mid < w - 1)
    ix = mid.clip(0, w - 1)
    same = abs(guide[iy, ix] - line.height) < 1.75
    strong = (left_ok & right_ok) & (right - left > diameter * 0.64)
    track = mask[iy, ix]
    valid = good & ~track & (same | strong)
    # Allow support to bridge paint transitions but not the moving subject.
    reach = (ys >= line.top - diameter) & (ys <= line.bottom + diameter)
    visible = blurrow((valid & reach).astype("f"), 1.35)
    vis = smooth((visible - 0.2) / 0.60)
    return left, right, vis


@dataclass
class Strips:
    matte: np.ndarray
    height: np.ndarray
    backdrop: np.ndarray
    rear_depth: np.ndarray
    support: np.ndarray
    lines: list
    ids: np.ndarray


def propose_posts(rgb, guide, track, lines):
    """Construct a separate thin sheet, borrowing only unoccluded side colors."""
    h, w = guide.shape
    raw = rgb.astype("f")
    alpha = np.zeros_like(guide)
    front = np.zeros_like(guide)
    back = raw.copy()
    far = guide.copy()
    far[track] = 0.0
    support = np.zeros_like(guide)
    owner = np.zeros_like(guide, dtype="uint8")
    distance = np.full_like(guide, 1.0e5)
    yy = np.arange(h, dtype="i")[:, None]
    for idx, line in enumerate(lines, 1):
        left, right, valid = edges(raw, guide, track, line)
        center = (left + right) * 0.5
        half = (right - left) * 0.5
        # Enough margin to remove the previous optical footprint, including
        # a blocker predicted at the wrong distance.
        rim = max(14.0, abs(line.height) + 5.0)
        start = max(0, int(left.min() - rim - 7))
        stop = min(w, int(right.max() + rim + 7))
        if start >= stop:
            continue
        xx = np.arange(start, stop, dtype="i")[None]
        region = np.s_[:, start:stop]
        z = abs(xx - center[:, None]) - half[:, None]
        choose = z < distance[region]
        eligible = valid[:, None]
        a = smooth(0.5 - z / 1.8) * eligible
        # Never paint through an actually observed tracked subject.
        a *= ~track[region]

        # Inpaint through the width of the occluder. Keep the radiance from
        # the unoccluded side at each margin for the true central sample.
        def reference(coord, side):
            ix = (np.rint(coord[:, None]).astype("i") + side * np.arange(4, 9)[None]).clip(0, w - 1)
            v = raw[yy, ix].mean(1)
            d = np.where(track[yy, ix], 0.0, guide[yy, ix])
            return v, np.median(d, axis=1)

        lc, ld = reference(left, -1)
        rc, rd = reference(right, 1)
        s = smooth(0.5 + (xx - center[:, None]) / np.maximum(2 * half[:, None], 1.0))
        paint = lc[:, None] * (1.0 - s[..., None]) + rc[:, None] * s[..., None]
        plate = ld[:, None] * (1.0 - s) + rd[:, None] * s
        # Extend the background depth a few pixels through mixed edges.
        q = smooth((4.0 - z) / 2.0) * eligible
        q *= ~track[region]
        k = smooth((rim - z) / 4.0) * eligible
        k *= np.where(track[region], smooth((line.height + 0.25) / 1.5), 1.0)
        sel = choose & (k > 0.0)
        for dst, src in (
            (alpha, a),
            (front, np.full_like(a, line.height)),
            (support, k),
            (distance, z),
            (back, paint),
            (far, far[region] * (1.0 - q) + q * plate),
            (owner, np.full_like(a, idx)),
        ):
            dst[region][sel] = src[sel]
    return Strips(alpha, front, back, far, support, lines, owner)


def scene_for_posts(rgb, layout, unit, device):
    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    def color(a):
        return srgb_to_linear(tensor(a).permute(2, 0, 1)[None] / 255.0)

    a = tensor(layout.matte)[None, None]
    bg, fg = feasible(color(rgb), color(layout.backdrop), a)
    d = 1.0 + torch.stack([tensor(layout.height), tensor(layout.rear_depth)])[None] / unit
    params = d.new_zeros((1, 12, *rgb.shape[:2]))
    params[:, 5::6] = -1.0
    return Layers(fg, bg, a, d, params, torch.zeros_like(d))


def overlay(base, layer, layout, amount, unit, disk):
    value = integrate(layer, unit, amount, disk).permute(1, 2, 0)
    target = srgb_to_linear(torch.as_tensor(base, device=value.device).float() / 255.0)
    w = torch.as_tensor(layout.support, device=value.device)
    return torch.lerp(target, value, w[..., None])
