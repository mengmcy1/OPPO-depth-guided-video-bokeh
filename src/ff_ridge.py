"""Diagnostic for thin, track-adjacent structures erased by the farther plate.

Detect a two-sided light or dark ridge with compatible response along its
tangent. Require evidence of a farther layer on a side of the ridge and
a track anchor. This is an image-space test, not verified visibility.
"""

import cv2
import numpy as np

from .ff_motion import ramp


def candidates(raw, signed, dist, *, link=False):
    gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype("f")
    _, w = gray.shape
    pad = 40

    def flat(x):
        return cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_REPLICATE).reshape(-1)

    pitch = w + 2 * pad
    g, r, d = map(flat, (gray, signed, dist))
    relief = signed - cv2.erode(signed, np.ones((17, 17), "uint8"))
    y, x = np.nonzero((relief > 1.0) & (dist < 3) & (dist >= -22) & (abs(signed) < 6))
    ij = (y + pad) * pitch + x + pad
    best = np.zeros_like(gray)
    if not len(ij):
        return best
    score = np.zeros(len(ij), "f")
    weak = score.copy()
    for theta in np.arange(12) * np.pi / 12:
        u, v = np.cos(theta), np.sin(theta)

        def tangent(length, u=u, v=v):
            return round(u * length) + round(v * length) * pitch

        def normal(length, u=u, v=v):
            return -round(v * length) + round(u * length) * pitch

        def strength(center, off):
            z = g[center]
            a = z - g[center + off]
            b = z - g[center - off]
            return np.sign(a) * np.maximum(0, np.minimum(abs(a), abs(b))) * (a * b > 0)

        peak = normal(5)
        cross = strength(ij, peak)
        ids = np.flatnonzero(abs(cross) > 10)
        if not len(ids):
            continue
        points = ij[ids]
        sign = np.sign(cross[ids])
        response = ramp((abs(cross[ids]) - 10) / 36.0)
        # Require one near-surface continuation in the tangent direction.
        anchor = np.zeros(len(ids), "f")
        for delta in (12, 24, 36):
            step = tangent(delta)
            anchor = np.maximum(anchor, np.maximum(d[points + step], d[points - step]))
        # A colour edge alone can be a material stripe on a flat background.
        # Check farther-depth support on either side of the line.
        margin = r[points] - np.minimum(r[points + normal(7)], r[points - normal(7)])
        support = np.zeros(len(ids), "f")
        for delta in (-6, -3, 3, 6):
            along = points + tangent(delta)
            support += ramp((sign * strength(along, peak) - 8.0) / 32.0)
        good = response * ramp(anchor / 3.0) * ramp((margin - 1.0) / 2.5) * ramp((support - 1.0) / 2.0)
        score[ids] = np.maximum(score[ids], good)
        if link:
            connection = response * ramp(support / 1.5)
            weak[ids] = np.maximum(weak[ids], connection)
    best[y, x] = score * ramp((6 - abs(r[ij])) / 3.0)
    if link:
        # Short range hysteresis. Do not independently light up isolated dots.
        bridge = np.zeros_like(best)
        bridge[y, x] = weak
        kernel = np.ones((3, 3), "uint8")
        for _ in range(8):
            best = np.maximum(best, np.minimum(cv2.dilate(best, kernel) * 0.93, bridge))
        count, ids, stats, _ = cv2.connectedComponentsWithStats((best > 0.25).astype("uint8"))
        length = np.maximum(stats[:, 2], stats[:, 3])
        keep = np.zeros(count, "f")
        keep[1:] = ramp((length[1:] - 4) / 6)
        support = cv2.dilate(keep[ids], kernel)
        best *= support
    return best


def ridge(raw, signed, dist, base, *, link=True):
    s = candidates(raw, signed, dist, link=link)
    # A gentle sensor footprint instead of a hard switch to pinhole samples.
    coverage = cv2.GaussianBlur(cv2.dilate(s, np.ones((3, 3), "uint8")), (5, 5), 0.8)
    result = cv2.GaussianBlur(raw.astype("f"), (5, 5), 0.65)
    return np.rint(base + coverage[..., None] * (result - base)).clip(0, 255).astype("uint8"), coverage
