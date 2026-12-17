"""Analytic limit for the background contribution behind a straight opaque strip."""

import numpy as np


def disk_cdf(offset, radius):
    """1-D marginal cumulative distribution of a uniform disk."""
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Nonnegative finite radius expected")
    if radius == 0:
        return (np.asarray(offset) >= 0).astype(float)
    t = np.clip(np.asarray(offset) / radius, -1.0, 1.0)
    return 0.5 + (np.arcsin(t) + t * np.sqrt(np.maximum(0.0, 1 - t * t))) / np.pi


def strip_profile(plate, edges, radius, *, center=None):
    """Exact linear-light 1-D integration for a vertical strip with sampled texture.

    Each row is an independent profile that is constant in the vertical
    direction. Intersect each source texel's horizontal footprint with the
    foreground strip. The background is in focus. The two plates differ
    exclusively at sensor positions hidden in the centre view.
    """
    a, b = edges
    if not a < b or plate.ndim != 3 or plate.shape[2] != 3 or radius < 0:
        raise ValueError("Expected ordered strip edges, RGB plate and nonnegative blur")
    xs = np.arange(plate.shape[1]) - (plate.shape[1] // 2 if center is None else center)
    inside = (xs >= a) & (xs < b)
    origin = xs[None, :]
    lo = np.maximum(xs[:, None] - 0.5, a)
    hi = np.minimum(xs[:, None] + 0.5, b)
    if radius:
        weights = np.maximum(0.0, disk_cdf(hi - origin, radius) - disk_cdf(lo - origin, radius))
        through = 1.0 - disk_cdf(b - xs, radius) + disk_cdf(a - xs, radius)
    else:
        weights = np.diag(inside.astype(float))
        through = 1.0 - inside.astype(float)
    np.testing.assert_allclose(weights.sum(0) + through, 1.0, rtol=0, atol=1.0e-12)
    fore = np.einsum("ij,yic->yjc", weights, plate, optimize=True)
    result = {}
    for name, dist in (("left", a - xs), ("right", xs - b)):
        # Leave a margin from the observed transition, sample the adjacent 5 columns.
        choice = (dist >= 5) & (dist < 10)
        if choice.sum() != 5:
            raise ValueError("Not enough visible side samples")
        color = np.median(plate[:, choice], 1, keepdims=True)
        bg = np.where(inside[None, :, None], color, plate)
        result[name] = fore + through[None, :, None] * bg
    return through, result
