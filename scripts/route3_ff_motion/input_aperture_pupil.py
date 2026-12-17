"""Nonnegative fixed-camera pupil transfer on one planar, stationary surface.

Optimize a pattern only from an input aperture fraction. The direction-
averaged product of two Fourier phase factors is J0 of their separation
times frequency. Thus radial integration suffices even for discrete nodes.
"""

import math
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, minimize_scalar
from scipy.special import j0, j1

from src.ff_quadrature import nodes

N = 32


def disk(t):
    return np.divide(2 * j1(t), t, out=np.ones_like(t), where=t != 0)


def from_polar(packed):
    r, t = packed.reshape(2, -1)
    unit = np.column_stack([np.cos(t), np.sin(t)])
    a = r[:, None] * unit
    return np.concatenate([a, -a]), unit, a


def objective(source, remaining):
    """Integrated squared PSF error up to a shared positive factor."""
    # All offsets in units of the remaining radius. The actual standard
    # deviation at each pupil node is fixed by the existing source filter.
    f = (np.arange(960) + 0.5) / 8
    a = f * remaining
    target = disk(f)
    prior = disk(f * source) * np.exp(-0.5 * (0.675 * a / np.sqrt(N)) ** 2)
    w = f / 8
    r = np.linspace(0, 2.01, 1201)
    kernel = j0(np.outer(r, a))
    cross = CubicSpline(r, kernel @ (w * prior * target))
    auto = CubicSpline(r, kernel @ (w * prior**2))
    c = np.dot(w, target**2)

    def value(packed):
        points, direction, half = from_polar(packed)
        delta = points[:, None] - points[None]
        pair = np.linalg.norm(delta, axis=2)
        radius = np.linalg.norm(points, axis=1)
        dist = auto(pair).mean() - 2 * cross(radius).mean() + c
        dp = auto(pair, 1) / np.maximum(pair, 1.0e-10)
        np.fill_diagonal(dp, 0)
        d = (
            2
            * (
                (dp[:, :, None] * delta).mean(1)
                - points * (cross(radius, 1) / np.maximum(radius, 1.0e-10))[:, None]
            )
            / N
        )
        grad = d[: len(half)] - d[len(half) :]
        return dist, np.concatenate(
            [(grad * direction).sum(1), half[:, 0] * grad[:, 1] - half[:, 1] * grad[:, 0]]
        )

    return value


def independent_error(points, source, remaining):
    """Separate angular quadrature at finer frequency resolution."""
    f = (np.arange(1440) + 0.5) / 12
    theta = (np.arange(192) + 0.5) * np.pi / 192
    coordinates = np.column_stack([np.cos(theta), np.sin(theta)]) @ points.T
    error = 0.0
    for t in np.array_split(f, 16):
        freq = t * remaining
        shifted = np.cos(freq[:, None, None] * coordinates[None]).mean(2)
        prior = disk(t * source) * np.exp(-0.5 * (0.675 * freq / np.sqrt(N)) ** 2)
        delta = prior[:, None] * shifted - disk(t)[:, None]
        error += np.dot(t / 12, (delta**2).mean(1))
    return float(error)


def polar():
    seed = nodes(N)[: N // 2].astype("d")
    return np.concatenate([np.linalg.norm(seed, axis=1), np.arctan2(seed[:, 1], seed[:, 0])])


@lru_cache(maxsize=40)
def profile(source):
    if not 0 <= source < 1:
        raise ValueError("Expected nonnegative source smaller than target.")
    remaining = math.sqrt(1 - source**2)
    seed = polar()
    loss = objective(source, remaining)
    result = minimize(
        loss,
        seed,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * (N // 2) + [(None, None)] * (N // 2),
        options={"maxiter": 250, "ftol": 1e-12, "gtol": 1.0e-9},
    )
    if not np.isfinite(result.fun) or result.fun > loss(seed)[0] + 1.0e-9:
        raise ValueError("Unusable pupil fit")
    # Resize the original pattern and its prefilter together.
    f = (np.arange(960) + 0.5) / 8
    points = nodes(N).astype("d")
    xy = np.linalg.norm(points[:, None] - points[None], axis=2)
    radii = np.linalg.norm(points, axis=1)
    t = disk(f)
    prior = disk(source * f)

    def one(r):
        k = f * r
        u = prior * np.exp(-0.5 * (0.675 * k / np.sqrt(N)) ** 2)
        p = j0(k[:, None] * radii).mean(1)
        q = j0(k[:, None] * xy.ravel()).mean(1)
        return float(np.dot(f / 8, t * t - 2 * t * u * p + u * u * q))

    scalar = minimize_scalar(one, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-5})
    return from_polar(result.x)[0].astype("f"), remaining, float(scalar.x)


def probe():
    from route3_ff_atb import put

    from route3_ff_motion.input_aperture_train import DEST

    rows = []
    for source in [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.95]:
        points, r, s = profile(source)
        f = objective(source, r)
        z = polar()
        v = np.random.default_rng(40).standard_normal(z.shape)
        eps = 1.0e-6
        a = (f(z + eps * v)[0] - f(z - eps * v)[0]) / (2 * eps)
        np.testing.assert_allclose(a, f(z)[1] @ v, rtol=1.0e-5, atol=1.0e-7)
        baseline = independent_error(nodes(N), source, r)
        adjusted = independent_error(points, source, r)
        resized = independent_error(nodes(N), source, s)
        np.testing.assert_allclose(baseline, f(z)[0], atol=5.0e-5)
        rows.append(
            dict(
                source=source,
                r=r,
                resized=s,
                reference=baseline,
                nodes=adjusted,
                scalar=resized,
                average_radius=float(np.mean(np.linalg.norm(points, axis=1))),
                moment=float(0.5 * source**2 + r**2 * (np.square(points).sum(1).mean() + 2 * 0.675**2 / N)),
            )
        )
        print(rows[-1], flush=True)
    put(DEST / "pupil.json", rows)


if __name__ == "__main__":
    probe()
