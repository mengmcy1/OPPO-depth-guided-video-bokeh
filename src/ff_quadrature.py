"""Deterministic pupil quadrature for finite, prefiltered aperture renders.

A pattern depends only on the sample count. Both the visible Gaussians and
the composited shutter layers must see the same unit-disk coordinates.
"""

from functools import lru_cache

import numpy as np
import torch

from .aperture_renderer import aperture_disk


def paired_seed(n):
    """Half golden turn before pairing antipodes to cover the angles modulo pi."""
    if n < 2 or n % 2:
        raise ValueError("Use an even number of pupil positions")
    j = np.arange(n // 2, dtype=np.float64)
    a = j * np.pi * (np.sqrt(5.0) - 1) / 2
    r = np.sqrt((2 * j + 1) / n)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def disk_loss(packed):
    """pi times the integrated squared difference from a uniform unit disk.

    Approximate each cell by a Gaussian of sigma .675/sqrt(n), as in the
    existing RGB prefilter at scale 1.35. The cross term is the fraction of
    each displaced 2-D Gaussian inside the unit disk (a noncentral chi-square
    CDF). Its radial derivative is a boundary integral. scipy's i1e avoids
    the exponentially large intermediate at large counts.
    """
    from scipy.special import chndtr, i1e

    half = packed.reshape(-1, 2)
    points = np.concatenate((half, -half))
    n = len(points)
    var = 0.675**2 / n
    r = np.linalg.norm(points, axis=1)
    d = points[:, None] - points[None, :]
    pair_weight = np.exp(-np.einsum("ijk,ijk->ij", d, d) / (4 * var))
    mass = chndtr(1.0 / var, 2.0, np.square(r) / var)
    loss = 1.0 + pair_weight.mean() / (4 * var) - 2 * mass.mean()
    grad = -np.einsum("ijk,ij->ik", d, pair_weight) / (4 * var**2 * n**2)
    bound = np.exp(-0.5 * (r - 1.0) ** 2 / var) * i1e(r / var)
    grad += 2 * bound[:, None] * points / (np.maximum(r, 1.0e-12)[:, None] * n * var)
    return loss, (grad[: n // 2] - grad[n // 2 :]).reshape(-1)


@lru_cache(maxsize=12)
def nodes(n, scheme="disk"):
    half = paired_seed(n)
    if scheme == "disk":
        from scipy.optimize import minimize

        solution = minimize(
            disk_loss,
            half.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 450, "ftol": 1e-13, "gtol": 1e-8},
        )
        if not np.isfinite(solution.fun) or solution.fun > disk_loss(half.ravel())[0]:
            raise RuntimeError("Pupil integration did not converge")
        half = solution.x.reshape(-1, 2)
    elif scheme != "golden":
        raise ValueError(scheme)
    if not np.isfinite(half).all() or (half**2).sum(axis=1).max() > 1:
        raise ValueError("Point outside the pupil")
    return np.concatenate([half, -half]).astype(np.float32)


def pupil(n, radius, *, device, dtype, scheme="legacy"):
    if n == 1 or scheme == "legacy":
        return aperture_disk(n, radius, device=device, dtype=dtype)
    if radius < 0:
        raise ValueError("Negative aperture")
    return (
        torch.as_tensor(nodes(n, "disk" if scheme == "split" else scheme), device=device, dtype=dtype) * radius
    )
