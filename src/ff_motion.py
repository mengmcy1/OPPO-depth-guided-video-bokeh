"""Focus-boundary compositing studies. Inputs are linear RGB except where marked.

The gradient control is a finite screened-Poisson update on added gradients.
The separated background control uses multilevel local estimates of F and B,
motivated by Germer et al. (2020), with a final feasible-colour projection.
"""

import cv2
import numpy as np


def ramp(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def srgb(rgb):
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055).clip(0, 1)


def linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def byte(y):
    return np.floor(y.clip(0, 1) * 255 + 0.5).astype("uint8")


def screened(reference, base, distance, *, steps=28, mode="excess"):
    """Suppress unsupported output contrasts, keeping DC anchored to the render.

    Both images are display RGB [0,1]. Operates on a graph with horizontal
    and vertical edges. Correct only gradients near the tracked contour.
    """
    if mode not in ("excess", "source", "jump"):
        raise ValueError(mode)
    rhs = np.zeros_like(reference)
    band = ramp((6.5 - abs(distance)) / 4)
    for axis in (0, 1):
        p = (slice(0, -1), slice(None)) if axis == 0 else (slice(None), slice(0, -1))
        q = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        u = reference[q] - reference[p]
        v = base[q] - base[p]
        if mode == "source":
            excess = v - u
        else:
            den = (v * v).sum(2, keepdims=True)
            support = np.clip((u * v).sum(2, keepdims=True) / np.maximum(den, 1.0e-10), 0.0, 1.0)
            excess = v * (1 - support) * (den / (den + 3 * (1 / 255) ** 2))
        area = np.maximum(band[p], band[q])
        if mode == "jump":
            area = (distance[p] * distance[q] < 0).astype("f")
        w = area[..., None] * excess
        rhs[p] += w
        rhs[q] -= w
    # Fixed-depth stencil. Outside the band, anchor to the original output.
    inv = (1 / (4.055 + 2.0 * (1 - ramp((10 - abs(distance)) / 5))))[..., None]
    update = np.zeros_like(base)
    stencil = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], "f")
    for _ in range(steps):
        propagated = cv2.filter2D(update, -1, stencil, borderType=cv2.BORDER_REPLICATE)
        update = (rhs + propagated) * inv
    return np.clip(base + update * ramp((11.0 - abs(distance)) / 3)[..., None], 0, 1)


def separate(rgb, alpha):
    """Local multiscale normal equations, one premultiplied colour per side."""
    h, w = alpha.shape
    a = alpha[..., None]
    f = (rgb * a).sum((0, 1), keepdims=True) / max(float(a.sum()), 1.0e-6)
    b = (rgb * (1 - a)).sum((0, 1), keepdims=True) / max(float((1 - a).sum()), 1.0e-6)
    for scale in (16, 8, 4, 2, 1):
        shape = (max(1, w // scale), max(1, h // scale))
        c = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA)
        z = cv2.resize(alpha, shape, interpolation=cv2.INTER_AREA)
        f = cv2.resize(f, shape)
        b = cv2.resize(b, shape)
        neighbours = []
        total = np.zeros_like(z)
        for axis in (0, 1):
            p = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
            q = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
            edge = 0.003 + 0.25 * abs(z[p] - z[q])
            total[p] += edge
            total[q] += edge
            neighbours.append((p, q, edge[..., None]))
        mass = np.maximum(total, 1.0e-5)[..., None]
        z = z[..., None]
        t = 1 - z
        aa = z * z + mass
        bb = t * t + mass
        ab = z * t
        inv = 1 / (aa * bb - ab * ab)
        for _ in range(5 if scale >= 8 else 2):
            fg = z * c
            bg = t * c
            for p, q, edge in neighbours:
                fg[p] += edge * f[q]
                fg[q] += edge * f[p]
                bg[p] += edge * b[q]
                bg[q] += edge * b[p]
            f = np.clip((bb * fg - ab * bg) * inv, 0, 1)
            b = np.clip((aa * bg - ab * fg) * inv, 0, 1)
    return f, b


def clean_plate(rgb, alpha, distance, radius, base, gaussian_back, *, plate=True):
    """Foreground in focus with a farther-background reference.

    Estimate two clean colors, then replace only the exposed background
    radiance. Mixed edges bordering an occluder keep the layered render.
    """
    _, b = separate(rgb, alpha)
    a = alpha[..., None]
    t = 1 - a
    p = np.clip(rgb - t * b, np.maximum(rgb - t, 0), np.minimum(rgb, a))

    def blur(x, s=4):
        return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REPLICATE)

    outside = (distance < -2).astype("f")
    mass = blur(outside)
    r = blur(np.maximum(-radius, 0) * outside) / np.maximum(mass, 1.0e-6)
    behind = blur((radius < -1) * outside) / np.maximum(mass, 1.0e-6)
    weight = (
        ramp((behind - 0.45) / 0.45) * ramp(mass / 0.025) * ramp((10 - abs(distance)) / 4) * ramp((r - 1) / 2)
    )
    if plate:
        # A locally planar approximation only in the band. A normalized
        # disk uses each RGB estimate as both centre and off-axis radiance.
        rear = b.copy()
        last = b
        start = 0.0
        for spread in (1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 22.0, 28.0):
            if start >= r.max():
                break
            h = int(np.ceil(spread))
            y, x = np.mgrid[-h : h + 1, -h : h + 1]
            kernel = np.clip(spread + 0.5 - np.sqrt(x * x + y * y), 0, 1).astype("f")
            disk = cv2.filter2D(b, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
            amount = np.clip((r - start) / (spread - start), 0, 1)
            rear += amount[..., None] * (disk - last)
            last, start = disk, spread
    else:
        rear = gaussian_back
    return (base + weight[..., None] * (p + t * rear - base)).clip(0, 1)
