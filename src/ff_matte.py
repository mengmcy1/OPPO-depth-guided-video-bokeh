"""Partial foreground coverage on an in-focus tracked silhouette in linear light."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch


def smoothstep(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@dataclass
class Silhouette:
    foreground: np.ndarray
    transmittance: np.ndarray
    confidence: np.ndarray
    support: np.ndarray


def estimate_silhouette(rgb, mask, z, subject, focus, lens_px, spread_px):
    """Fit RGB = (1-T) F + T B near a subject whose projected motion across the pupil is small.

    Foreground and exterior colours come from disjoint eroded supports.
    Require evidence that the exterior really is behind this subject.
    Uncertain, defocused and thin regions keep the original two-layer integral.
    """
    if subject is None or not mask.any() or mask.all():
        return None
    bound = lens_px * abs(1 / subject - 1 / focus) + spread_px
    if bound >= 1 or lens_px <= 0:
        return None
    inner = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
    outer = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)

    def blur(v, sigma=2.0):
        return cv2.GaussianBlur(v, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)

    def donor(area):
        weight = area.astype("f")
        n = blur(weight)
        mean = blur(rgb * weight[..., None]) / np.maximum(n[..., None], 1.0e-6)
        second = blur(np.square(rgb) * weight[..., None]) / np.maximum(n[..., None], 1.0e-6)
        std = np.sqrt(np.maximum(0.0, (second - np.square(mean)).mean(-1)))
        return mean, n, std

    fg, nf, sd_f = donor(inner > 2)
    clean = outer > 2
    deeper = clean & (z > subject * 1.03)
    bg, nb, sd_b = donor(deeper)
    mass = nb / np.maximum(blur(clean.astype("f")), 1.0e-6)
    rho = blur(deeper.astype("f") / z) / np.maximum(nb, 1.0e-6)
    direction = bg - fg
    energy = np.square(direction).sum(-1)
    prior = blur((~mask).astype("f"), 1.0)
    # Regularize toward the antialiased track in low contrast.
    reg = 3 * 0.04**2
    t = np.clip(((direction * (rgb - fg)).sum(-1) + reg * prior) / (energy + reg), 0, 1)
    t = t[..., None]
    # A feasible premultiplied colour preserves the pinhole observation with
    # a background in [0,1], even if one channel of a donor is unreliable.
    fg_premult = np.clip(rgb - t * bg, np.maximum(rgb - t, 0.0), np.minimum(rgb, 1.0 - t))
    support = smoothstep(np.minimum(nf, nb) / 0.025) * smoothstep((mass - 0.5) / 0.3)
    band = smoothstep((4.0 - inner - outer) / 2.0)
    gap = (1.0 / subject - rho) * lens_px
    confidence = support * band * smoothstep(gap) * float(smoothstep((1.0 - bound) * 2.0))
    # A background ray has to clear the two-pixel uncertain band. A wide
    # aperture cannot rescue indistinguishable foreground / exterior donors.
    distinct = np.sqrt(energy / 3.0) / (sd_f + sd_b + 0.01)
    reliability = smoothstep((gap - 2.0) / 2.0) * smoothstep(distinct - 1.0)
    return Silhouette(fg_premult, t, confidence * reliability, confidence)


def apply_silhouette(composite, back, gate, matte):
    """Keep the existing rear splats and the exact zero-offset result for every ray."""
    if matte is None:
        return composite

    def tensor(v):
        return torch.as_tensor(v, device=composite.device, dtype=composite.dtype)

    p = tensor(matte.foreground)
    t = tensor(matte.transmittance)
    w = tensor(matte.confidence)[..., None]
    return torch.lerp(composite, p + t * back, gate * w)
