"""Diagnostic for competing footprints and missing background in a finite-aperture projection.

The normalized Gaussian sheet transports RGB and four additional moments.
For each ray compare ordinary normalization, soft visibility biased toward
near points, and filling unsupported samples from farther projected colors.
No subject labels or reference views enter these variants.
"""

import torch

from .ff_defocus import box, smooth
from .ff_disparity import local_camera
from .ff_pupil import prefilter
from .ff_quadrature import pupil
from .ff_rack import grid, look, project, surface


def screen_fill(color, depth, opacity, fallback):
    """Estimate deeper radiance from projected neighbors when the ray has no samples."""
    # On a regular translated sheet four taps at a half-pixel phase give
    # approximately .046 accumulated density. Sparse areas fall below this.
    supported = (opacity > 0.03).to(color.dtype)
    mass = supported * torch.exp((-depth).clamp(-16, 16))
    premult = torch.cat((color * mass, mass, supported), -1).permute(0, 3, 1, 2)
    result = fallback
    for width in (33, 13, 5):
        smoothed = box(premult, width).permute(0, 2, 3, 1)
        value = smoothed[..., :3] / smoothed[..., 3:4].clamp_min(1.0e-12)
        result = torch.lerp(result, value, smooth(smoothed[..., 4:] / 0.08))
    return result


def ablate(scene, target, *, samples=32, stop=1.4):
    """The subject and both depths are identical in all five outputs."""
    from .ovg_optics import raster

    if not 0 <= target <= scene.anchor or not 1 <= stop < float("inf") or samples < 2:
        raise ValueError("Expected nearer subject, finite aperture and at least two lens offsets")
    h, w = scene.gap.shape
    lens = max(w, h) * 0.025 / 1.4
    anchor = scene.strength * (1 + scene.anchor)
    q = scene.strength * (1 + target)
    delta = (anchor - q) * 1.4 / stop
    r = delta - scene.gap * (1.4 / stop)
    near_r = torch.full_like(scene.gap, delta)
    first = prefilter(scene.foreground, near_r, samples, 1.35)
    second = prefilter(scene.backing, r, samples, 1.35)
    points = pupil(samples, 1.0, device=first.device, dtype=first.dtype, scheme="split")
    k = first.new_tensor(local_camera(w, h))
    focus = lens / q
    near = surface(first, k, torch.full_like(scene.gap, lens / anchor))
    z = lens / (anchor - scene.gap)
    # A common shift of all signed radii cancels in the normalized exponential.
    log_weight = (-scene.gap[..., None] * 1.4 / stop).clamp(-16.0, 16.0)
    wgt = log_weight.exp()
    measured = torch.cat((second, wgt * second, wgt, log_weight), -1)
    rear = surface(measured, k, z)
    pos = grid(h, w, first)
    total = {name: torch.zeros_like(second) for name in ("plain", "near", "fill", "both", "pull")}
    areas = {name: torch.zeros_like(scene.gap) for name in ("hole", "thin", "mixed", "different")}
    for u in points.split(8):
        offsets = u * (0.025 / stop)
        a = look(first, pos, near_r, u)
        b = look(second, pos, r, u)
        fa = project(near, k, focus, offsets, h, w, a)
        v, coverage = raster(rear, k, focus, offsets, h, w, return_alpha=True)
        alpha = coverage[..., None]
        mass = alpha.clamp_min(1.0e-8)
        base = torch.where(alpha > 0, v[..., :3] / mass, b)
        front = torch.where(alpha > 0, v[..., 3:6] / v[..., 6:7].clamp_min(1.0e-12), b)
        depth = v[..., 7:8] / mass
        fill = screen_fill(base, depth, alpha, b)
        trust = smooth(alpha / 0.045)
        for name, value in (
            ("plain", base),
            ("near", front),
            ("fill", torch.lerp(fill, base, trust)),
            ("both", torch.lerp(fill, front, trust)),
        ):
            total[name] += (fa[..., :3] + (1 - fa[..., 3:]) * value).sum(0)
        total["pull"] += (a[..., :3] + (1 - a[..., 3:]) * b).sum(0)
        areas["hole"] += (coverage == 0).float().sum(0)
        areas["thin"] += (coverage < 0.045).float().sum(0)
        # log E(exp(x)) - E(x) vanishes on a single-depth surface.
        spread = (v[..., 6:7] / mass).clamp_min(1.0e-12).log() - depth
        areas["mixed"] += (spread[..., 0] > 0.25).float().sum(0)
        areas["different"] += (front - base).abs().mean(-1).sum(0)
    return {key: (val / samples).clamp(0, 1) for key, val in total.items()}, {
        k: v / samples for k, v in areas.items()
    }
