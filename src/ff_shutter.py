"""Predict a continuous in-focus occluder and a pinhole-consistent background.

The head works before the lens sum. Both predicted layers can be reused
across aperture sizes. The local two-surface approximation is intended
for a focused subject against a farther background. Neither foreground
occluders nor out-of-focus subjects obey this approximation.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_defocus import block, box, smooth


def donor(rgb, support, kernel=25):
    w = support.float()
    values = box(torch.cat((rgb * w, w), dim=1), kernel)
    mass = values[:, 3:4]
    return (values[:, :3] + 0.01 * rgb) / (mass + 0.01), mass


def feasible(raw, background, alpha):
    """Constrain linear premultiplied foreground to [0, alpha] channelwise."""
    t = 1 - alpha
    # Tiny t needs no inferred colour. The foreground expression is stable in
    # the opaque limit and we retain the estimate as a donor for adjacent rays.
    premul = torch.minimum((raw - t * background).clamp_min(0), alpha)
    bg = torch.where(t > 1.0e-5, (raw - premul) / t.clamp_min(1.0e-5), background).clamp(0, 1)
    return bg, raw - t * bg


def layer_change(raw, bg, alpha, lens_bg):
    """Linear RGB. Invariant when the lens is closed or the foreground is opaque."""
    return raw + (1 - alpha) * (lens_bg - bg)


class ShutterPlate(nn.Module):
    """Factor an already exposed frame, without a depth or shutter-speed target."""

    def __init__(self):
        super().__init__()
        self.a = block(18, 24)
        self.b = block(24, 40, 2)
        self.c = nn.Sequential(block(40, 64, 2), block(64, 64))
        self.u1 = block(104, 40)
        self.u0 = block(64, 24)
        self.out = nn.Conv2d(24, 5, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, image, dist):
        fg, nf = donor(image, dist > 3)
        bg, nb = donor(image, dist < -3)
        diff = fg - bg
        prior = (0.5 + dist * 0.09).clamp(0, 1)
        confidence = (torch.minimum(nf, nb) * 12).clip(0, 1)
        occ = (((image - bg) * diff).sum(1, keepdim=True) + 0.005 * prior) / (
            diff.square().sum(1, keepdim=True) + 0.005
        )
        x = torch.cat(
            (
                2 * image - 1,
                10 * (image - box(image, 3)),
                2 * fg - 1,
                2 * bg - 1,
                4 * (image - bg),
                (dist / 12).clamp(-1, 1),
                2 * occ.clamp(0, 1) - 1,
                confidence,
            ),
            1,
        ).clamp(-2, 2)

        def cat(a, b):
            return torch.cat((a, F.interpolate(b, a.shape[-2:], mode="bilinear", align_corners=False)), 1)

        a = self.a(x)
        b = self.b(a)
        u = self.u1(cat(b, self.c(b)))
        logits = self.out(self.u0(cat(a, u))).float()
        alpha = (0.35 * dist.clamp(-24, 24) + logits[:, :1]).sigmoid()
        opacity = smooth((22 - abs(dist)) / 6)
        alpha = torch.lerp((dist > 0).float(), alpha, opacity)
        strength = (logits[:, 1:2] + 0.24 * dist).sigmoid() * opacity
        guess = torch.lerp(image, bg, strength) + 0.35 * torch.tanh(logits[:, 2:]) * opacity
        raw = srgb_to_linear(image)
        plate, fg_pm = feasible(raw, srgb_to_linear(guess.clamp(0, 1)), alpha)
        return alpha, plate, fg_pm


def background_radius(signed, dist):
    """Extrapolate measured far-side defocus, without using subject depth for it."""
    outer = (dist < -4).float() * smooth((-signed - 0.25) / 1.75)

    def mean(k, fallback):
        stats = box(torch.cat((outer, outer * (-signed)), 1), k)
        return (stats[:, 1:] + 0.015 * fallback) / (stats[:, :1] + 0.015)

    base = (-signed).clamp_min(0)
    dense = mean(23, mean(47, base))
    return torch.lerp(dense, base, smooth((-dist - 4) / 8))


def layer_mix(signed, dist, radius):
    """An in-focus, far-background correction must yield to a nearer occluder."""
    near = F.max_pool2d(signed, 9, 1, 4)
    outside = F.max_pool2d(torch.where(dist < 0, signed, torch.zeros_like(signed)), 17, 1, 8)
    safe = (1 - smooth((outside - 1.0) / 2.0)) * (1 - smooth((near - 2.0) / 2.0))
    return safe * smooth((radius - 0.35) / 1.3) * smooth((16 - abs(dist)) / 7)


def interior_radius(signed, dist, far_radius):
    """Estimate the defocus of the foreground from points *inside* the track.

    The sign comes from local inverse depth. Subtract the local deviation
    before permitting a radius, taper poorly supported extrapolation and
    enforce foreground-before-background ordering. Keep the existing focus
    on all surfaces whose residual is below a pixel.
    """
    inside = (dist >= 4).float()
    sums = box(torch.cat((inside, inside * signed, inside * signed.square()), 1), 23)
    count = sums[:, :1]
    mean = sums[:, 1:2] / count.clamp_min(1.0e-6)
    dev = (sums[:, 2:] / count.clamp_min(1.0e-6) - mean.square()).clamp_min(0).sqrt()
    value = (mean.abs() - dev).clamp(0, 3.5)
    value = value * smooth((value - 0.75) / 0.75) * smooth((count - 0.025) / 0.2)
    return torch.maximum(mean.sign() * value, -(far_radius - 0.25).clamp_min(0))


def local_evidence(image, distance, previous, following, step=2):
    """Return motion and smooth-subject weights on the unmodified RGB input.

    The finite difference of adjacent signed distances approximates normal
    speed near a single moving contour. It does not resolve tangential motion
    or a track switch. Half a frame of exposure is a heuristic. Use less of
    the off-focus hypothesis where focused hair texture could be lost.
    """
    if step not in (1, 2):
        raise ValueError("One-sided or central difference required")
    speed = (following - previous).abs() / step
    excursion = 0.5 * box(speed, 5)
    motion = excursion.square() / (excursion.square() + 4)
    weights = image.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    gray = (image * weights).sum(1, keepdim=True) * 255
    inner = (distance >= 4).float()
    texture = box((gray - box(gray, 3)).abs() * inner, 23)
    mass = box(inner, 23)
    hf = texture / mass.clamp_min(1.0e-6)
    # Keep the pre-existing 8-bit detail transition of rim_protection,
    # measuring only from the eroded foreground. No class-specific rule.
    smooth_fg = (1 - smooth((hf - 1.25) / 2.25)) * smooth((mass - 0.025) / 0.2)
    return motion, smooth_fg


def motion_blend(focused, offset, image, distance, adjacent):
    if adjacent is None:
        return focused
    motion, soft = local_evidence(image, distance, *adjacent)
    return torch.lerp(focused, offset, motion * soft)


def exterior_conflict(signed, dist):
    """Fallback weight when the extrapolated plate lies well behind a visible exterior pixel.

    Exclude the first pixel at the mask edge because it can straddle both
    surfaces. Beyond that strip keep the original radius evidence whenever
    the extrapolation adds a large fraction of the inferred blur disk.
    """
    r = background_radius(signed, dist)
    gap = r - (-signed).clamp_min(0)
    # Ignore subpixel gaps and soften the transition for large pupils.
    mismatch = smooth((gap - 1.0) / (0.5 * r).clamp_min(1))
    return mismatch * smooth((-dist - 1.0) / 2.0)
