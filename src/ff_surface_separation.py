"""Color and coverage of a detected surface with a fixed central image."""

from dataclasses import replace

import torch
from torch.nn import functional as F

from .ff_defocus import box, smooth
from .ff_shutter import feasible


def required(raw, background):
    """Smallest shared opacity admitting raw = premul + (1-alpha) * background."""
    a = torch.where(
        background > raw,
        (background - raw) / background.clamp_min(1.0e-7),
        (raw - background) / (1.0 - background).clamp_min(1.0e-7),
    )
    return a.amax(1, keepdim=True).clamp(0, 1)


def layers(scene):
    top, _ = scene.blocker
    a = top[None, 3:4]
    behind = scene.fg + (1 - scene.alpha) * scene.bg
    raw = (top[None, :3] + (1 - a) * behind).clamp(0, 1)
    return raw, a, behind


def repaint(scene, alpha, behind, active):
    """Re-allocate premultiplied colors on both sides. Never alter geometry."""
    raw, old, _ = layers(scene)
    top, z = scene.blocker
    residual, emission = feasible(raw, behind, alpha)
    sky, actor = feasible(residual, scene.bg, scene.alpha)
    near = torch.cat([torch.where(active, emission, top[None, :3]), torch.where(active, alpha, old)], 1)
    return replace(
        scene,
        blocker=(near[0], z),
        fg=torch.where(active, actor, scene.fg),
        bg=torch.where(active, sky, scene.bg),
    )


def local_estimate(raw, weight):
    """Expand the neighborhood only when it contains too little reliable color."""
    value = raw
    support = torch.zeros_like(weight)
    pack = torch.cat([weight * raw, weight], 1)
    for width in (55, 25, 11):
        out = box(pack, width)
        mass = out[:, 3:]
        confidence = smooth(mass / 0.13)
        value = torch.lerp(value, out[:, :3] / mass.clamp_min(1.0e-6), confidence)
        support = torch.maximum(support, confidence)
    return value, support


def inferred(raw, a, behind):
    """Estimate mixing fractions only where both observed materials agree.

    No extension outside detected support, and no inherited colors or alpha.
    An uncertain sample stays on its original decomposition.
    """
    inside = a**8
    outside = (1 - F.max_pool2d(a, 5, 1, 2)) ** 6
    f, fn = local_estimate(raw, inside)
    b, bn = local_estimate(raw, outside)
    direction = f - b
    contrast = direction.square().mean(1, keepdim=True).sqrt()
    fit = ((raw - b) * direction).sum(1, keepdim=True) / direction.square().sum(1, keepdim=True).clamp_min(
        1.0e-6
    )
    fit = fit.clamp(0, 1)
    mismatch = (torch.lerp(b, f, fit) - raw).square().mean(1, keepdim=True).sqrt()
    reliable = fn * bn * smooth((a - 0.025) / 0.18) * smooth((contrast - 0.025) / 0.10)
    reliable = reliable * torch.exp(-(mismatch / (0.028 + 0.16 * contrast)).square())
    # Never lower an existing high-opacity sample. Respect the lower
    # bound whenever the local pair explains the observation closely.
    desired = torch.maximum(required(raw, b), fit)
    alpha = torch.lerp(a, torch.maximum(desired, a), reliable)
    estimate = torch.lerp(behind, b, reliable)
    return alpha, estimate, reliable


def separate(scene, *, clear_back=False):
    if scene.blocker is None:
        return scene
    raw, alpha, behind = layers(scene)
    new, estimate, confidence = inferred(raw, alpha, behind)
    if clear_back:
        # The widest color neighborhood spans 55 sensor pixels. Use a
        # two-material solve only away from the third (subject) surface.
        available = 1 - F.max_pool2d(scene.alpha, 55, 1, 27)
        new = torch.lerp(alpha, new, available)
        estimate = torch.lerp(behind, estimate, available)
        confidence = confidence * available
    return repaint(scene, new, estimate, confidence > 0)
