"""Retrieve the tracked surface or farther colour behind an intervening layer.

All operations precede the lens integral. No refocusing control is required.
"""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_defocus import box, smooth
from .ff_shutter import feasible


def _grid(flow):
    h, w = flow.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    pos = torch.stack([x, y], -1) + 0.5
    return (pos + flow.permute(0, 2, 3, 1)) * flow.new_tensor([2 / w, 2 / h]) - 1


def _sample(x, displacement):
    return F.grid_sample(x, _grid(displacement), align_corners=False)


def separate_motion(components, frames, tracks, forward):
    """Reject a long stripe carried along with the subject, e.g. a strap.

    Compare the source colour after compensating for subject motion. Require
    evidence of a change in at least two different observations. Ignore
    off-sensor projections. This is an optional test for a moving subject.
    """
    if not components.any():
        return components
    selected = box(tracks[:1], 9)[0, 0] > 0.9
    if not selected.any():
        return np.zeros_like(components)
    drift = forward[:, :, selected].median(2).values[..., None, None]
    mask = torch.as_tensor(components, device=forward.device).long()
    y, x = torch.where(mask > 0)
    pos = torch.stack([x, y], -1) + 0.5
    h, w = components.shape
    uv = (pos[None, :, None] + drift.permute(0, 2, 3, 1)) * pos.new_tensor([2 / w, 2 / h]) - 1
    valid = (uv.abs() < 1).all(-1)[..., 0]
    aligned = F.grid_sample(frames[1:], uv, align_corners=False)[..., 0]
    diff = (aligned - frames[:1, :, y, x]).abs().mean(1)
    groups = mask[y, x][None].expand(len(diff), -1)
    shape = (len(diff), int(components.max()) + 1)
    count = diff.new_zeros(shape).scatter_add_(1, groups, valid.float())
    changed = diff.new_zeros(shape).scatter_add_(1, groups, (valid & (diff > 0.05)).float())
    keep = ((count >= 16) & (changed > count * 0.5)).sum(0) >= 2
    return (mask * keep[mask]).cpu().numpy()


class Retrieval(NamedTuple):
    rgb: torch.Tensor
    weight: torch.Tensor
    shuffled: torch.Tensor


def retrieve(frames, tracks, forward, backward, opacity):
    """Two flows are extrapolated only from pixels visible next to the occluder.

    A donor must project onto the requested side of the tracked contour.
    Downweight samples that move with the occluder or fail the round trip.
    A different frame can reinforce the observation. A lone donor retains
    10 percent of its weight before normalisation.
    """
    n = len(forward)
    if n < 2 or len(frames) != n + 1 or len(tracks) != len(frames) or forward.shape != backward.shape:
        raise ValueError("Need a centre frame, tracked donors and reciprocal displacements")
    clear = 1 - F.max_pool2d(opacity, 7, 1, 3)

    def extend(weight):
        mean = box(weight, 49)
        flow = box(forward * weight, 49) / mean.clamp_min(1e-6)
        return flow, smooth(mean / 0.12)

    post, _ = extend(opacity.square())
    donors = torch.cat([frames[1:], tracks[1:], backward, torch.ones_like(tracks[1:])], 1)
    same = opacity.expand(n, -1, -1, -1)
    identity = torch.eye(n, device=frames.device, dtype=torch.bool)[:, :, None, None]
    for front in [True, False]:
        desired = tracks[:1] if front else 1 - tracks[:1]
        displacement, supported = extend(clear.square() * box(desired, 5).square())
        rgb, layer, reverse, valid = _sample(donors, displacement).split([3, 1, 2, 1], 1)
        # Test the donor against the extrapolated near motion even if the
        # directly estimated flow on an occlusion is inaccurate.
        overlap = _sample(same, displacement - post)
        reciprocal = (reverse + displacement).square().sum(1, keepdim=True)
        usable = (layer if front else 1 - layer) * valid * (1 - overlap).clamp(0, 1)
        mass = usable * (1 / (1 + reciprocal / 9))
        error = (rgb[:, None] - rgb[None]).square().mean(2)
        other = (usable[:, 0][None] / (1 + error / 0.05**2)).masked_fill(identity, 0).amax(1)[:, None]
        weights = mass * (0.1 + 0.9 * other)
        total = weights.sum(0, keepdim=True)
        normalized = weights / total.clamp_min(1e-6)
        strength = smooth((opacity - 0.35) / 0.60) * supported * (total / (0.5 + total))
        choice = srgb_to_linear(rgb.clamp(0, 1))
        # Horizontal half-image permutation of the source colours holds the
        # accepted locations, relative weights and mass fixed.
        shuffled = _sample(frames[1:].roll(frames.size(3) // 2, 3), displacement)
        yield Retrieval(
            (normalized * choice).sum(0, keepdim=True),
            strength,
            (normalized * srgb_to_linear(shuffled.clamp(0, 1))).sum(0, keepdim=True),
        )


def recover(scene, track=None, far=None, *, shuffle=False):
    """Edit two hidden colours and preserve all coverages and the central image."""
    top, depth = scene.blocker
    rgb = top[None, :3]
    opacity = top[None, 3:4]
    behind = scene.fg + (1.0 - scene.alpha) * scene.bg
    raw = rgb + (1.0 - opacity) * behind
    fg, bg = scene.fg, scene.bg

    def value(hit):
        return hit.shuffled if shuffle else hit.rgb

    if track is not None:
        fg = torch.lerp(fg, scene.alpha * value(track), track.weight)
    if far is not None:
        bg = torch.lerp(bg, value(far), far.weight)
    accepted, near = feasible(raw, fg + (1.0 - scene.alpha) * bg, opacity)
    rear, front = feasible(accepted, bg, scene.alpha)
    used = torch.zeros_like(opacity, dtype=torch.bool)
    if track is not None:
        used |= track.weight > 0
    if far is not None:
        used |= far.weight > 0
    new_top = torch.cat([torch.where(used, near, rgb), opacity], 1)[0]
    return replace(
        scene, fg=torch.where(used, front, scene.fg), bg=torch.where(used, rear, scene.bg),
        blocker=(new_top, depth),
    )
