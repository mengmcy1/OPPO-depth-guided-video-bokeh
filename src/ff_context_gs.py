"""Conditional insertion of predicted camera-space surfaces into a frozen scene.

The mixing weight is a pinhole-space estimate of whether an auxiliary surface
exists. It does not depend on aperture or requested focus. Mix the incoming
transmittance on either side at each ordered sheet, before rendering.
"""

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .ff_defocus import smooth
from .ff_disparity import RADIUS as REFERENCE
from .ff_ordered_query import transmittance
from .ff_signed_layers import Ordered, extend


def evidence_gate(context, shape):
    """Require a coherent high-confidence core and taper its contour at native scale."""
    if context.ndim != 4 or context.shape[1] != 4 or context.shape[0] != 1:
        raise ValueError("One registered order map required")
    prob = context[:, :1].sigmoid()
    # A 3x3 neighborhood with at least four probable cells suppresses speckles
    # without requiring a large tracked object on both sides.
    clear = F.avg_pool2d((prob > 0.80).float(), 3, 1, 1) >= 0.40
    if torch.count_nonzero(clear) < 16:
        return None
    weight = F.max_pool2d(prob * clear, 5, 1, 2)
    return F.interpolate(smooth((weight - 0.5) / 0.45), size=shape, mode="bilinear", align_corners=False)


def qualify(cue, prediction):
    if cue is None:
        return None
    # Do not let an amodal prediction fully behind the actor trigger an edit.
    n, s, m, _ = prediction.alpha
    visible = n + (1 - n) * (1 - s) * m
    signal = cue * smooth((visible - 0.35) / 0.50)
    if not (signal > 0.45).any():
        return None
    # The change includes the transition through mixed sensor samples.
    return F.max_pool2d(signal, 9, 1, 4)


def bounded_components(weight, guide):
    """Verify two depth transitions across the short axis of a detected sheet.

    A single broad surface can create two false edge strips. Require evidence
    on both sides of the same strip in a fixed sensor gauge. The requested
    aperture and focus do not enter. Keep or reject whole components.
    """
    if weight.ndim != 2 or weight.shape != guide.shape or weight.dtype != np.uint8:
        raise ValueError("Expected a quantized confidence map and an aligned guide")
    n, lab, stats, _ = cv2.connectedComponentsWithStats((weight > 0).astype("uint8"))
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if max(w, h) < 24 or area < 64:
            continue
        rect = np.s_[y : y + h, x : x + w]
        yy, xx = np.where((lab[rect] == i) & (weight[rect] >= 115))
        if len(yy) < 24:
            continue
        yy += y
        xx += x
        z = guide
        if w > h:
            xx, yy, z = yy, xx, guide.T
        # Use rows or columns, according to the longer side of the region.
        start = np.full(z.shape[0], z.shape[1], np.int32)
        end = np.full(z.shape[0], -1, np.int32)
        np.minimum.at(start, yy, xx)
        np.maximum.at(end, yy, xx)
        rows = np.flatnonzero(end >= start)
        lo, hi = start[rows], end[rows]
        gap = ((hi - lo + 1) // 4).clip(4, 12)
        ok = (lo > gap + 2) & (hi + gap + 2 < z.shape[1])
        if ok.sum() < 24:
            continue

        def profile(pos):
            cols = pos[ok, None] + np.arange(-2, 3)
            return np.median(z[rows[ok, None], cols], axis=1)

        residual = profile((lo + hi) // 2) - np.maximum(profile(lo - gap), profile(hi + gap))
        # Half a calibrated pixel on at least a third of the section.
        # Occlusions may interrupt the remaining rows.
        keep[i] = np.count_nonzero(residual * (0.8 * REFERENCE) > 0.5) * 3 >= ok.sum()
    return keep[lab]


def validate_depth(weight, guide):
    if weight is None:
        return None
    candidate = (weight[0, 0] * 255.0).round().byte().cpu().numpy()
    keep = bounded_components(candidate, guide)
    if not keep.any():
        return None
    return weight * torch.as_tensor(keep, device=weight.device)


def unclaimed(weight, base):
    """Do not replace a surface already explained by a tracked or nearer layer.

    Decide once for each connected candidate. Estimate the average fraction
    of incident light reaching the backing *before* any new layer is added.
    """
    if weight is None:
        return None
    transmission = 1 - base.alpha
    if base.blocker is not None:
        transmission = transmission * (1 - base.blocker[0][None, 3:4])
    w = weight[0, 0].detach().cpu().numpy()
    t = transmission[0, 0].detach().cpu().numpy()
    n, regions = cv2.connectedComponents((w > 0).astype("uint8"))
    ids = regions.reshape(-1)
    total = np.bincount(ids, weights=w.reshape(-1), minlength=n)
    clear = np.bincount(ids, weights=(t * w).reshape(-1), minlength=n)
    keep = clear > 0.5 * total
    keep[0] = False
    if not keep.any():
        return None
    return weight * torch.as_tensor(keep[regions], device=weight.device)


def verified_front(weight, proposal, guide, anchor):
    """Only add a sheet if two measurements agree it is in front.

    Decide once per connected component. Include its soft boundary even
    if only the core yields an independent depth observation. Require a
    majority of visible auxiliary mass to be supported by *both* signals.
    """
    if weight is None:
        return None
    n, s, m, _ = proposal.alpha
    distance = (torch.as_tensor(guide, device=n.device) - float(anchor)) * (0.8 * REFERENCE)
    visible = n + (1 - n) * (1 - s) * m
    measurements = (
        torch.cat([weight, weight * visible, weight * n * (distance > 0.5)], dim=1)[0].detach().cpu().numpy()
    )
    w, total, support = measurements
    count, ids = cv2.connectedComponents((w > 0).astype("uint8"))

    def sum_by_area(v):
        return np.bincount(ids.ravel(), weights=v.ravel(), minlength=count)

    keep = 2 * sum_by_area(support) > sum_by_area(total)
    keep[0] = False
    if not keep.any():
        return None
    return weight * torch.as_tensor(keep[ids], device=weight.device)


def combine(colors, alpha, extra, new_alpha, g):
    """Interpolate per-layer premultiplied radiance, never ordered depths.

    Conditional ownership uses the probability of reaching each layer as
    seen in each separate decomposition. The last alpha must be one. At a
    hidden layer with no incident mass, use the given mixture unchanged.
    """

    def ratio(num, den, fallback):
        return torch.where(den > 1.0e-7, num / den.clamp_min(1.0e-7), fallback)

    t0 = transmittance(alpha) * (1 - g)
    t1 = transmittance(new_alpha) * g
    chance = ratio(t1, t0 + t1, g)
    mixed = torch.lerp(alpha, new_alpha, chance)
    fractional = ratio(chance * new_alpha, mixed, chance).clamp(0, 1)
    color = torch.lerp(colors, extra, fractional)
    return color, mixed, fractional


def insert(base, proposal, weight, scale=1.0, *, ordered=False):
    """Represent a base near/actor/far scene and a four-layer proposal in one gauge."""
    if not 0 < scale <= 1.0001:
        raise ValueError("Expected transported disparity in the base camera units")
    if base.hidden is not None or base.alpha.shape != weight.shape:
        raise ValueError("Use the materialized Query radiance and matching sensor extent")
    blank = torch.zeros_like(base.alpha)

    def straight(pm, alpha):
        return (pm / alpha.clamp_min(1.0e-8)).clamp(0, 1)

    if base.blocker is not None:
        tex, depth = base.blocker
        n = tex[None, 3:4]
        first = straight(tex[None, :3], n)
        z = depth[None, None]
    else:
        n = blank
        first = proposal.colors[0]
        z = proposal.disparity[0]
    colors = torch.stack([first, straight(base.fg, base.alpha), proposal.colors[2], base.bg])
    a = torch.stack([n, base.alpha, blank, 1 - blank])
    rgb, alpha, share = combine(colors, a, proposal.colors, proposal.alpha, weight)
    # Interior reconstruction is needed only behind the inserted support.
    clear = (1 - base.alpha) * (1 - n) * (1 - weight)
    bg = base.d[:, 1:2]
    estimated = extend(bg, clear.square(), torch.full_like(bg, 1 - scale), 55)
    background = torch.lerp(bg, estimated.clamp_max(1), weight)
    if ordered:
        # The original exterior may be closer than the actor. Where it is
        # shared with an inserted surface it must not become a "rear" layer
        # whose disparity exceeds the actor's. Use the predicted farther
        # neighborhood. Keep every untouched exterior exactly as it was.
        reliable = (1 - alpha[0]) * (1 - alpha[1]) * (1 - alpha[2]) * (1 - weight) * (background < 1)
        fill = extend(background, reliable.square(), torch.full_like(bg, 1 - scale), 55)
        conflict = (weight > 0) & (background > 1)
        background = torch.where(conflict, fill.clamp_max(1.0), background)
    near = 1 + scale * (proposal.disparity[0] - 1)
    if base.blocker is not None:
        near = torch.lerp(z, near, share[0])
    middle = 1.0 - (1.0 - background) * (1.0 - proposal.disparity[2])
    disparity = torch.stack((near, 1.0 - blank, middle, background))
    main, sky = base.gs.split(6, 1)
    old_top = base.blocker_axes[None] if base.blocker_axes is not None else main
    gs = torch.stack([old_top, main, proposal.gauss[2], sky])
    axes = torch.lerp(gs, proposal.gauss, share)
    return Ordered(
        rgb,
        alpha,
        disparity,
        axes,
        proposal.logits,
        torch.cat([near - 1, 1 - middle], 1),
        proposal.read * share,
    )


def changed_area(weight, radius):
    """Conservative sensor support for finite-aperture replacement."""
    # Largest allowed learned distance 1+1.58 from the far focus. Keep
    # extra space for the separable pupil prefilter and projected kernels.
    extent = math.ceil(max(radius * 4.25, 1.0)) + 16
    horizontal = F.max_pool2d(weight, (1, 2 * extent + 1), 1, (0, extent))
    return F.max_pool2d(horizontal, (2 * extent + 1, 1), 1, (extent, 0)) > 0
