"""Aperture quadrature and local backing for camera-aligned Gaussian layers."""

import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .ovg_connected_depth import DIRECTIONS, edge_slices


def sensor_variance(radius, back_radius, distance, samples, scale):
    """Split the budget of one pupil cell between source and sensor.

    A normalized five-tap binomial has variance one. Mix at most one
    pixel squared and at most half the nominal filter variance on the
    background. Do not relocate variance across a depth jump, a second
    surface, an in-focus texel or the learned 16px silhouette band.
    """
    from .ff_defocus import smooth

    a = radius[None, None]
    span = (F.max_pool2d(a, 5, 1, 2) + F.max_pool2d(-a, 5, 1, 2))[0, 0]
    v = (0.5 * (radius * scale).square() / (4 * samples)).clamp_max(1.0)
    v = v * smooth((-distance - radius.abs() - 16.0) / 4.0)
    v = v * smooth(-radius - 1.0) * smooth((1.25 - span) / 0.75)
    return v * smooth(1.0 - 2.0 * (back_radius - radius).abs())


def filter_sensor(rgb, variance):
    """Apply the sensor share in linear light. Constants are unchanged."""
    weights = rgb.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16
    taps = torch.outer(weights, weights)[None, None].expand(rgb.shape[-1], 1, 5, 5).contiguous()
    x = F.pad(rgb.movedim(2, 0)[None], (2, 2, 2, 2), mode="replicate")
    filtered = F.conv2d(x, taps, groups=rgb.shape[-1])[0].movedim(0, 2)
    return torch.lerp(rgb, filtered, variance[..., None])


def prefilter(rgb, radius, samples, scale=1.0, *, transfer=None):
    """Filter source radiance within a depth layer before a finite pupil sum.

    A disk of equal area to one pupil sample has projected radius R/sqrt(N).
    Its variance along either axis is R^2/(4*N). Approximate it by separable
    Gaussian weights, rejecting samples across signed-defocus jumps.
    """
    if samples < 2 or scale == 0:
        return rgb
    sigma = radius.abs() * scale / (2 * math.sqrt(samples))
    if transfer is not None:
        sigma = (sigma.square() - transfer).clamp_min(0).sqrt()
    span = min(12, math.ceil(3 * float(sigma.max())))
    if span == 0:
        return rgb
    inv = 0.5 / sigma.clamp_min(0.05).square()
    x = rgb
    h, w = sigma.shape
    for dim in [1, 0]:
        total = x
        mass = torch.ones_like(radius)
        packed = torch.cat((x, radius[..., None]), dim=2).movedim(2, 0)
        pad = (span, span, 0, 0) if dim == 1 else (0, 0, span, span)
        extended = F.pad(packed, pad, mode="replicate").movedim(0, 2)
        for j in range(-span, span + 1):
            if j == 0:
                continue
            tap = extended.narrow(dim, j + span, w if dim == 1 else h)
            # Filter premultiplied RGBA with the same spatial weights as RGB.
            weight = torch.exp(-j * j * inv - 0.5 * ((tap[..., -1] - radius) / 0.7).square())
            total = total + tap[..., :-1] * weight[..., None]
            mass = mass + weight
        x = total / mass[..., None]
    return torch.where((sigma < 0.25)[..., None], rgb, x)


def _spread(seed, rgb, coc):
    """Extrapolate a local estimate using only the donor side of a step."""
    weight = seed.astype("f")

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), 2.5, borderType=cv2.BORDER_REPLICATE)

    # The normalized neighbourhood excludes mixed pixels next to the step.
    values = blur(np.dstack((rgb, coc)) * weight[..., None]) / np.maximum(blur(weight), 1.0e-6)[..., None]
    dist, labels = cv2.distanceTransformWithLabels(
        (~seed).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros((int(labels.max()) + 1, 4), "f")
    lut[labels[seed]] = values[seed]
    picked = lut[labels]
    return dist, picked[..., :3], picked[..., 3]


def step_backing(rgb, fields, mask, focus, lens_px, *, resolve=False):
    """Estimate a farther donor strip at untracked depth discontinuities.

    The two radius maps are used only to find ordered neighbours. They are
    computed from the front layer, without target or segmentation labels.
    """
    z = fields["z"]
    coc = (1 / z - 1 / float(focus)) * lens_px

    def limits(r):
        kernel = np.ones((2 * r + 1, 2 * r + 1), "uint8")
        return cv2.erode(coc, kernel), cv2.dilate(coc, kernel)

    lo, hi = limits(2)
    low, high = limits(9)
    reliable = (hi - lo < 1.25) & (~mask)
    near = reliable & (coc - low > 3.0)
    far = reliable & (high - coc > 3.0)
    if not near.any() or not far.any():
        return rgb, fields, {}
    dn, near_rgb, nr = _spread(near, rgb, coc)
    df, far_rgb, fr = _spread(far, rgb, coc)
    gap = nr - fr
    valid = (gap > 3.0) & (dn <= gap + 5) & (df <= gap + 5) & (~mask)
    # The tracked silhouette has a separate visibility estimate.
    distance = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
    valid &= (distance > np.maximum(gap, 4.0)) & (coc >= fr - 1.5) & (coc <= nr + 1.5)
    # Exclude ordinary slopes and conflicting or unrelated neighbourhoods.
    valid &= dn + df <= gap + 8
    front = z.copy()
    visible = rgb
    edited = np.zeros_like(mask)
    if resolve:
        edge = valid & (hi - lo > 1.25) & (dn <= 7) & (df <= 7)
        dc = near_rgb - far_rgb
        norm = np.square(dc).sum(-1)
        prior = np.clip((coc - fr) / np.maximum(gap, 0.01), 0, 1)
        alpha = np.clip(((dc * (rgb - far_rgb)).sum(-1) + 0.01 * prior) / (norm + 0.01), 0, 1)
        edge &= norm > 0.015
        edited = edge
        coc = np.where(edge, np.where(alpha > 0.5, nr, fr), coc)
        front[edge] = 1 / (1 / float(focus) + coc[edge] / lens_px)
        visible = np.where((edge & (alpha <= 0.5) & (alpha > 0.1))[..., None], far_rgb, rgb)
    inside = valid & (coc > fr + 2.0)
    rear_z = np.maximum(fields["z2"], front)
    rear_z[inside] = 1 / np.maximum(1 / float(focus) + fr[inside] / lens_px, 1.0e-6)
    rear_rgb = np.where(inside[..., None], far_rgb, fields["rear"])
    tears = fields["tears"].copy()
    for i, d in enumerate(DIRECTIONS):
        a, b = edge_slices(*d)
        tears[i][a] |= (edited[a] | edited[b]) & (abs(coc[a] - coc[b]) > 1.0)
    return (
        visible,
        dict(fields, z=front, z2=np.maximum(rear_z, front), rear=rear_rgb, tears=tears),
        {"count": int(inside.sum()), "front": int(edited.sum())},
    )


def rim_protection(gray, mask):
    """Estimate evidence for preserving focus using texture inside the tracked subject.

    gray is the original input in sRGB luma units (0..255). Do not borrow
    high frequencies from grass or another surface outside the track.
    """
    gray = gray.astype(np.float32)
    distance = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
    high = np.abs(gray - cv2.blur(gray, (3, 3)))
    support = (distance > 3).astype(np.float32)
    mass = cv2.GaussianBlur(support, (0, 0), 3.0)
    detail = cv2.GaussianBlur(high * support, (0, 0), 3.0) / np.maximum(mass, 1.0e-6)
    t = np.clip((detail - 1.25) / 2.25, 0, 1)
    # Thin or unsupported tracks should retain protection.
    keep = np.where(mass > 0.003, t * t * (3 - 2 * t), 1.0)
    return distance, keep


def supported_protection(keep, signed_radius, width=6):
    """Do not relax the matte if the pupil motion can cross the entire transition.

    The outward donor may be another foreground occluder. Only relax a
    negative (farther than focused) defocus estimate. The extra fade of
    half the strip width keeps the switch continuous.
    """

    def fade(x):
        a = np.clip(x, 0, 1)
        return a * a * (3 - 2 * a)

    reach = cv2.dilate(np.abs(signed_radius), np.ones((2 * width + 1, 2 * width + 1), "uint8"))
    within = 1 - fade((reach - width) / (0.5 * width))
    far = fade((-signed_radius - 0.5) / 1.5)
    return 1 - (1 - keep) * within * far
