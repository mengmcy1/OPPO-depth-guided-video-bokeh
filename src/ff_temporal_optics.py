"""Experimental two-sided filtering of signed lens radii and mixture probabilities.

The renderer always projects the current exposure. No previous output,
RGB warp or labels enter the radiance or the learned color basis.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def gray_small(bgr, shape):
    h, w = shape
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (w // 2, h // 2), interpolation=cv2.INTER_AREA)


def motion_pair(a, b):
    """Independent from DIS correspondences used by the evaluation."""

    def one(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, 0.5, 4, 17, 3, 5, 1.2, 0)

    return one(a, b), one(b, a)


def field(values, device):
    return torch.as_tensor(values, device=device, dtype=torch.float32)[None, None]


def image_fields(bgr, mask, q, focus, scale, device="cuda"):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if gray.shape != mask.shape:
        gray = cv2.resize(gray, mask.shape[::-1], interpolation=cv2.INTER_AREA)
    return torch.cat([field(gray, device), field(mask, device), field((q - focus) * scale, device)], 1)


def warp(m, grid):
    return F.grid_sample(m, grid, align_corners=False, padding_mode="border")


def transport(reference, other, forward, back):
    """Map from the reference pixel to the adjacent frame, with a soft cycle test."""
    h, w = reference.shape[-2:]
    if forward.shape != back.shape or forward.shape[-1] != 2 or other.shape != reference.shape:
        raise ValueError("Mismatched flow or image grids")
    sy, sx = forward.shape[:2]
    device = reference.device
    uv = torch.as_tensor(np.concatenate([forward, back], axis=2), device=device, dtype=torch.float32)
    motion = F.interpolate(uv.permute(2, 0, 1)[None], size=(h, w), mode="bilinear", align_corners=False)
    motion *= torch.tensor([w / sx, h / sy] * 2, device=device)[None, :, None, None]
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    xy = torch.stack([x, y], 0)[None] + motion[:, :2]
    valid = (xy[:, 0:1] >= 0) & (xy[:, 0:1] <= w - 1) & (xy[:, 1:2] >= 0) & (xy[:, 1:2] <= h - 1)
    grid = ((xy.permute(0, 2, 3, 1) + 0.5) * torch.tensor([2.0 / w, 2.0 / h], device=device)) - 1.0
    cycle = warp(motion[:, 2:], grid) + motion[:, :2]
    residual = cycle.square().sum(1, keepdim=True)
    g, m, d = reference.split(1, dim=1)
    a, b, c = warp(other, grid).split(1, dim=1)
    # Do not mix across the selected surface or change depth order.
    support = valid & ((b - m).abs() < 0.05) & ((d * c >= 0) | ((d.abs() <= 1) & (c.abs() <= 1)))
    confidence = support.float() / ((1 + residual) * (1 + ((a - g) / 16).square()))
    return grid, c, confidence


@dataclass
class Path:
    before: torch.Tensor
    after: torch.Tensor
    weight: torch.Tensor
    delta: torch.Tensor


def trajectory(current, before, after, reverse_pair, next_pair):
    """A symmetric kernel preserves constant or linearly changing signed defocus."""
    gm, a, left = transport(current, before, *reverse_pair)
    gp, b, right = transport(current, after, *next_pair)
    _, mask, d = current.split(1, dim=1)
    centre = (a + b) * 0.5
    curvature = centre - d
    same_side = centre * d >= 0
    # Two pixels is the width of the transition through the one-pixel
    # in-focus band. Very large deviations are likely surface switches.
    weight = 0.5 * torch.minimum(left, right) / (1 + (curvature / 2.0).square())
    delta = curvature * weight * (1 - mask) * same_side
    return Path(gm, gp, weight, delta)


def mix(current, before, after, path):
    adjacent = 0.5 * (warp(before, path.before) + warp(after, path.after))
    return torch.lerp(current, adjacent, path.weight)


def recombine(head, data, probabilities):
    """Inject a new R1 mixture under the same shutter blend at both focus settings."""
    from .ff_defocus import guarded
    from .ff_shutter import background_radius, layer_mix

    images, x, _ = data
    signed = x[:, 13:14]
    distance = x[:, 12:13]
    trust = layer_mix(signed, distance, background_radius(signed, distance))
    proposal = head(x, probabilities=probabilities)
    low = guarded(x, proposal, control=images["projected"], variant="low")
    # joint_lens interpolates both arms with the same trust. Shutter
    # motion_blend therefore preserves the (1-trust) fallback coefficient.
    return (images["adaptive"] + (low - images["low"]) * (1 - trust)).clamp(0, 1)
