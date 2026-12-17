"""Estimate the fraction of a fixed-focus blur budget present in the input.

For a homogeneous isotropic disk the marginal variance is radius squared
divided by four. The proposed camera adjustment is a variance approximation
at equal focus. A new focus or unknown varying defocus cannot be recovered
from this one scalar.
"""

import math

import cv2
import numpy as np
import torch
from torch import nn

from .ff_defocus import box
from .ff_motion import byte, linear, srgb

SIZE = 112
BINS = 11


def stage(n, c):
    return nn.Sequential(
        nn.Conv2d(n, c, 3, 2, 1),
        nn.GroupNorm(4, c),
        nn.SiLU(),
        nn.Conv2d(c, c, 3, 1, 1),
        nn.GroupNorm(4, c),
        nn.SiLU(),
    )


class InputAperture(nn.Module):
    """Shared patch classifier, with and without a relative disparity estimate."""

    def __init__(self, guided=True):
        super().__init__()
        self.guided = guided
        if guided:
            self.register_buffer("use_depth", torch.tensor(True))
        self.encoder = nn.Sequential(stage(14, 24), stage(24, 36), stage(36, 48), stage(48, 72))
        self.top = nn.Sequential(nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, BINS))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 5:
            raise ValueError("Expected a batch of RGB, mask and signed defocus")
        color, aux = x[:, :3], x[:, 3:5]
        if not self.guided:
            aux = torch.zeros_like(aux)
        features = torch.cat(
            [
                2 * color - 1,
                (color - box(color, 3)) * 30,
                (color - box(color, 7)) * 12,
                (color - box(color, 19)) * 5,
                aux[:, :1],
                aux[:, 1:2] / 12,
            ],
            1,
        ).clamp(-2, 2)
        z = self.encoder(features.contiguous(memory_format=torch.channels_last))
        return self.top(z.mean((2, 3))).float()


def distribution(fraction):
    """Linearly interpolate between the two neighboring radius bins."""
    support = torch.arange(BINS, device=fraction.device, dtype=fraction.dtype)
    return (1 - (fraction[:, None] * (BINS - 1) - support).abs()).clamp_min(0)


def variance(logits):
    centers = torch.linspace(0, 1, BINS, device=logits.device, dtype=torch.float32)
    return logits.float().softmax(1) @ centers.square()


def scale(used):
    if not math.isfinite(used) or used < 0 or used > 1:
        raise ValueError("Expected a finite input variance fraction in [0,1]")
    return math.sqrt(1 - used)


def patches(rgb, mask, disparity, focus, strength):
    """Use full-size pixels so the optical footprint remains in native units."""
    h, w = mask.shape
    if min(h, w) < SIZE or rgb.shape != (h, w, 3) or disparity.shape != mask.shape:
        raise ValueError("Unaligned clip, or frame smaller than one patch")
    if mask.dtype != bool or rgb.dtype != np.uint8 or disparity.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB and disparity plus a boolean mask")
    if not 0 <= focus <= 1 or not 0 < strength < math.inf:
        raise ValueError("Invalid camera")
    rows, cols = h // SIZE, w // SIZE
    y, x = (h % SIZE) // 2, (w % SIZE) // 2
    roi = np.s_[y : y + rows * SIZE, x : x + cols * SIZE]
    joint = np.concatenate([rgb[roi], mask[roi][:, :, None], disparity[roi][:, :, None]], 2)
    tiles = joint.reshape(rows, SIZE, cols, SIZE, 5).transpose(0, 2, 4, 1, 3)
    data = np.ascontiguousarray(tiles.reshape(-1, 5, SIZE, SIZE), dtype="f")
    data[:, :3] /= 255.0
    data[:, 4] = (data[:, 4] / 255.0 - focus) * strength
    return data


def boundary_median(values, occupancy):
    """Use patches that contain both sides of a tracked silhouette."""
    weight = 4.0 * occupancy * (1 - occupancy)
    if not (weight > 0).any():
        return float(np.median(values))
    keep = weight > 0
    y = values[keep]
    indices = np.argsort(y)
    cdf = np.cumsum(weight[keep][indices], dtype=np.float64)
    return float(y[indices[np.searchsorted(cdf, 0.5 * cdf[-1])]])


@torch.inference_mode()
def estimate(net, rows, *, boundary=False):
    """Aggregate patches within each observation and then equally across time."""
    sequence = []
    device = next(net.parameters()).device
    for data in rows:
        x = torch.as_tensor(data, device=device)
        v = variance(net(x)).clamp(0, 1).cpu().numpy()
        if boundary:
            occupancy = data[:, 3].mean((1, 2))
            sequence.append(boundary_median(v, occupancy))
        else:
            sequence.append(float(np.median(v)))
    if not sequence:
        raise ValueError("Supply at least one observation")
    used = float(np.median(sequence))
    return dict(used=used, ratio=math.sqrt(used), remaining=scale(used), per_frame=sequence)


def discontinuity(signed, mask, radius, *, subject_limit=0.5):
    """Relative variation in the predicted signed blur in a target-diameter box."""
    if radius < 0 or not np.isfinite(radius) or not np.isfinite(subject_limit) or subject_limit < 0:
        raise ValueError("Invalid blur support")
    z = np.where(mask, signed.clip(-subject_limit, subject_limit), signed).astype("f")
    side = 2 * int(np.ceil(radius)) + 1
    kernel = np.ones((side, side), dtype="uint8")
    lo, hi = cv2.erode(z, kernel), cv2.dilate(z, kernel)
    return ((hi - lo) / np.maximum(1, abs(hi) + abs(lo))).clip(0, 1)


LUT = linear(np.arange(256, dtype="f") / 255.0)


def dual(raw, full, comp, used, weight):
    """Conditional blend in linear light, with the same weight on all three channels."""
    y = LUT[comp]
    a = LUT[raw] * used + LUT[full] * (1 - used)
    return byte(srgb(y + (a - y) * weight[..., None]))


def adjusted(q, f, used, gate):
    """Reduce relative disparity away from the edge without changing its sign."""
    if not 0 <= f <= 1 or not np.isfinite(gate).all() or gate.min() < 0 or gate.max() > 1:
        raise ValueError("Invalid focus or edge weights")
    if used == 0:
        return q
    a = scale(used)
    return (f + (q - f) * (a + (1 - a) * gate)).clip(0, 1)


def single(raw, rendered, used, gate):
    """Retain a fraction of the input only at transitions in a single render."""
    v = LUT[rendered]
    return byte(srgb(v + (LUT[raw] - v) * (used * gate[..., None])))
