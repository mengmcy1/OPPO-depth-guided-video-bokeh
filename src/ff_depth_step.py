"""Aperture-independent cues for untracked discontinuities in camera-space disparity.

Input height is relative inverse depth in units of one nominal pupil, increasing
towards the camera. It is independent of the current focus and requested
aperture. All local features are also invariant to an additive disparity offset.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_defocus import box, smooth


def peak(x, k):
    return F.max_pool2d(F.max_pool2d(x, (1, k), 1, (0, k // 2)), (k, 1), 1, (k // 2, 0))


def span(x, k):
    return peak(x, k) + peak(-x, k)


class Cues(NamedTuple):
    x: torch.Tensor
    depth_fraction: torch.Tensor
    matte: torch.Tensor
    width: torch.Tensor
    sign: torch.Tensor
    near: torch.Tensor
    far: torch.Tensor
    confidence: torch.Tensor


def features(rgb, height):
    """Local plateaus and a color-line prior, evaluated on the native grid."""
    if rgb.ndim != 4 or rgb.shape[1] != 3 or height.shape != rgb[:, :1].shape:
        raise ValueError("Expected RGB and matching disparity on a common grid")
    # Suppress isolated disparity outliers before estimating the two endpoints.
    lowpass = box(height, 3)
    near = peak(lowpass, 17)
    far = -peak(-lowpass, 17)
    width = (near - far).clamp_min(0.0)
    p = ((height - far) / width.clamp_min(0.75)).clamp(0, 1)
    sign = p * 2 - 1
    seed = smooth((sign.abs() - 0.5) / 0.4)
    good = seed * (1 - smooth((span(height, 3) - 0.65) / 1.35))
    a = good * (p >= 0.5)
    b = good * (p < 0.5)
    obs = srgb_to_linear(rgb)
    stats = box(torch.cat([a, b, obs * a, obs * b], 1), 13)
    ma, mb, fg, bg = stats.split([1, 1, 3, 3], 1)
    fg = (fg + 0.002 * obs) / (ma + 0.002)
    bg = (bg + 0.002 * obs) / (mb + 0.002)
    v = fg - bg
    norm = v.square().sum(1, keepdim=True)
    mass = smooth(torch.minimum(ma, mb) * 12)
    strength = mass * smooth(norm / 0.04)
    fraction = (((obs - bg) * v).sum(1, keepdim=True) + 0.005 * p) / (norm + 0.005)
    matte = torch.lerp(p, fraction.clamp(0, 1), strength)
    x = torch.cat(
        [
            2 * rgb - 1,
            9 * (rgb - box(rgb, 3)),
            sign,
            2 * matte - 1,
            strength,
            2 * mass - 1,
            4 * (obs - fg),
            4 * (obs - bg),
            width / 8 - 1,
            5 * (p - box(p, 3)),
            (height - box(height, 5)) * 0.5,
        ],
        dim=1,
    )
    return Cues(x.clamp(-2, 2), p, matte, width, sign, near, far, mass)


class StepHead(nn.Module):
    """Predict continuous coverage and two oriented 3-way pair distributions.

    Pairs are (x,y)->(x+1,y) and (x,y)->(x,y+1), respectively. Status 0
    denotes continuity, 1 means the current pixel is in front, 2 the reverse.
    """

    def __init__(self):
        super().__init__()

        def conv(c, k, d=1):
            return nn.Sequential(nn.Conv2d(c, k, 3, padding=d, dilation=d), nn.SiLU())

        self.local = nn.Sequential(conv(19, 24), conv(24, 24))
        self.context = nn.Sequential(conv(24, 32, 2), conv(32, 32, 3), conv(32, 24))
        self.predict = nn.Sequential(conv(48, 24), nn.Conv2d(24, 7, 1))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, cues):
        local = self.local(cues.x.contiguous(memory_format=torch.channels_last))
        result = self.predict(torch.cat([local, self.context(local)], 1)).float()
        logits = 3 * cues.sign + result[:, :1]
        return logits, result[:, 1:].unflatten(1, (2, 3))


def pair_labels(a):
    """Directed neighboring pairs. Image boundaries are ignored."""
    fg = a[:, 0] >= 0.5
    labels = torch.full((len(a), 2, *a.shape[-2:]), -1, dtype=torch.long, device=a.device)
    for i, dim in enumerate((-1, -2)):
        left, right = fg.narrow(dim, 0, fg.size(dim) - 1), fg.narrow(dim, 1, fg.size(dim) - 1)
        labels[:, i].narrow(dim, 0, fg.size(dim) - 1).copy_((left != right) * (1 + right.long()))
    return labels


class StepVerifier(nn.Module):
    """Validate a proposed depth transition from a neighborhood, not a single pair.

    Supervised on positive/negative crops with identical disparity. The output
    has support only where requested by geometry. No absolute depth or focus.
    """

    def __init__(self):
        super().__init__()
        blocks = []
        channels = 19
        for width, dilation in [(20, 1), (24, 1), (24, 2), (24, 4), (24, 2), (16, 1)]:
            blocks.extend((nn.Conv2d(channels, width, 3, padding=dilation, dilation=dilation), nn.SiLU()))
            channels = width
        self.body = nn.Sequential(*blocks, nn.Conv2d(channels, 1, 1))

    def forward(self, cues):
        return self.body(cues.x.contiguous(memory_format=torch.channels_last)).float()
