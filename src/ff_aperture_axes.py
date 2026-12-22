"""Optical supervision for a per-surface Gaussian shape, without test-view fitting."""

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from .ff_optical_gs import bounded_sheet


def context(bank, plate):
    """Dense training features. No pupil coordinates, focus or reference colors."""
    d = torch.stack((bank.near, bank.far))[:, None]
    rear = torch.cat((bank.raw[None], plate[None]))
    coverage = torch.stack([bank.alpha, 1.0 - bank.alpha])[:, None]

    def mean(x):
        return F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)

    gradient_y, gradient_x = torch.gradient(d, dim=(-2, -1))
    residual = d - mean(d)
    deviation = mean(residual.abs())
    y, x = torch.gradient(coverage, dim=(-2, -1))
    return torch.cat(
        [
            d,
            coverage,
            x,
            y,
            mean(coverage),
            gradient_x * 12,
            gradient_y * 12,
            residual * 18,
            deviation * 24,
            (rear - mean(rear)) * 5,
        ],
        1,
    ).clamp(-2, 2)


class ApertureAxes(nn.Module):
    """The same five outputs describe two alternative footprint families.

    UV offsets and two transverse widths are common. The fifth value controls
    either the shared log width or the independent width along the principal
    ray. Density and center disparity stay fixed. No per-lens network pass.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(12, 20, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(20, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 5, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).tanh()


def reproject(bank, act, *, volume=True, flat_surgery=False):
    """Apply one set of predicted axes before rendering all aperture queries."""
    if act.shape != (2, 5, *bank.alpha.shape):
        raise ValueError("Expected one shape field per surface")
    params = []
    for y, d, in_use in zip(act, (bank.near, bank.far), (bank.first, bank.second), strict=True):
        u, v, a, b, t = y.unbind(0)
        if not volume:
            a = (a + t).clamp(-1, 1)
            b = (b + t).clamp(-1, 1)
        axes = torch.stack([u, v, a, b, torch.zeros_like(u), t])
        mode = "adaptive" if volume and not flat_surgery else "tangent"
        xyz, _, _, density, cov = bounded_sheet(d, axes, mode=mode)
        valid = in_use.flatten()
        params.append((xyz[valid], cov[valid], density[valid]))
    xyz, cov, density = [torch.cat(x) for x in zip(*params, strict=True)]
    return replace(bank, cloud=replace(bank.cloud, centers=xyz, covars=cov, density=density))
