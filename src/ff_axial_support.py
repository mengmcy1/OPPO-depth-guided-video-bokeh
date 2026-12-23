"""Restrict axial extent only on confident interiors of an ordered pair.

These readouts operate before aperture selection. They leave the posterior
means, tangential footprint, layer colors, opacity and density unchanged.
"""

from dataclasses import replace

import torch
import torch.nn.functional as F


def margin(x):
    u = x.clamp(0.0, 1.0)
    return u.square() * (3.0 - 2.0 * u)


def interior(layer, size=9):
    """Continuous evidence from the worst local foreground coverage."""
    if size < 3 or size % 2 != 1:
        raise ValueError("Odd window required")
    low = -F.max_pool2d(-layer.alpha, size, 1, size // 2)
    return margin((low - 0.90) / 0.09)


def limit_core(layer, mode="local", size=9):
    """Control with foreground confidence alone or local RMS inverse-depth spread."""
    if mode not in ("opaque", "local", "inverted", "rolled"):
        raise ValueError("Unknown intervention")
    gate = interior(layer, size)
    band = layer.gs[:, 5:6]
    if mode == "inverted":
        gate = 1.0 - gate
    if mode == "rolled":
        gate = gate.roll(gate.shape[-1] // 2, dims=-1)
    lower = -torch.ones_like(band)
    if mode == "local":
        z = layer.d[:, :1]

        def avg(v):
            return F.avg_pool2d(v, size, 1, size // 2, count_include_pad=False)

        dev = (avg(z.square()) - avg(z).square()).clamp_min(1.0e-8).sqrt()
        lower = (dev / 0.025).log().div(2.5).clamp(-1.0, 1.0)
    output = torch.lerp(band, torch.minimum(band, lower), gate)
    return replace(layer, gs=torch.cat([layer.gs[:, :5], output, layer.gs[:, 6:]], 1))
