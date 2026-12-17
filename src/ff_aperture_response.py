"""A conservative alternative to applying full defocus to an already mixed edge.

The full image and two radially weighted exposures share the same source,
visibility and depths. Alternate pupils are measured before the final sensor
filter. No frame, control signal or geometry is propagated from other views.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_defocus import block, box, smooth


class ApertureStats:
    """Accumulate two nonnegative radial profiles under the same pupil samples."""

    def __init__(self):
        self.inner = self.rim = self.energy = 0.0
        self.weight = 0.0
        self.n = 0

    def __call__(self, composite, offsets, radius):
        if not radius > 0:
            return
        rgb = composite.clamp(0, 1)
        fraction = (offsets / radius).square().sum(-1).clamp(0, 1)[:, None, None, None]
        self.weight = self.weight + fraction.sum()
        self.n += len(offsets)
        self.inner = self.inner + ((1 - fraction) * rgb).sum(0)
        self.rim = self.rim + (fraction * rgb).sum(0)
        self.energy = self.energy + rgb.square().sum(0)

    def measured(self):
        if not self.n:
            raise ValueError("No positive aperture observations")
        avg = (self.inner + self.rim) / self.n
        a = self.inner / (self.n - self.weight).clamp_min(1.0e-6)
        b = self.rim / self.weight.clamp_min(1.0e-6)
        sd = (self.energy / self.n - avg.square()).clamp_min(0).sqrt()
        a = torch.where(self.weight >= self.n - 1.0e-6, avg, a)
        b = torch.where(self.weight <= 1.0e-6, avg, b)
        return a, b, sd


def features(images, batch, stats):
    """Assemble source colour, two existing renders, geometry and optional ray evidence."""
    raw = batch[:, :3]
    base = batch[:, 3:6]
    distance = batch[:, 12:13].clamp(-48, 48)
    radius = batch[:, 13:14]
    if stats is None:
        a, b, sd = base, base, torch.zeros_like(base)
    else:
        a, b, sd = (v.permute(2, 0, 1)[None] for v in stats.measured())
        a, b = linear_to_srgb(a).clamp(0, 1), linear_to_srgb(b).clamp(0, 1)
    return torch.cat([raw, base, images["adaptive"], distance, radius, a, b, sd], 1)


def support(distance, radius):
    """Require a nearer exterior surface and proximity to the tracked boundary."""
    evidence = torch.where(distance < 0, radius, 0.0)
    near = F.max_pool2d(evidence, 17, 1, 8)
    return smooth((near - 1.0) / 2.0) * smooth((32 - distance.abs()) / 12)


def unpack(x, angular):
    src, base, current, d, r, inner, outer, var = x.split((3, 3, 3, 1, 1, 3, 3, 3), 1)
    if not angular:
        inner, outer, var = base, base, torch.zeros_like(base)
    # Without angular evidence the last two exposures duplicate the base.
    return (current, src, base, inner, outer), d, r, var


class Response(nn.Module):
    """A shared RGB mixture on the current pixel, bounded by actually observed colours."""

    def __init__(self, angular=True, *, normalize=False):
        super().__init__()
        self.angular = angular
        self.normalize = normalize
        if normalize:
            self.register_buffer("normalized_output", torch.tensor(True))
        self.first = block(24, 20)
        self.second = block(20, 32, 2)
        self.core = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.up = block(80, 28)
        self.top = block(48, 20)
        self.out = nn.Conv2d(20, 5, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[0] = 2.0

    def forward(self, x, *, details=False, training_scores=False):
        candidates, d, r, sd = unpack(x, self.angular)
        current, source, base, a, b = candidates
        gate = support(d, r)
        inputs = torch.cat(
            (
                2 * source - 1,
                (source - box(source, 3)) * 10,
                (source - box(source, 9)) * 4,
                (current - base) * 8,
                (base - source) * 6,
                (a - b) * 6,
                sd * 6,
                d / 15,
                r / 12,
                gate,
            ),
            1,
        ).clamp(-2, 2)

        def link(level, z):
            return torch.cat(
                [level, F.interpolate(z, size=level.shape[-2:], mode="bilinear", align_corners=False)], 1
            )

        first = self.first(inputs)
        second = self.second(first)
        deep = self.core(second)
        maps = self.top(link(first, self.up(link(second, deep))))
        if self.normalize:
            maps = F.layer_norm(maps.permute(0, 2, 3, 1), (20,)).permute(0, 3, 1, 2)
        logits = self.out(maps).float()
        weights = logits.softmax(1)
        # Common weights for the three primaries. Stay in linear radiance for exposure changes.
        alt = sum(t * srgb_to_linear(v) for t, v in zip(weights.split(1, 1), candidates, strict=True))
        mixed = linear_to_srgb(torch.lerp(srgb_to_linear(current), alt, gate)).clamp(0, 1)
        out = torch.where(gate > 0, mixed, current)
        if training_scores:
            return out, logits, gate, candidates
        return (out, weights, gate) if details else out
