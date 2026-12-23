"""Feed-forward, ordered camera-space Gaussians for a movable focus and aperture.

The proposal surface is independent of its order with respect to a tracked
subject. It has one mode on each side of the subject. Their optical depths,
color, anisotropic support and visibility can be supervised separately.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_defocus import box, smooth
from .ff_optical_gs import display
from .ff_ordered_query import sensor_exact, transmittance
from .ff_pupil import prefilter
from .ff_query_surfaces import sheet, splat
from .ff_signed_observations import FEATURES


class Ordered(NamedTuple):
    # Layers are always [front, tracked, middle, far]. The first dimension
    # is the layer, second is the batch. Colors are straight linear RGB.
    colors: torch.Tensor
    alpha: torch.Tensor
    disparity: torch.Tensor
    gauss: torch.Tensor
    logits: torch.Tensor
    gaps: torch.Tensor
    read: torch.Tensor

    def weights(self):
        return transmittance(self.alpha) * self.alpha

    def central(self):
        return (self.colors * self.weights()).sum(0)


def extend(signal, confidence, fallback, width):
    bundle = box(torch.cat([signal * confidence, confidence], 1), width)
    den = bundle[:, -1:]
    return torch.lerp(fallback, bundle[:, :-1] / den.clamp_min(1e-6), smooth(den / 0.12))


def distribute(occupancy, order, tracked):
    """Preserve total auxiliary coverage under uncertainty.

    With the subject removed, auxiliary layers have central weights
    occupancy*order and occupancy*(1-order) respectively.
    """
    near = occupancy * order
    middle = (occupancy - near) / (1 - near).clamp_min(1e-6)
    return torch.stack((near, tracked, middle.clamp(0, 1), torch.ones_like(near)))


def assign(rgb, alpha, cues, residual, confidence):
    """Allocate scene colors subject to the observed pinhole constraint."""
    # Fill distant layers from unblocked local neighborhoods and observations
    # before projecting onto the center-ray feasible set.
    actor, actor_w, back, back_w = cues.split([3, 1, 3, 1], 1)
    w = (transmittance(alpha) * alpha).detach()
    pred = []
    for i in range(4):
        local = extend(rgb, w[i].square(), box(rgb, 19), 37)
        opacity = w[i].clamp(0, 1)
        init = torch.lerp(local, rgb, opacity)
        pred.append(init)
    prior = torch.stack(pred)
    retrieve = torch.stack([rgb, actor, rgb, back])
    zero = torch.zeros_like(actor_w)
    hit = torch.stack([zero, actor_w, zero, back_w]) * confidence
    guess = torch.lerp(prior, retrieve, hit)
    # Allow more freedom on the unobserved side.
    guess = (guess + (0.18 + 0.30 * (1 - w)) * residual).clamp(0, 1)
    seen = (w == w.amax(0, keepdim=True)).float()
    seen = seen / seen.sum(0, keepdim=True).clamp_min(1)
    # sensor_exact operates on the layer axis and broadcasts over the batch.
    colors = sensor_exact(srgb_to_linear(rgb)[None], srgb_to_linear(guess), alpha, seen)
    return colors, hit


def conv(i, o, step=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, step, 1), nn.SiLU(), nn.Conv2d(o, o, 3, 1, 1), nn.SiLU())


class OrderedGaussians(nn.Module):
    """Lens-free reconstruction. All focal commands are applied downstream."""

    def __init__(self):
        super().__init__()
        self.a = conv(FEATURES + 9, 32)
        self.b = conv(32, 40, 2)
        self.c = conv(40, 56, 2)
        self.encoder = nn.Sequential(conv(56, 80, 2), conv(80, 80))
        self.up2 = conv(56 + 80, 48)
        self.up1 = conv(40 + 48, 40)
        self.up0 = conv(32 + 40, 40)
        self.last = nn.Conv2d(40, 5 + 12 + 4 + 24, 1)
        nn.init.normal_(self.last.weight, 0, 0.002)
        nn.init.zeros_(self.last.bias)

    def forward(self, sensor, *, use_query=True, temporal=True, order_hint=None):
        n, c, h, w = sensor.shape
        if sensor.dtype != torch.uint8 or c != FEATURES:
            raise ValueError("Expected packed lens-free observations")
        v = sensor.float() / 255.0
        rgb, mask, q, motion, raw, lead, cues = v.split([3, 1, 1, 16, 1, 1, 8], 1)
        if not use_query:
            cues = torch.zeros_like(cues)
        if not temporal:
            motion, raw, lead, cues = map(torch.zeros_like, (motion, raw, lead, cues))
        z = (q - 0.5) * 3.0
        profile = torch.cat([mask, z, raw], 1)
        inputs = torch.cat(
            [
                2 * rgb - 1,
                mask,
                z,
                motion,
                raw,
                lead,
                cues,
                7 * (rgb - box(rgb, 3)),
                box(profile, 15),
                box(profile, 49),
            ],
            1,
        )

        def join(lateral, low):
            return torch.cat(
                [lateral, F.interpolate(low, lateral.shape[-2:], mode="bilinear", align_corners=False)], 1
            )

        a = self.a(inputs.clamp(-2, 2))
        b = self.b(a)
        c = self.c(b)
        u = self.up2(join(c, self.encoder(c)))
        last = self.last(self.up0(join(a, self.up1(join(b, u))))).float()
        head, paint, read, axes = last.split([5, 12, 4, 24], 1)
        cover = head[:, :1] - 2.25 + 1.3 * raw - 0.7 * mask
        side = head[:, 1:2] + 0.95 * z
        person = head[:, 2:3] + 4.0 * (mask - 0.5)
        if order_hint is not None:
            strength, role, _ = order_hint
            if strength.shape != side.shape or role.shape != side.shape:
                raise ValueError("Order hints must be registered on the current image")
            side = torch.lerp(side, role, strength)
        logits = torch.cat([cover, side, person], 1)
        confidence = logits.sigmoid()
        occupancy, order, tracked = confidence.split(1, 1)

        def unit(a):
            # Remove faint tails continuously, on either side of unit coverage.
            return a * smooth(a / 0.02) + (1.0 - a) * smooth((a - 0.98) / 0.02)

        alpha = distribute(unit(occupancy), unit(order), unit(tracked))
        distance = 0.02 + head[:, 3:5].sigmoid() * head.new_tensor([1.56, 0.96])[None, :, None, None]
        if order_hint is not None and order_hint[2] is not None:
            distance = torch.lerp(distance, order_hint[2], order_hint[0])
        # Extrapolate signed offsets individually. Never average a positive
        # gap with a negative one across a mixed boundary.
        mass = torch.cat([alpha[0], alpha[2]], 1).detach().square()
        q0 = box(torch.cat([mass, mass * distance], 1), 39)
        gaps = (q0[:, 2:] + 0.001 * distance) / (q0[:, :2] + 0.001)
        front, mid = gaps.split(1, 1)
        d = torch.stack([1 + front, torch.ones_like(front), 1 - mid, torch.zeros_like(front)])

        def layers(x):
            return x.reshape(n, 4, -1, h, w).transpose(0, 1)

        gauss = layers(axes)
        gauss = torch.cat((gauss[:, :, :5], gauss[:, :, 5:] - 1), 2).tanh()
        colors, read = assign(rgb, alpha, cues, layers(paint).tanh(), (layers(read) + 1.0).sigmoid())
        return Ordered(colors, alpha, d, gauss, logits, gaps, read)


def optical(scene, points, focus, *, method="adaptive", prefilter_scale=0.0, chunk=8):
    """Project reusable 3D primitives and composite four surfaces per pupil ray.

    Vertically stacked training crops share a lens. Training excludes the
    outer guard of each tile. Full-image evaluation requires batch size 1.
    """
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError("Need Kx2 aperture offsets in pixels")
    _, n, _, h, w = scene.colors.shape

    def stack(a):
        return a.transpose(1, 2).reshape(4, -1, n * h, w)

    rgba = stack(torch.cat([scene.colors * scene.alpha, scene.alpha], 2))
    axes = stack(scene.gauss)
    depth = stack(scene.disparity)[:, 0]
    t = points.new_full((len(points),), float(focus))
    if prefilter_scale:
        radius = (points.square().sum(1).mean() * 2.0).sqrt()
        rgba = torch.stack(
            [
                prefilter(u.permute(1, 2, 0), radius * (d - focus), len(points), prefilter_scale).permute(
                    2, 0, 1
                )
                for u, d in zip(rgba, depth, strict=True)
            ]
        )
    reps = [sheet(d, a, method) for d, a in zip(depth, axes, strict=True)]
    image = 0.0
    coverage = 0.0
    for j, u in enumerate(points.split(chunk)):
        layers = [
            splat(depth[i], rgba[i], axes[i], reps[i], method, u, t[j * chunk : j * chunk + len(u)])
            for i in range(4)
        ]
        trans = 1.0
        ownership = []
        ray = 0.0
        for tex in layers:
            ray = ray + trans * tex[:, :3]
            ownership.append(trans * tex[:, 3:])
            trans = trans * (1 - tex[:, 3:])
        image = image + ray.sum(0)
        coverage = coverage + torch.cat(ownership, 1).sum(0)

    def separate(value):
        return (value / len(points)).reshape(-1, n, h, w).transpose(0, 1)

    # Visibility labels have order actor, front, middle, background.
    return display(separate(image)), separate(coverage)[:, [1, 0, 2, 3]]
