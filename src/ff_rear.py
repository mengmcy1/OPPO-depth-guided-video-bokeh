"""Experimental prediction of an occlusion inside the background plate.

The two depths here are both behind a near-focused subject. This head sees
only the original RGB, the coarse guide, the estimated signed radius and
the output of the frozen shutter factorization. Out-of-domain predictions
are tested separately from the production choices.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_defocus import block, box, smooth


class RearField(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = block(20, 24)
        self.b = block(24, 40, 2)
        self.c = nn.Sequential(block(40, 64, 2), block(64, 64))
        self.u1 = block(104, 40)
        self.u0 = block(64, 24)
        self.logits = nn.Conv2d(24, 7, 1)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, rgb, d, q, alpha, plate, r0):
        image = linear_to_srgb(plate.clamp(0, 1))
        # Predict depth of both surfaces from the visible exterior.
        weight = (1 - alpha) * smooth((-d - 0.5) / 3)
        moments = box(torch.cat((weight, weight * q, weight * q.square()), 1), 35)
        mass = moments[:, 0:1]
        mean = moments[:, 1:2] / mass.clamp_min(0.01)
        std = (moments[:, 2:3] / mass.clamp_min(0.01) - mean.square()).clamp_min(0).sqrt()
        cues = torch.cat(
            (
                2 * rgb - 1,
                2 * image - 1,
                4 * (image - rgb),
                10 * (image - box(image, 3)),
                d / 12,
                2 * alpha - 1,
                q / 12,
                r0 / 12,
                (q + r0) / 6,
                mass,
                mean / 12,
                std / 5,
            ),
            1,
        ).clamp(-2, 2)

        def cat(x, y):
            return torch.cat((x, F.interpolate(y, x.shape[-2:], mode="bilinear", align_corners=False)), 1)

        a = self.a(cues)
        b = self.b(a)
        layer = self.u1(cat(b, self.c(b)))
        out = self.logits(self.u0(cat(a, layer))).float()
        edge, occlusion = out[:, :1], out[:, 1:2]
        near = F.softplus(r0 + out[:, 2:3]).clamp_max(28.0)
        gap = F.softplus(3 + out[:, 3:4]).clamp_max(24.0)
        coverage = occlusion.sigmoid()
        far = near + gap
        exterior = (1 - coverage) * weight
        neighborhood = box(torch.cat((exterior, exterior * image), 1), 29)
        donor = (neighborhood[:, 1:] + image * 0.01) / (neighborhood[:, 0:1] + 0.01)
        paint = (donor + 0.25 * torch.tanh(out[:, 4:])).clamp(0, 1)
        back = torch.lerp(image, paint, coverage)
        return edge, occlusion, near, far, back


def control(pred, plate, r0, *, hard=False):
    edge, logit, near, far, color = pred
    a = logit.sigmoid()
    if hard:
        a = (a > 0.5).float()
    trust = edge.sigmoid() * smooth((far - near - 1) / 2)
    # The base field remains in control away from the predicted depth jump.
    r_near = torch.lerp(r0, far - a * (far - near), trust)
    r_far = torch.lerp(r0, far, trust)
    background = torch.lerp(plate, srgb_to_linear(color), trust)
    return r_near, r_far, background, trust


def objective(pred, target, dist):
    edge, logit, rn, rf, cb = pred
    alpha = target[:, :1]
    hidden = target[:, 1:4]
    inner, outer = target[:, 4:5], target[:, 5:6]
    radius = outer - alpha * (outer - inner)

    def dilate(x):
        return F.max_pool2d(F.max_pool2d(x, (1, 25), 1, padding=(0, 12)), (25, 1), 1, padding=(12, 0))

    near = -dilate(-radius)
    far = dilate(radius)
    step = (far - near > 1).float()
    visible = (0.12 + smooth((14 - dist) / 8)) * smooth((26 + dist) / 10)
    weight = (0.25 + step) * visible

    def avg(loss, w):
        return (loss[..., 12:-12, 12:-12] * w[..., 12:-12, 12:-12]).mean() / w[
            ..., 12:-12, 12:-12
        ].mean().clamp_min(0.01)

    classify = F.binary_cross_entropy_with_logits(edge, step, reduction="none")
    mask = F.binary_cross_entropy_with_logits(logit, alpha, reduction="none")
    occ = avg(mask, step * visible)
    distance = (rn - near).abs() + (rf - far).abs() + 1.5 * (rf - logit.sigmoid() * (rf - rn) - radius).abs()
    paint = avg((cb - hidden).abs(), step * visible * (0.05 + alpha))
    return 0.24 * avg(classify, visible) + 0.38 * occ + 0.06 * avg(distance, weight) + 0.85 * paint
