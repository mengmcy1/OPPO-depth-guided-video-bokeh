"""Feed-forward ordered layers. Features and predictions are independent of focus."""

import torch
import torch.nn.functional as F
from torch import nn


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


def up(x, skip):
    return torch.cat([F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False), skip], 1)


class BokehLayers(nn.Module):
    """A two-surface predictor. One unit of separation is an inverse metre.

    The learned membership separates a foreground surface from an RGB-D
    backing layer. Exact equality is permitted at a single surface. Only the
    residual transmitted light is filled by the second layer in the renderer.
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(19, 24), block(24, 24))
        self.d1 = nn.Sequential(block(24, 32, 2), block(32, 32))
        self.d2 = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.d3 = nn.Sequential(block(48, 64, 2), block(64, 64))
        self.d4 = nn.Sequential(block(64, 96, 2), block(96, 96), block(96, 96))
        self.u3 = nn.Sequential(block(160, 64), block(64, 64))
        self.u2 = nn.Sequential(block(112, 48), block(48, 48))
        self.u1 = nn.Sequential(block(80, 32), block(32, 32))
        self.u0 = nn.Sequential(block(56, 32), block(32, 24), nn.Conv2d(24, 9, 1))
        self.u0[-1].bias.data.copy_(torch.tensor([0.0, -1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    def forward(self, x):
        rgb = x[:, :3]
        highpass = rgb - F.avg_pool2d(rgb, 5, 1, 2, count_include_pad=False)
        a = self.stem(torch.cat([x, highpass * 5], 1))
        b = self.d1(a)
        c = self.d2(b)
        d = self.d3(c)
        p = self.u3(up(self.d4(d), d))
        p = self.u2(up(p, c))
        p = self.u1(up(p, b))
        y = self.u0(up(p, a)).float()
        # Correct the metric prior. Missing prior observations already use A.
        back_log_z = (x[:, 4].float() + 2.5 * torch.tanh(y[:, 0] / 2.5)).clamp(-3, 5.3)
        back_inv = (-back_log_z).exp()
        gap = F.softplus(y[:, 1])
        prob = y[:, 2].sigmoid()
        inv = back_inv + gap * prob
        # Normalize visible-background samples in a local window. Allow
        # learned inpainting when all neighbours belong to the foreground.
        w = (1 - prob.detach()[:, None]).pow(4)
        avg = F.avg_pool2d(torch.cat([rgb * w, w], 1), 17, 1, 8, count_include_pad=False)
        local = avg[:, :3] / avg[:, 3:].clamp_min(0.001)
        mixing = avg[:, 3:].div(0.10).clamp(0, 1)
        fill = mixing * local + (1 - mixing) * y[:, 3:6].sigmoid()
        color = rgb + prob[:, None] * (fill + 0.35 * y[:, 6:9].tanh() - rgb)
        return {
            "front": inv.reciprocal(),
            "rear": back_inv.reciprocal(),
            "logits": y[:, 2],
            "gap": gap,
            "prob": prob,
            "color": color.clamp(0, 1).square(),
        }


def supervision(pred, y):
    """Balance ordinary pixels, newly exposed backgrounds and depth edges."""
    log_z, log_b, occupied, valid, bg_ok, edge = y[:, :6].float().unbind(1)
    r = (-log_z).exp()
    b = (-log_b).exp()
    est = 1 / pred["front"]
    err = est - r
    support = valid * (1 + 3 * occupied + 6 * edge)

    def mean(x, w):
        return (x * w).sum() / w.sum().clamp_min(1)

    front = mean((pred["front"].log() - log_z).abs(), support)
    rear = mean((pred["rear"].log() - log_b).abs(), bg_ok * (1 + 3 * occupied + 6 * edge))
    membership = mean(
        F.binary_cross_entropy_with_logits(pred["logits"], occupied, reduction="none"),
        bg_ok * (1 + 2 * occupied + 3 * edge),
    )
    # For a lens, signed defocus depends on differences of inverse depths.
    # Use both local surface separation and a relative error within the crop.
    gap = mean((pred["gap"] - (r - b)).abs(), bg_ok * occupied)
    origin = (err * valid).sum((1, 2), keepdim=True) / valid.sum((1, 2), keepdim=True).clamp_min(1)
    coc = mean((err - origin).abs(), support)
    color = mean((pred["color"] - y[:, 6:9].float().square()).abs().mean(1), bg_ok * occupied * (1 + 5 * edge))
    total = front + 0.6 * rear + 0.22 * membership + 0.35 * gap + 1.5 * coc + 0.35 * color
    return torch.stack([total, front, rear, membership, gap, coc, color])
