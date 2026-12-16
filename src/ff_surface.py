"""Focus-independent correction of the two predicted surfaces, with paired training losses."""

import torch
import torch.nn.functional as F
from torch import nn


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(4, cout), nn.SiLU())


def join(deep, skip):
    return torch.cat((F.interpolate(deep, skip.shape[-2:], mode="bilinear", align_corners=False), skip), 1)


class SurfaceCorrection(nn.Module):
    """Preserve z_front <= z_rear. A zero residual is the frozen v3 geometry."""

    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(conv(20, 16), conv(16, 16))
        self.b = nn.Sequential(conv(16, 24, 2), conv(24, 24))
        self.c = nn.Sequential(conv(24, 32, 2), conv(32, 32))
        self.d = nn.Sequential(conv(32, 48, 2), conv(48, 48), conv(48, 48))
        self.e = conv(80, 32)
        self.f = conv(56, 24)
        self.out = nn.Sequential(conv(40, 16), nn.Conv2d(16, 3, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, features):
        x, front, back, logits, gap = features[:, :16], *features[:, 16:20].unbind(1)
        color = x[:, :3]
        detail = color - F.avg_pool2d(color, 9, 1, 4, count_include_pad=False)
        base = torch.stack([front.log(), back.log(), logits.clamp(-8, 8) * 0.25, gap], 1)
        # Keep high-frequency colour, avoiding absolute scene palette as a shortcut.
        rgb_free = torch.cat((5 * detail, x[:, 3:], base), 1)
        a = self.a(rgb_free)
        b = self.b(a)
        c = self.c(b)
        d = self.d(c)
        e = self.e(join(d, c))
        f = self.f(join(e, b))
        depth, sep, member = self.out(join(f, a)).float().unbind(1)
        inv_back = back.reciprocal() * torch.exp(0.55 * depth.tanh())
        corrected_gap = gap * torch.exp(0.7 * sep.tanh())
        logit = logits + 5 * member.tanh()
        p = logit.sigmoid()
        inv = inv_back + p * corrected_gap
        return {
            "front": inv.reciprocal(),
            "rear": inv_back.reciprocal(),
            "logits": logit,
            "prob": p,
            "gap": corrected_gap,
        }

    def refine(self, x, pred):
        packed = torch.cat((x, torch.stack([pred[k] for k in ("front", "rear", "logits", "gap")], 1)), 1)
        return dict(pred, **self(packed))


def robust_focus(rho, support):
    """Smooth proxy to the evaluation subject median, with bounded outlier influence."""
    w = support
    for _ in range(3):
        center = (rho * w).sum((-1, -2), keepdim=True) / w.sum((-1, -2), keepdim=True).clamp_min(1)
        w = support / (rho.detach() - center.detach()).abs().clamp_min(0.01)
    return center


def pair_loss(pred, target, links, anchors, fx, temporal):
    """Target contains supervision only. Pair links run from f030 to one other view."""
    truth, back, valid, bg_known, occ, edge = target[:, :6].unbind(1)
    support = target[:, 6:8]
    inv = 1 / pred["front"]
    error = inv - truth

    def mean(v, w):
        return (v * w).sum() / w.sum().clamp_min(1.0)

    weight = (1 + 4 * edge + 2 * occ) * valid
    geometry = mean((pred["front"].log() + truth.clamp_min(1.0e-4).log()).abs(), weight)
    hidden = mean((pred["rear"].log() + back.clamp_min(1.0e-4).log()).abs(), weight * bg_known)
    semantic = mean(
        F.binary_cross_entropy_with_logits(pred["logits"], occ, reduction="none"), bg_known * (1 + 4 * edge)
    )
    focus = robust_focus(inv[:, None], support)
    coc = (
        fx * 0.025 / 1.4 * ((inv[:, None] - focus) - (truth[:, None] - anchors[:, :, None, None].reciprocal()))
    )
    good = (support.sum((-2, -1)) > 0).float()[:, :, None, None]
    # Use true defocus at both settings and the full front surface. Emphasize edges.
    optical = mean(torch.log1p(coc.abs()), weight[:, None] * good * (1 + 2 * support))
    ix = links.clamp_min(0).flatten().long()
    match = weight[0].flatten() * (links.flatten() >= 0)
    dynamic = mean((error[0].flatten() - error[1].flatten()[ix]).abs() * fx * 0.025 / 1.4, match)
    p = pred["prob"].flatten(1)
    change = mean((p[0] - p[1, ix]).abs(), match)
    loss = geometry + 0.45 * hidden + 0.18 * semantic + 0.75 * optical
    if temporal:
        loss = loss + 0.65 * dynamic + 0.2 * change
    return torch.stack((loss, geometry, hidden, semantic, optical, dynamic, change))


def load_surface(path, device="cuda"):
    model = SurfaceCorrection()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["ema"])
    return model.eval().requires_grad_(False).to(device)
