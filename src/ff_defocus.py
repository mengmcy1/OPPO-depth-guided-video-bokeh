"""A feed-forward boundary head conditioned on the 3DGS aperture integral.

Two matched decoders predict either a bounded RGB change or a non-negative
mixture of the render, the input, and local transports of the aperture change.
No alpha labels, exposure velocities or teacher outputs are inference inputs.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb

CHANNELS = ("raw", "base", "plain", "rear", "distance", "free", "radius", "rear_radius", "model")


def pack(d, device):
    arrays = []
    for k in CHANNELS:
        t = torch.as_tensor(d[k], device=device).float()
        if t.ndim == 3:
            t = t[..., None]
        if k == "raw":
            t = t / 255
        elif k in ("base", "plain", "rear"):
            t = linear_to_srgb(t).clamp(0, 1)
        arrays.append(t)
    return torch.cat(arrays, -1).permute(0, 3, 1, 2)


def fields(x):
    return x.split([3, 3, 3, 3, 1, 1, 1, 1, 1], dim=1)


def smooth(x):
    a = x.clamp(0, 1)
    return (3 - 2 * a) * a * a


def box(a, k):
    # Separable square window. count_include_pad=False preserves constants.
    a = F.avg_pool2d(a, (1, k), 1, padding=(0, k // 2), count_include_pad=False)
    return F.avg_pool2d(a, (k, 1), 1, padding=(k // 2, 0), count_include_pad=False)


def features(x):
    raw, base, plain, rear, d, free, r, far, alpha = fields(x)
    detail = raw - box(raw, 3)
    return torch.cat(
        (
            2 * raw - 1,
            2 * base - 1,
            6 * (base - raw),
            4 * (plain - base),
            2 * rear - 1,
            (d / 12).clamp(-1, 1),
            (d > 0).to(x.dtype),
            free / 12,
            r / 12,
            far / 12,
            2 * alpha - 1,
            10 * detail,
        ),
        1,
    ).clamp(-2, 2)


def basis(x):
    """Each coefficient is shared by all colours to limit colour fringes."""
    raw, base, plain, rear, d, _, _, _, alpha = fields(x)
    yield base
    yield raw
    yield plain
    residual = base - raw
    for k in (3, 7, 15):
        blurred = box(torch.cat((base, residual), 1), k)
        low, delta = blurred.chunk(2, dim=1)
        yield low
        yield (raw + delta).clip(0, 1)
    weight = (1 - alpha) * smooth((-d - 1) / 2)
    neighborhood = box(torch.cat((weight, weight * base, weight * residual), 1), 21)
    confidence, neighbour, change = neighborhood.split([1, 3, 3], 1)
    normalizer = 1 / (confidence + 0.02)
    yield (neighbour + 0.02 * base) * normalizer
    yield (raw + (change + 0.02 * residual) * normalizer).clip(0, 1)
    yield rear


def block(n, m, stride=1):
    return nn.Sequential(nn.Conv2d(n, m, 3, stride, 1), nn.SiLU(), nn.Conv2d(m, m, 3, 1, 1), nn.SiLU())


class DefocusHead(nn.Module):
    """Only the tracked rim may change. Closed aperture is an exact identity."""

    def __init__(self, kind):
        super().__init__()
        if kind not in ("rgb", "weights"):
            raise ValueError(kind)
        self.kind = kind
        self.a = block(24, 24)
        self.b = block(24, 40, 2)
        self.c = nn.Sequential(block(40, 64, 2), block(64, 64))
        self.up1 = block(104, 40)
        self.up0 = block(64, 24)
        self.out = nn.Conv2d(24, 3 if kind == "rgb" else 12, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if kind == "weights":
            with torch.no_grad():
                self.out.bias[0] = 2.5

    def coefficients(self, x):
        def cat(a, b):
            return torch.cat((a, F.interpolate(b, a.shape[-2:], mode="bilinear", align_corners=False)), 1)

        a = self.a(features(x))
        b = self.b(a)
        u = self.up1(cat(b, self.c(b)))
        return self.out(self.up0(cat(a, u))).float()

    def forward(self, x, *, probabilities=None):
        if probabilities is not None and self.kind != "weights":
            raise ValueError("Only the mixture head accepts explicit probabilities")
        raw, base, _, _, d, free, r, far, _ = fields(x)
        support = smooth((14 - abs(d)) / 6)
        observed = F.max_pool2d(abs(raw - base).amax(1, keepdim=True), 9, 1, 4)
        gain = (
            support
            * smooth(observed / 0.035)
            * smooth(F.max_pool2d(torch.maximum(abs(free), torch.maximum(abs(far), abs(r))), 9, 1, 4))
        )
        if self.kind == "rgb":
            update = 0.35 * torch.tanh(self.coefficients(x))
        else:
            mix = self.coefficients(x).softmax(1) if probabilities is None else probabilities
            if mix.shape != (x.shape[0], 12, *x.shape[2:]):
                raise ValueError("Expected a mixture for the current image grid")
            update = sum(w * (v - base) for v, w in zip(basis(x), mix.split(1, dim=1), strict=True))
        return (base + gain * update).clamp(0, 1)


def objective(pred, ref, x):
    _, _, _, _, d, _, _, _, _ = fields(x)
    # Equal treatment of all input-side boundaries, including missed masks.
    weight = 0.25 + smooth((12 - abs(d)) / 9)
    e = pred - ref
    valid = weight[..., 12:-12, 12:-12]
    diff = e[..., 12:-12, 12:-12]

    def penalty(r):
        return (r.square() + 1.0e-6).sqrt() + r.square()

    loss = penalty(diff)
    gx = penalty(e[..., 12:-12, 13:-11] - diff)
    gy = penalty(e[..., 13:-11, 12:-12] - diff)
    return ((loss + 0.20 * (gx + gy)) * valid).mean() / valid.mean()


def apply(net, d, device="cuda"):
    sample = pack({k: d[k][None] for k in CHANNELS}, device)
    with torch.inference_mode():
        pred = net(sample)[0]
    return pred.permute(1, 2, 0).cpu().numpy()


def projected(raw, base, d, steps=28):
    """The fixed gradient control in ff_motion.screened, batched on the device."""
    rhs = torch.zeros_like(base)
    zone = smooth((6.5 - abs(d)) / 4)
    for dim in (2, 3):
        p, q = (
            tuple(slice(0, -1) if i == dim else slice(None) for i in range(4)),
            tuple(slice(1, None) if i == dim else slice(None) for i in range(4)),
        )
        u = raw[q] - raw[p]
        v = base[q] - base[p]
        norm = v.square().sum(1, keepdim=True)
        agree = ((u * v).sum(1, keepdim=True) / norm.clamp_min(1.0e-10)).clamp(0, 1)
        edge = v * (1 - agree) * (norm / (norm + 3 * (1 / 255) ** 2)) * torch.maximum(zone[p], zone[q])
        rhs[p] += edge
        rhs[q] -= edge
    inv = (4.055 + 2 * (1 - smooth((10 - abs(d)) / 5))).reciprocal()
    correction = torch.zeros_like(rhs)
    for _ in range(steps):
        a = F.pad(correction, (1, 1, 1, 1), mode="replicate")
        neighbours = a[:, :, 1:-1, :-2] + a[:, :, 1:-1, 2:] + a[:, :, :-2, 1:-1] + a[:, :, 2:, 1:-1]
        correction = (rhs + neighbours) * inv
    return (base + correction * smooth((11.0 - abs(d)) / 3)).clamp(0, 1)


def background_support(x):
    """Approximate the unprotected background fraction of the estimated footprint.

    For a disk with radius r pixels, a single input texel influences at most
    min(1, 1/(pi*r^2)) of a spatially uniform layer. Use a smooth analogue,
    attenuated where the guide or the matte suggests a foreground surface.
    This is a confidence heuristic, not a bound on the final RGB.
    """
    _, _, _, _, d, _, r, _, alpha = fields(x)
    guide = box((d > 0).float(), 3)
    background = 1 - torch.maximum(alpha, guide)
    return background * (1 - 1 / (1 + torch.pi * r.square()))


def guarded(x, proposed, *, control=None, variant="gated"):
    """Keep the stable gradient alternative where focused-detail copying is risky."""
    raw, base, _, _, d, _, _, _, _ = fields(x)
    risk = background_support(x)
    if control is None:
        control = projected(raw, base, d)
    if variant == "gated":
        return torch.lerp(proposed, control, risk)
    if variant == "low":
        # Keep low-frequency changes estimated on the background side.
        delta = proposed - control
        avg = box(torch.cat((risk * delta, risk), 1), 7)
        low = avg[:, :3] / (avg[:, 3:] + 0.04)
        result = proposed + risk * (low - delta)
        return torch.lerp(base, result, smooth((14 - abs(d)) / 4)).clamp(0, 1)
    raise ValueError(variant)
