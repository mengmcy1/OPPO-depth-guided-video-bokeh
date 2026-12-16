"""Mask-guided prediction of fractional foreground coverage at the sensor."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def distance(mask):
    if mask.dtype != bool or mask.ndim != 2:
        raise ValueError("Expected one binary mask")
    return cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5) - cv2.distanceTransform(
        (~mask).astype("uint8"), cv2.DIST_L2, 5
    )


def features(image, mask):
    """Only the sRGB observation and a coarse input mask enter the model."""
    if image.shape != (*mask.shape, 3) or image.dtype != np.uint8:
        raise ValueError("Expected an aligned RGB8 image")
    rgb = image.astype("f") / 255
    dist = distance(mask)

    def mean(w):
        w = w.astype("f")
        total = cv2.blur(w, (17, 17))
        c = cv2.blur(w[..., None] * rgb, (17, 17)) / np.maximum(total[..., None], 1.0e-5)
        return np.where((total > 0)[..., None], c, rgb), total

    fg, nf = mean(dist > 2)
    bg, nb = mean(dist < -2)
    direction = fg - bg
    contrast = np.square(direction).sum(-1)
    prior = np.clip(0.5 + dist * 0.1, 0, 1)
    estimate = np.clip((((rgb - bg) * direction).sum(-1) + 0.005 * prior) / (contrast + 0.005), 0, 1)
    detail = np.clip((rgb - cv2.blur(rgb, (5, 5))) * 8, -1, 1)
    available = np.clip(20 * np.minimum(nf, nb), 0, 1)
    x = np.dstack(
        [
            2 * rgb - 1,
            detail,
            2 * fg - 1,
            2 * bg - 1,
            dist.clip(-12, 12) / 12,
            2 * estimate - 1,
            available,
            np.sqrt(contrast),
        ]
    )
    return x, dist


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1), nn.SiLU())


class CoverageNet(nn.Module):
    """Predict a correction to signed distance, retaining the full resolution skip."""

    def __init__(self):
        super().__init__()
        self.first = block(16, 24)
        self.mid = block(24, 40, 2)
        self.bottom = nn.Sequential(block(40, 64, 2), block(64, 64))
        self.u1 = block(104, 40)
        self.u0 = block(64, 24)
        self.end = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        def up(a, b):
            return torch.cat([a, F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)], 1)

        a = self.first(x)
        b = self.mid(a)
        c = self.u1(up(b, self.bottom(b)))
        residual = self.end(self.u0(up(a, c))).float()
        return (residual + x[:, 12:13] * 6).sigmoid()


def taper(d):
    u = np.clip((12 - np.abs(d)) / 4, 0, 1)
    return u * u * (3 - 2 * u)


@torch.inference_mode()
def predict(net, image, mask):
    x, dist = features(image, mask)
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(next(net.parameters()).device)
    h, w = mask.shape
    pad = (16, 16 + (-w) % 4, 16, 16 + (-h) % 4)
    full = net(F.pad(x, pad, mode="replicate"))[0, 0, 16 : 16 + h, 16 : 16 + w].cpu().numpy()
    return mask.astype("f") + taper(dist) * (full - mask)


def covered_layer(rgb, mask, alpha, prior, radius):
    """Use continuous front coverage only on tracked, in-focus silhouettes.

    Estimate the original foreground and background jointly in linear light,
    then replace only the uncovered fraction by the per-ray rear GS colour.
    The old silhouette is retained outside reliable overlap.
    """
    from .ff_matte import Silhouette, smoothstep

    d = distance(mask)
    a = np.asarray(alpha, dtype="f")[..., None]
    if a.shape != (*mask.shape, 1) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Invalid front coverage")

    def donor(selection):
        w = selection.astype("f")

        def blur(v):
            return cv2.GaussianBlur(v, (0, 0), 3.5, borderType=cv2.BORDER_REPLICATE)

        mass = blur(w)
        return blur(w[..., None] * rgb) / np.maximum(mass[..., None], 1.0e-7), mass

    # Use identical donor regions for the fixed and learned coverage controls.
    f, nf = donor(d > 3)
    b, nb = donor((d < -3) & (radius < -1))
    _, outside = donor(d < -3)
    t = 1 - a
    err = rgb - (a * f + t * b)
    est = f + a * err / (a * a + t * t)
    p = np.clip(a * est, np.maximum(0, rgb - t), np.minimum(rgb, a))
    w = (
        taper(d)
        * smoothstep(np.minimum(nf, nb) / 0.025)
        * smoothstep((nb / np.maximum(outside, 1.0e-6) - 0.4) / 0.35)
    )
    if prior is not None:
        original = (1 - w) * prior.confidence
        conf = w + original

        def mix(v, old):
            return (v * w[..., None] + old * original[..., None]) / np.maximum(conf[..., None], 1.0e-8)

        p, t = mix(p, prior.foreground), mix(t, prior.transmittance)
        w = conf
    return Silhouette(p, t, w, w)


def supplement(rgb, mask, alpha, prior, radius):
    """Use learned coverage only with consistent far-side support and weak existing evidence.

    Reject projected motion outside the trained transition strip. Reduce the
    new estimate where the current matte already has reliable colour cues.
    """
    from .ff_matte import Silhouette, smoothstep

    proposed = covered_layer(rgb, mask, alpha, None, radius)
    d = distance(mask)

    def blur(x):
        return cv2.GaussianBlur(x.astype("f"), (0, 0), 4.0)

    outer = (d < -1) & (d >= -12)
    fraction = blur(outer & (radius < -1)) / np.maximum(blur(outer), 1.0e-6)
    reach = cv2.dilate(np.where(outer, -radius, 0), np.ones((13, 13), "uint8"))
    gate = smoothstep((fraction - 0.6) / 0.3) * smoothstep((12 - reach) / 4)
    w = proposed.confidence * gate
    if prior is None:
        return Silhouette(proposed.foreground, proposed.transmittance, w, w)
    near = np.abs(d) <= 2
    trusted = blur(near * prior.confidence) / np.maximum(blur(near), 1.0e-6)
    w *= (1 - prior.confidence) * (1 - trusted)
    conf = prior.confidence + w

    def blend(new, old):
        return (new * w[..., None] + old * prior.confidence[..., None]) / np.maximum(conf[..., None], 1.0e-8)

    return Silhouette(
        blend(proposed.foreground, prior.foreground),
        blend(proposed.transmittance, prior.transmittance),
        conf,
        conf,
    )
