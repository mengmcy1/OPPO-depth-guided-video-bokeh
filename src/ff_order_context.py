"""Low resolution clip features for ordering an auxiliary surface.

There are no focus commands or ground truth here. All channels are extracted
on the 720p observation, before reduction to a common video grid.
"""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ff_defocus import box
from .ff_video_priors import focus_curve

HEIGHT = 144
WIDTH = 256


def reduce_color(rgb):
    """One color and a local contrast descriptor per 5x5 sensor patch."""
    data = []
    for image in rgb:
        if image.shape != (720, 1280, 3) or image.dtype != np.uint8:
            raise ValueError("720p RGB8 required")
        avg = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        k = np.ones((5, 5), np.uint8)
        response = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, k)[2::5, 2::5]
        data.append(np.concatenate([avg.transpose(2, 0, 1), response[None]]))
    return np.stack(data)


def reduce_guide(q, mask):
    if q.shape != mask.shape or q.shape[1:] != (720, 1280):
        raise ValueError("Mismatched estimates")
    anchors = focus_curve(q, mask)
    data = []
    for z, a in zip(q, mask, strict=True):
        k = np.ones((5, 5), np.uint8)
        depth = cv2.resize(z, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        body = cv2.resize(a.astype("uint8") * 255, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        data.append(np.stack([depth, cv2.erode(z, k)[2::5, 2::5], cv2.dilate(z, k)[2::5, 2::5], body]))
    return np.stack(data), anchors


def conv(i, o, s=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, s, 1, bias=False),
        nn.GroupNorm(4, o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, 1, 1, bias=False),
        nn.GroupNorm(4, o),
        nn.SiLU(),
    )


class AcrossTime(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv3d(c, c, (3, 3, 3), padding=1, groups=4, bias=False),
            nn.GroupNorm(4, c),
            nn.SiLU(),
            nn.Conv3d(c, c, 1),
        )

    def forward(self, x, n, t):
        _, c, h, w = x.shape
        v = x.view(n, t, c, h, w).transpose(1, 2)
        return x + self.path(v).transpose(1, 2).reshape_as(x)


def features(data, anchor, temporal):
    n, t, _, h, w = data.shape
    x = data.float() / 255.0
    rgb, contrast, z, low, high, mask = x.split([3, 1, 1, 1, 1, 1], 2)
    r = anchor[..., None, None, None]
    delta = z - r
    area = mask.mean((3, 4), keepdim=True).clamp_min(0.0001)
    level = (area.log() - area.log().mean(1, keepdim=True)) * 0.5
    anchor_delta = (r - r.mean(1, keepdim=True)) * 3
    yy = torch.linspace(-1, 1, h, device=data.device).view(1, 1, 1, h, 1)
    xx = torch.linspace(-1, 1, w, device=data.device).view(1, 1, 1, 1, w)
    cx = (xx * mask).mean((3, 4), keepdim=True) / area
    cy = (yy * mask).mean((3, 4), keepdim=True) / area
    local = lambda v, k: box(v.flatten(0, 1), k).reshape_as(v)

    def change(v):
        u = (v[:, 1:] - v[:, :-1]).abs().mean(2, keepdim=True)
        return 0.5 * (torch.cat([u[:, :1], u], 1) + torch.cat([u, u[:, -1:]], 1))

    context = torch.cat(
        [change(rgb) * 4, change(z) * 4, change(mask), level.expand_as(z), anchor_delta.expand_as(z)], 2
    )
    if not temporal:
        context = torch.zeros_like(context)
    feat = torch.cat(
        [
            2 * rgb - 1,
            contrast * 2,
            mask,
            z,
            r.expand_as(z),
            delta * 3,
            (low - r) * 3,
            (high - r) * 3,
            (high - low) * 3,
            (z - local(z, 9)) * 5,
            local(mask, 11),
            local(mask, 37),
            (xx - cx).expand_as(z),
            (yy - cy).expand_as(z),
            area.sqrt().expand_as(z),
            context,
        ],
        2,
    )
    return feat.flatten(0, 1).clamp(-2, 2), delta


class OrderContext(nn.Module):
    """Predict signed distances from RGB evidence shared through space and time.

    Input is B x T x 8 x H x W, with a per-frame subject reference. The
    only depth bias is the observed difference to the tracked subject. No
    focal target or aperture enters this network.
    """

    def __init__(self, temporal=True):
        super().__init__()
        self.temporal = temporal
        self.high = conv(22, 20)
        self.halfres = conv(20, 28, 2)
        self.low = conv(28, 40, 2)
        self.deep = conv(40, 56, 2)
        self.time4 = AcrossTime(40)
        self.time8 = nn.ModuleList([AcrossTime(56), AcrossTime(56)])
        self.decode2 = conv(96, 40)
        self.decode1 = conv(68, 28)
        self.decode0 = conv(48, 24)
        self.scoring = nn.Conv2d(24, 4, 1)

    def forward(self, x, anchor, *, single=False):
        if x.ndim != 5 or x.shape[2] != 8 or x.shape[1] < 2 or x.shape[:2] != anchor.shape:
            raise ValueError("Expected a clip and a subject reference at each time")
        n, t, _, h, w = x.shape
        temporal = self.temporal and not single
        v, q = features(x, anchor, temporal)
        a = self.high(v)
        b = self.halfres(a)
        c = self.low(b)
        if temporal:
            c = self.time4(c, n, t)
        d = self.deep(c)
        if temporal:
            for layer in self.time8:
                d = layer(d, n, t)

        def skip(up, down):
            return torch.cat(
                [up, F.interpolate(down, up.shape[-2:], mode="bilinear", align_corners=False)], 1
            )

        u = self.decode2(skip(c, d))
        u = self.decode1(skip(b, u))
        last = self.scoring(self.decode0(skip(a, u))).float().view(n, t, 4, h, w)
        # Occupancy and order logits, then nonnegative gaps for each side.
        return torch.cat(
            [
                last[:, :, :1] - 2.0,
                last[:, :, 1:2] + 5.0 * q,
                0.02 + 1.56 * last[:, :, 2:3].sigmoid(),
                0.02 + 0.96 * last[:, :, 3:].sigmoid(),
            ],
            2,
        )


def guidance(prediction, shape, *, depth=True):
    """Order is estimated along a visible surface, not on unweighted background.

    Dilate confidence only, not the inferred coverage. Interpolate the two
    unsigned distances separately to avoid creating a depth across surfaces.
    """
    if prediction.ndim != 4 or prediction.shape[1] != 4:
        raise ValueError("Expected a batch of four-channel maps")

    def resize(data):
        return F.interpolate(data, size=shape, mode="bilinear", align_corners=False)

    w = prediction[:, :1].sigmoid()
    aggregate = F.avg_pool2d(w, 3, 1, 1, count_include_pad=False)
    cues = F.avg_pool2d(w * prediction[:, 1:], 3, 1, 1, count_include_pad=False)
    output = resize(cues) / resize(aggregate).clamp_min(1.0e-6)
    strength = resize(F.max_pool2d(w, 3, 1, 1)).clamp(0, 1)
    dist = output[:, 1:] if depth else None
    return strength, output[:, :1], dist
