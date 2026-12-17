"""Batched FP32 image operations for the high-resolution VDA renderer.

Matches ff_matte, ff_pupil and ff_alpha conventions. Signed distance and
nearest-donor labels use the same OpenCV metric and tie breaking as before.
The other dense reductions are performed where the colour layers live.
"""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .ff_defocus import smooth
from .ff_matte import Silhouette
from .ovg_connected_depth import DIRECTIONS, edge_slices


def gaussian(x, sigma):
    """Separable OpenCV floating point Gaussian, replicate borders, CHW input."""
    pad = round(4 * sigma)
    filt = cv2.getGaussianKernel(2 * pad + 1, sigma, cv2.CV_32F)
    coeff = torch.as_tensor(filt, device=x.device, dtype=x.dtype)
    channels = x.shape[0]
    weight = coeff[None, None].expand(channels, 1, -1, 1).contiguous()
    v = F.pad(x[None], (0, 0, pad, pad), mode="replicate")
    v = F.conv2d(v, weight, groups=channels)
    v = F.pad(v, (pad, pad, 0, 0), mode="replicate")
    return F.conv2d(v, weight.transpose(-2, -1).contiguous(), groups=channels)[0]


def fused_extension(rgb, z, z2, rear, d, focus, radius):
    """The VDA branch consumes just the interior changes from extend_background."""
    if not focus > 0:
        raise ValueError("Invalid focal distance")
    radius = min(max(1, radius), max(z.shape) // 8)
    clean = d < -radius
    deep = clean & (z > 1.03 * focus)
    sums = gaussian(torch.cat((deep[None], clean[None], (deep / z)[None], rgb.movedim(2, 0) * deep)), radius)
    mass, total, rho = sums[:3]
    estimate = mass / rho.clamp_min(1.0e-8)
    ok = (d > 0) & (d <= radius) & (mass > 0.01) & (mass > 0.5 * total) & (estimate > 1.03 * z)
    propagated = sums[3:].movedim(0, 2) / mass.clamp_min(1.0e-8)[..., None]
    return torch.where(ok, estimate, z2), torch.where(ok[..., None], propagated, rear)


def silhouette(rgb, z, d, focus, lens):
    """Fixed subject-at-focus, half-pixel spread branch of estimate_silhouette."""
    far = (d < -2) & (z > focus * 1.03)
    near = d > 2
    x = rgb.movedim(2, 0)
    moments = torch.cat((torch.ones_like(z[None]), x, x.square()))
    s = gaussian(torch.cat((moments * near, moments * far, (d < -2)[None], (far / z)[None])), 2.0)
    nf, nb = s[0], s[7]

    def stats(start, n):
        a = s[start + 1 : start + 7] / n.clamp_min(1.0e-6)
        m, r = a[:3], a[3:]
        return m, (r - m.square()).mean(0).clamp_min(0).sqrt()

    fg, sdf = stats(0, nf)
    bg, sdb = stats(7, nb)
    mass = nb / s[14].clamp_min(1.0e-6)
    rho = s[15] / nb.clamp_min(1.0e-6)
    direction = bg - fg
    energy = direction.square().sum(0)
    prior = gaussian((d < 0).float()[None], 1.0)[0]
    reg = 3 * 0.04**2
    t = (((x - fg) * direction).sum(0) + reg * prior) / (energy + reg)
    t = t.clamp(0, 1)
    pm = torch.minimum(torch.maximum(x - t * bg, (x - t).clamp_min(0)), torch.minimum(x, 1 - t))
    gap = (1.0 / focus - rho) * lens
    support = (
        smooth(torch.minimum(nf, nb) / 0.025)
        * smooth((mass - 0.5) / 0.3)
        * smooth((4 - d.abs()) / 2)
        * smooth(gap)
    )
    confidence = support * smooth((gap - 2) / 2) * smooth((energy / 3).sqrt() / (sdf + sdb + 0.01) - 1.0)
    return Silhouette(pm.movedim(0, 2), t[..., None], confidence, support)


def predict_coverage(net, image, dist):
    """Match the older alpha network's reflect-101 arithmetic, including padding."""

    def average(v, k):
        return F.avg_pool2d(F.pad(v, (k // 2,) * 4, mode="reflect"), k, stride=1)

    def mean(area):
        x = average(torch.cat((image * area, area), 1), 17)
        weight = x[:, 3:]
        return torch.where(weight > 0, x[:, :3] / weight.clamp_min(1.0e-5), image), weight

    fg, nf = mean((dist > 2).float())
    bg, nb = mean((dist < -2).float())
    direction = fg - bg
    contrast = direction.square().sum(1, keepdim=True)
    prior = (0.5 + dist * 0.1).clamp(0, 1)
    estimate = (((image - bg) * direction).sum(1, keepdim=True) + 0.005 * prior) / (contrast + 0.005)
    detail = ((image - average(image, 5)) * 8).clamp(-1, 1)
    enough = (20 * torch.minimum(nf, nb)).clamp(0, 1)
    channels = torch.cat(
        (
            2 * image - 1,
            detail,
            2 * fg - 1,
            2 * bg - 1,
            dist.clamp(-12, 12) / 12,
            2 * estimate.clamp(0, 1) - 1,
            enough,
            contrast.sqrt(),
        ),
        1,
    )
    h, w = dist.shape[-2:]
    pad = (16, 16 + (-w) % 4, 16, 16 + (-h) % 4)
    y = net(F.pad(channels, pad, mode="replicate"))[..., 16 : 16 + h, 16 : 16 + w]
    return torch.lerp((dist > 0).float(), y, smooth((12 - dist.abs()) / 4))


def nearest(seed, device):
    dist, lab = cv2.distanceTransformWithLabels(
        (~seed).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    table = np.zeros(int(lab.max()) + 1, "i")
    table[lab[seed]] = np.flatnonzero(seed)
    return torch.as_tensor(dist, device=device), torch.as_tensor(table[lab], device=device)


def backed(rgb, fields, mask, focus, lens_px, *, resolve, refine=None):
    """Project the same classified near and far strips as step_backing."""
    z = fields["z"]
    coc0 = (1 / z - 1 / float(focus)) * lens_px

    def limits(radius):
        k = np.ones((2 * radius + 1,) * 2, "uint8")
        return cv2.erode(coc0, k), cv2.dilate(coc0, k)

    lo, hi = limits(2)
    low, high = limits(9)
    reliable = (hi - lo < 1.25) & ~mask
    near = reliable & (coc0 - low > 3)
    far = reliable & (high - coc0 > 3)
    if not near.any() or not far.any():
        return rgb, fields, {}

    def tensor(x):
        return torch.as_tensor(x, device=rgb.device)

    coc = tensor(coc0)
    vec = torch.cat((torch.ones_like(coc[None]), rgb.movedim(2, 0), coc[None]))
    x = gaussian(torch.cat((vec * tensor(near), vec * tensor(far))), 2.5)

    def spread(seed, x):
        d, indices = nearest(seed, rgb.device)
        v = (x[1:] / x[:1].clamp_min(1.0e-6)).reshape(4, -1)
        values = v[:, indices.long()]
        return d, values[:3].movedim(0, 2), values[3]

    dn, ncol, nr = spread(near, x[:5])
    df, fcol, fr = spread(far, x[5:])
    gap = nr - fr
    valid = (gap > 3) & (dn <= gap + 5) & (df <= gap + 5) & (~tensor(mask))
    sd = fields["distance"]
    valid &= (-sd > gap.clamp_min(4.0)) & (coc >= fr - 1.5) & (coc <= nr + 1.5) & (dn + df <= gap + 8)
    front = tensor(z)
    visible = rgb
    tears = tensor(fields["tears"]).clone()
    if resolve:
        dc = ncol - fcol
        norm = dc.square().sum(-1)
        prior = ((coc - fr) / gap.clamp_min(0.01)).clamp(0, 1)
        alpha = (((dc * (rgb - fcol)).sum(-1) + 0.01 * prior) / (norm + 0.01)).clamp(0, 1)
        edited = valid & tensor(hi - lo > 1.25) & (dn <= 7) & (df <= 7) & (norm > 0.015)
        if refine is not None:
            alpha = refine(alpha=alpha, prior=prior, edited=edited, coc=coc, nr=nr, fr=fr, fcol=fcol, rgb=rgb)
        coc = torch.where(edited, torch.where(alpha > 0.5, nr, fr), coc)
        front = torch.where(edited, 1 / (1 / float(focus) + coc / lens_px), front)
        visible = torch.where((edited & (alpha <= 0.5) & (alpha > 0.1))[..., None], fcol, rgb)
        for i, delta in enumerate(DIRECTIONS):
            a, b = edge_slices(*delta)
            tears[i][a] |= (edited[a] | edited[b]) & ((coc[a] - coc[b]).abs() > 1)
    inside = valid & (coc > fr + 2)
    z2 = torch.where(inside, (1 / float(focus) + fr / lens_px).clamp_min(1.0e-6).reciprocal(), fields["z2"])
    back = torch.where(inside[..., None], fcol, fields["rear"])
    return visible, dict(fields, z=front, z2=torch.maximum(front, z2), rear=back, tears=tears), {}
